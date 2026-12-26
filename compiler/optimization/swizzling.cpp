#include <algorithm>
#include "compiler/optimization/pass_manager.h"
#include "ir/affine/affine_map.h"
#include "ir/affine/affine_ops.h"
#include "ir/affine/layout_algebra.h"
#include "ir/gpu/gpu_ops.h"

namespace atlas::compiler::optimization {

namespace {

struct SwizzleGeometry {
    uint32_t max_swizzle_bits = 3u;
    int64_t default_ld = 64;
    uint32_t num_banks = 32u;
    uint32_t bank_width_bytes = 4u;
};

// Rewrites shared/LDS affine loads and alloc descriptors using row-width-safe
// Triton/CuTe XOR swizzling (preventing column spillover on narrow 32B/64B rows).
void swizzle_in_region(ir::Region& region, const SwizzleGeometry& geom,
                       analysis::BankConflictReport& report) {
    for (auto& op : region.mutable_ops()) {
        if (auto* alloc = dynamic_cast<ir::gpu::AllocOp*>(op.get())) {
            if (alloc->desc().space == ir::gpu::AddressSpace::kShared) {
                const uint32_t elem_bytes = std::max(1u, ir::Type{alloc->desc().element_type, 1}.byte_size());
                const int64_t ld = (!alloc->desc().shape.empty() && alloc->desc().shape.back() > 0)
                    ? alloc->desc().shape.back()
                    : geom.default_ld;
                const auto spec = ir::affine::TritonSwizzleSpec::from_tile(
                    ld, elem_bytes, geom.num_banks, geom.bank_width_bytes, 16u, geom.max_swizzle_bits);
                const uint32_t eff_bits = spec.swizzle_bits();
                const auto mode = ir::affine::select_nvmma_swizzle_mode(ld * static_cast<int64_t>(elem_bytes));
                alloc->mutable_desc().swizzle_bits = eff_bits;
                alloc->set_attr("swizzle_bits", static_cast<int64_t>(eff_bits));
                alloc->set_attr("swizzle_mode_bytes", static_cast<int64_t>(static_cast<uint32_t>(mode)));
                alloc->set_attr("triton_swizzle", spec.to_string());
                if (ld > 0 && ir::affine::detail::is_power_of_two(static_cast<uint64_t>(ld)) &&
                    spec.is_compatible_with_row(ld)) {
                    alloc->set_attr("swizzle_desc", spec.to_cute_swizzle(ld).to_string());
                }
            }
        } else if (auto* load = dynamic_cast<ir::affine::AffineLoadOp*>(op.get())) {
            if (load->has_attr("shared_access")) {
                const uint32_t elem_bytes = std::max(1u, static_cast<uint32_t>(load->get_attr_or<int64_t>("elem_bytes", 2)));
                const int64_t ld = geom.default_ld;
                const auto spec = ir::affine::TritonSwizzleSpec::from_tile(
                    ld, elem_bytes, geom.num_banks, geom.bank_width_bytes, 16u, geom.max_swizzle_bits);
                const auto before = analysis::analyze_bank_conflicts(
                    load->index_map(), elem_bytes, geom.num_banks, geom.bank_width_bytes);
                const auto swizzled_map = spec.is_compatible_with_row(ld)
                    ? spec.to_affine_map(ld)
                    : load->index_map();
                const auto after = analysis::analyze_bank_conflicts(
                    swizzled_map, elem_bytes, geom.num_banks, geom.bank_width_bytes);
                load->set_index_map(swizzled_map);
                load->set_attr("swizzled", spec.swizzle_bits() > 0u);
                load->set_attr("swizzle_bits", static_cast<int64_t>(spec.swizzle_bits()));
                load->set_attr("triton_swizzle", spec.to_string());
                if (ld > 0 && ir::affine::detail::is_power_of_two(static_cast<uint64_t>(ld)) &&
                    spec.is_compatible_with_row(ld)) {
                    load->set_attr("swizzle_desc", spec.to_cute_swizzle(ld).to_string());
                }
                report.baseline_conflict_ways = std::max(report.baseline_conflict_ways, before.baseline_conflict_ways);
                report.swizzled_conflict_ways = std::max(report.swizzled_conflict_ways, after.swizzled_conflict_ways);
                report.conflict_free = (report.swizzled_conflict_ways <= 1u);
            }
        }
        for (ir::Region* child : op->nested_regions()) {
            if (child) swizzle_in_region(*child, geom, report);
        }
    }
}

} // namespace

// Applies XOR bank swizzling to shared/LDS memory accesses and records bank-conflict reduction.
void run_swizzling(ir::Region& region, CompileContext* ctx) {
    SwizzleGeometry geom;
    if (ctx) {
        geom.max_swizzle_bits = std::max(1u, ctx->schedule_tree.schedule().swizzle_bits);
        geom.default_ld = static_cast<int64_t>(ctx->schedule_tree.schedule().block_k);
        if (ctx->target.smem_banks > 0u) geom.num_banks = ctx->target.smem_banks;
        if (ctx->target.smem_bank_width_bytes > 0u) geom.bank_width_bytes = ctx->target.smem_bank_width_bytes;
    }
    analysis::BankConflictReport report;
    swizzle_in_region(region, geom, report);
    if (ctx) {
        ctx->bank_conflicts = report;
        const uint32_t elem_bytes = std::max(1u, ir::Type{ctx->gemm_spec.input_dtype, 1}.byte_size());
        const uint32_t staged_bytes = (!ctx->target.supports_native_fp8 && elem_bytes == 1u) ? 2u : elem_bytes;
        const auto row_spec = ir::affine::TritonSwizzleSpec::from_tile(
            geom.default_ld, staged_bytes, geom.num_banks, geom.bank_width_bytes, 16u, geom.max_swizzle_bits);
        region.set_attr("sched_swizzle_bits", static_cast<int64_t>(row_spec.swizzle_bits()));
    }
}

} // namespace atlas::compiler::optimization
