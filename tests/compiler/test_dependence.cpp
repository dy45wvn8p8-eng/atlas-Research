#include <cassert>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
#include "compiler/optimization/pass_manager.h"
#include "ir/affine/affine_map.h"
#include "ir/affine/affine_ops.h"
#include "ir/core/builder.h"
#include "ir/gpu/gpu_ops.h"
#include "ir/tensor/tensor_ops.h"

int main() {
    using namespace atlas::ir;
    using namespace atlas::compiler;

    // Verify dependence analysis allows GEMM + fused epilogue tiling.
    IRContext ctx;
    Region region;
    IRBuilder builder(ctx);
    builder.set_insertion_region(&region);
    Value* a = ctx.create_tensor_value(ScalarType::kFP16, {1024, 1024}, "A");
    Value* b = ctx.create_tensor_value(ScalarType::kFP16, {1024, 1024}, "B");
    Value* c = ctx.create_tensor_value(ScalarType::kFP16, {1024, 1024}, "C");
    Value* d = ctx.create_tensor_value(ScalarType::kFP16, {1024, 1024}, "D");
    tensor::GemmSpec spec;
    spec.m = 1024; spec.n = 1024; spec.k = 1024;
    builder.create<tensor::MatmulOp>(a, b, c, spec);
    builder.create<tensor::EpilogueOp>(c, nullptr, d, tensor::EpilogueKind::kBiasReLU);

    auto dep = analysis::analyze_loop_dependences(region);
    assert(dep.tiling_legal && dep.epilogue_fusion_legal && dep.k_reduction_carried);

    // Verify 128-bit bank conflict detection drops from 8-way to 1-way after XOR swizzling.
    auto linear = affine::AffineMap::make_row_major_2d(64);
    auto swizzled = affine::AffineMap::make_swizzled_2d(64, 3, 3);
    auto before = analysis::analyze_bank_conflicts(linear, 2);
    auto after = analysis::analyze_bank_conflicts(swizzled, 2);
    assert(before.baseline_conflict_ways == 8);
    assert(after.swizzled_conflict_ways == 1 && after.conflict_free);

    // Verify SwizzlingPass clamps swizzle_bits to row width (preventing cross-row spillover)
    // while keeping 128-bit accesses 1-way conflict-free across 32B/64B/128B rows.
    for (const auto& [block_k, elem_bytes, expect_bits] : std::vector<std::tuple<uint32_t, int64_t, uint32_t>>{
             {16u, 2, 1u}, {32u, 2, 2u}, {64u, 2, 3u}, {64u, 1, 2u}, {128u, 1, 3u}}) {
        IRContext sctx;
        Region sreg;
        gpu::MemRefDescriptor desc;
        desc.symbol_name = "smem_A";
        desc.element_type = (elem_bytes == 1) ? ScalarType::kFP8E4M3 : ScalarType::kFP16;
        desc.shape = {2, 128, static_cast<int64_t>(block_k)};
        desc.space = gpu::AddressSpace::kShared;
        Value* buf = sctx.create_tensor_value(desc.element_type, desc.shape, "smem_A");
        auto alloc_uptr = std::make_unique<gpu::AllocOp>(buf, desc);
        auto* alloc_op = alloc_uptr.get();
        sreg.append_op(std::move(alloc_uptr));
        auto load_uptr = std::make_unique<affine::AffineLoadOp>(
            buf, nullptr, affine::AffineMap::make_row_major_2d(block_k));
        auto* load_op = load_uptr.get();
        load_op->set_attr("shared_access", true);
        load_op->set_attr("elem_bytes", elem_bytes);
        sreg.append_op(std::move(load_uptr));

        optimization::CompileContext cctx;
        cctx.schedule_tree.mutable_schedule().block_k = block_k;
        cctx.schedule_tree.mutable_schedule().swizzle_bits = 3; // intentionally wider than narrow rows
        optimization::run_swizzling(sreg, &cctx);

        assert(cctx.bank_conflicts.conflict_free && cctx.bank_conflicts.swizzled_conflict_ways == 1);
        assert(alloc_op->desc().swizzle_bits == expect_bits);
        assert(load_op->get_attr_or<int64_t>("swizzle_bits", -1) == static_cast<int64_t>(expect_bits));
        assert(load_op->has_attr("swizzle_desc") && load_op->has_attr("triton_swizzle"));
        for (int64_t r = 0; r < 8; ++r) {
            for (int64_t col = 0; col < static_cast<int64_t>(block_k); ++col) {
                int64_t idx = load_op->index_map().evaluate({r, col})[0];
                assert(idx >= r * static_cast<int64_t>(block_k) &&
                       idx < (r + 1) * static_cast<int64_t>(block_k));
            }
        }
    }
    return 0;
}
