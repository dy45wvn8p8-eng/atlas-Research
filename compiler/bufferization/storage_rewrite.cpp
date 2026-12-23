#include <algorithm>
#include <unordered_map>
#include <vector>
#include "compiler/optimization/pass_manager.h"
#include "ir/gpu/gpu_ops.h"

namespace atlas::compiler::bufferization {

namespace {

// Collects all shared/LDS AllocOps in lexical traversal order.
void collect_shared_allocs(ir::Region& region, std::vector<ir::gpu::AllocOp*>& out) {
    for (auto& op : region.mutable_ops()) {
        if (auto* alloc = dynamic_cast<ir::gpu::AllocOp*>(op.get())) {
            if (alloc->desc().space == ir::gpu::AddressSpace::kShared) out.push_back(alloc);
        }
        for (ir::Region* child : op->nested_regions()) {
            if (child) collect_shared_allocs(*child, out);
        }
    }
}

size_t align_up(size_t value, size_t alignment) {
    if (alignment == 0) return value;
    return ((value + alignment - 1) / alignment) * alignment;
}

} // namespace

// Flattens shared/LDS allocations into a 128B-aligned offset table with liveness-based aliasing.
size_t run_storage_rewrite(ir::Region& region, optimization::CompileContext* ctx) {
    std::vector<ir::gpu::AllocOp*> shared_allocs;
    collect_shared_allocs(region, shared_allocs);
    if (shared_allocs.empty()) return 0;

    auto intervals = analysis::analyze_buffer_liveness(region);
    std::unordered_map<std::string, analysis::BufferLiveInterval> by_name;
    for (const auto& iv : intervals) {
        if (iv.is_shared) by_name[iv.buffer_name] = iv;
    }

    struct PlacedBuffer {
        size_t offset;
        size_t size;
        size_t start_op;
        size_t end_op;
    };
    std::vector<PlacedBuffer> placed;
    size_t high_water_mark = 0;

    for (ir::gpu::AllocOp* alloc : shared_allocs) {
        size_t elems = 1;
        for (int64_t d : alloc->desc().shape) elems *= static_cast<size_t>(std::max<int64_t>(1, d));
        size_t bytes = align_up(elems * ir::Type{alloc->desc().element_type, 1}.byte_size(),
                                std::max<uint32_t>(128u, alloc->desc().alignment_bytes));

        size_t s_op = 0;
        size_t e_op = 0;
        auto it = by_name.find(alloc->desc().symbol_name);
        if (it != by_name.end()) {
            s_op = it->second.start_op;
            e_op = it->second.end_op;
        }

        // Reuse an already-dead slot when live intervals are strictly disjoint.
        size_t chosen_offset = high_water_mark;
        for (const auto& prev : placed) {
            bool disjoint = (e_op < prev.start_op) || (s_op > prev.end_op);
            if (disjoint && prev.size >= bytes) {
                chosen_offset = prev.offset;
                break;
            }
        }

        alloc->mutable_desc().offset_bytes = chosen_offset;
        alloc->set_attr("smem_offset_bytes", static_cast<int64_t>(chosen_offset));
        placed.push_back({chosen_offset, bytes, s_op, e_op});
        high_water_mark = std::max(high_water_mark, chosen_offset + bytes);
    }

    // Reserve aligned mbarrier slots at the tail of the dynamic SMEM pool on Hopper/Blackwell.
    if (ctx && ctx->schedule_tree.schedule().use_tma) {
        high_water_mark += align_up(ctx->schedule_tree.schedule().pipeline_stages * 64u, 128u);
    }

    region.set_attr("dynamic_shared_bytes", static_cast<int64_t>(high_water_mark));
    return high_water_mark;
}

} // namespace atlas::compiler::bufferization
