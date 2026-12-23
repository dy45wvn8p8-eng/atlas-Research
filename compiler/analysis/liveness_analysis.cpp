#include <algorithm>
#include <unordered_map>
#include "compiler/optimization/pass_manager.h"
#include "ir/gpu/gpu_ops.h"

namespace atlas::compiler::analysis {

namespace {

// Recursively assigns monotonic program points and updates live intervals for every buffer.
void walk_liveness(const ir::Region& region, size_t& cursor,
                   std::unordered_map<const ir::Value*, size_t>& value_to_idx,
                   std::vector<BufferLiveInterval>& intervals) {
    for (const auto& op : region.ops()) {
        const size_t pc = cursor++;
        if (auto* alloc = dynamic_cast<const ir::gpu::AllocOp*>(op.get())) {
            size_t elems = 1;
            for (int64_t d : alloc->desc().shape) elems *= static_cast<size_t>(std::max<int64_t>(1, d));
            BufferLiveInterval interval;
            interval.buffer_name = alloc->desc().symbol_name;
            interval.start_op = pc;
            interval.end_op = pc;
            interval.size_bytes = elems * ir::Type{alloc->desc().element_type, 1}.byte_size();
            interval.is_shared = (alloc->desc().space == ir::gpu::AddressSpace::kShared);
            if (!alloc->results().empty() && alloc->results()[0]) {
                value_to_idx[alloc->results()[0]] = intervals.size();
            }
            intervals.push_back(std::move(interval));
        }
        for (const ir::Value* v : op->operands()) {
            auto it = value_to_idx.find(v);
            if (it != value_to_idx.end()) intervals[it->second].end_op = std::max(intervals[it->second].end_op, pc);
        }
        for (const ir::Region* child : op->nested_regions()) {
            if (child) walk_liveness(*child, cursor, value_to_idx, intervals);
        }
    }
}

} // namespace

// Computes live ranges across all allocated buffers to enable shared memory offset reuse.
std::vector<BufferLiveInterval> analyze_buffer_liveness(const ir::Region& region) {
    std::vector<BufferLiveInterval> intervals;
    std::unordered_map<const ir::Value*, size_t> value_to_idx;
    size_t cursor = 0;
    walk_liveness(region, cursor, value_to_idx, intervals);
    return intervals;
}

} // namespace atlas::compiler::analysis
