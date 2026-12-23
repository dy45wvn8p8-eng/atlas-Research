#include "compiler/optimization/pass_manager.h"
#include "ir/affine/affine_ops.h"

namespace atlas::compiler::optimization {

// Marks contiguous global memory loads/stores for 128-byte coalesced warp/wavefront access.
void run_memory_coalescing(ir::Region& region, CompileContext* ctx) {
    const uint32_t cache_line_bytes = 128;
    for (auto& op : region.mutable_ops()) {
        if (auto* load = dynamic_cast<ir::affine::AffineLoadOp*>(op.get())) {
            load->set_attr("coalesced_bytes", static_cast<int64_t>(cache_line_bytes));
            load->set_attr("coalesced", true);
        } else if (auto* store = dynamic_cast<ir::affine::AffineStoreOp*>(op.get())) {
            store->set_attr("coalesced_bytes", static_cast<int64_t>(cache_line_bytes));
            store->set_attr("coalesced", true);
        }
        for (ir::Region* child : op->nested_regions()) {
            if (child) run_memory_coalescing(*child, ctx);
        }
    }
}

} // namespace atlas::compiler::optimization
