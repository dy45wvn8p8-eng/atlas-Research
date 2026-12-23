#include <algorithm>
#include "compiler/optimization/pass_manager.h"
#include "ir/affine/affine_ops.h"

namespace atlas::compiler::transformation {

// Upgrades contiguous scalar AffineLoad/AffineStore ops to 128-bit vectorized transfers.
void vectorize_memory_ops(ir::Region& region, uint32_t vector_width) {
    const uint32_t width = std::max(1u, vector_width);
    for (auto& op : region.mutable_ops()) {
        if (auto* load = dynamic_cast<ir::affine::AffineLoadOp*>(op.get())) {
            uint32_t elem_bytes = static_cast<uint32_t>(load->get_attr_or<int64_t>("elem_bytes", 2));
            uint32_t max_128b_elems = std::max(1u, 16u / std::max(1u, elem_bytes));
            uint32_t chosen = std::min(width, max_128b_elems);
            load->set_vector_width(chosen);
            load->set_attr("vector_bytes", static_cast<int64_t>(chosen * elem_bytes));
        } else if (auto* store = dynamic_cast<ir::affine::AffineStoreOp*>(op.get())) {
            uint32_t elem_bytes = static_cast<uint32_t>(store->get_attr_or<int64_t>("elem_bytes", 2));
            uint32_t max_128b_elems = std::max(1u, 16u / std::max(1u, elem_bytes));
            uint32_t chosen = std::min(width, max_128b_elems);
            store->set_vector_width(chosen);
            store->set_attr("vector_bytes", static_cast<int64_t>(chosen * elem_bytes));
        }
        for (ir::Region* child : op->nested_regions()) {
            if (child) vectorize_memory_ops(*child, width);
        }
    }
}

} // namespace atlas::compiler::transformation
