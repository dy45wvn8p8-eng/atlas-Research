#include <algorithm>
#include "compiler/optimization/pass_manager.h"
#include "ir/affine/affine_ops.h"

namespace atlas::compiler::transformation {

// Annotates inner reduction loops with an explicit unroll factor to expose ILP.
void unroll_loops(ir::Region& region, uint32_t unroll_factor) {
    const uint32_t factor = std::max(1u, unroll_factor);
    for (auto& op : region.mutable_ops()) {
        if (auto* loop = dynamic_cast<ir::affine::AffineForOp*>(op.get())) {
            if (!loop->is_parallel()) {
                int64_t trip_count = (loop->upper_bound() - loop->lower_bound() + loop->step() - 1) /
                                     std::max<int64_t>(1, loop->step());
                uint32_t clamped = static_cast<uint32_t>(std::min<int64_t>(factor, std::max<int64_t>(1, trip_count)));
                loop->set_unroll_factor(clamped);
                loop->set_attr("unroll_factor", static_cast<int64_t>(clamped));
            }
            if (loop->body()) unroll_loops(*loop->body(), factor);
        }
    }
}

} // namespace atlas::compiler::transformation
