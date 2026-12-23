#include <memory>
#include <string>
#include "backends/common/backend_interface.h"
#include "ir/nvidia/nvgpu_ops.h"
#include "ir/nvidia/ptx_intrinsics.h"

namespace atlas::backends::nvidia {

namespace {

// Tags TMA ops as Producer warpgroup work and WGMMA/TCGen05 ops as Consumer warpgroup work.
void tag_warp_roles(ir::Region& region) {
    for (auto& op : region.mutable_ops()) {
        if (dynamic_cast<ir::nvidia::TMALoadOp*>(op.get())) {
            op->set_attr("warp_role", std::string("producer_tma"));
        } else if (dynamic_cast<ir::nvidia::WGMMAOp*>(op.get()) ||
                   dynamic_cast<ir::nvidia::TCGen05MMAOp*>(op.get())) {
            op->set_attr("warp_role", std::string("consumer_mma"));
        }
        for (ir::Region* child : op->nested_regions()) {
            if (child) tag_warp_roles(*child);
        }
    }
}

} // namespace

// Splits CTA warpgroups into TMA Producer and MMA Consumer roles with dynamic register reallocation.
void run_warp_specialization_pass(ir::Region& region, bool use_tmem) {
    tag_warp_roles(region);
    // Producer sheds registers via setmaxnreg.dec so consumer warpgroups avoid register spills.
    const int64_t producer_regs = 40;
    const int64_t consumer_regs = use_tmem ? 168 : 232;
    region.set_attr("warp_specialized", true);
    region.set_attr("producer_regs", producer_regs);
    region.set_attr("consumer_regs", consumer_regs);
    auto dec_op = std::make_unique<ir::nvidia::PTXIntrinsicOp>(
        ir::nvidia::PTXIntrinsic::kSetMaxNRegDec, std::to_string(producer_regs));
    auto inc_op = std::make_unique<ir::nvidia::PTXIntrinsicOp>(
        ir::nvidia::PTXIntrinsic::kSetMaxNRegInc, std::to_string(consumer_regs));
    region.insert_op(0, std::move(inc_op));
    region.insert_op(0, std::move(dec_op));
}

} // namespace atlas::backends::nvidia
