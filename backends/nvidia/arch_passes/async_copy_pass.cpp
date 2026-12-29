#include <memory>
#include <string>
#include "backends/common/backend_interface.h"
#include "ir/nvidia/nvgpu_ops.h"
#include "ir/nvidia/ptx_intrinsics.h"

namespace atlas::backends::nvidia {

namespace {

// Annotates TMA loads with mbarrier transaction tracking and optional cluster multicast.
void transform_async_copies(ir::Region& region, bool enable_tma, bool enable_multicast) {
    auto& ops = region.mutable_ops();
    for (size_t i = 0; i < ops.size(); ++i) {
        if (auto* tma = dynamic_cast<ir::nvidia::TMALoadOp*>(ops[i].get())) {
            tma->set_attr("mbarrier_tracked", true);
            const bool cta_only = (tma->get_attr_or<std::string>("tma_scope", "") == "cta");
            tma->set_attr("ptx_op", std::string(ir::nvidia::ptx_mnemonic(
                enable_multicast
                    ? ir::nvidia::PTXIntrinsic::kCpAsyncBulkTensor2DMulticast
                    : (cta_only ? ir::nvidia::PTXIntrinsic::kCpAsyncBulkTensor2DCta
                                : ir::nvidia::PTXIntrinsic::kCpAsyncBulkTensor2D))));
            if (enable_tma && i == 0) {
                auto init_bar = std::make_unique<ir::nvidia::PTXIntrinsicOp>(
                    ir::nvidia::PTXIntrinsic::kMbarrierInit, "count=1");
                region.insert_op(0, std::move(init_bar));
                ++i;
            }
        }
        for (ir::Region* child : ops[i]->nested_regions()) {
            if (child) transform_async_copies(*child, enable_tma, enable_multicast);
        }
    }
}

} // namespace

// Converts staging loads into mbarrier-synchronized TMA or cp.async transfers.
void run_async_copy_pass(ir::Region& region, bool enable_tma, bool enable_multicast) {
    transform_async_copies(region, enable_tma, enable_multicast);
    region.set_attr("async_copy_mode", std::string(enable_tma ? "tma_bulk_2d" : "cp_async"));
}

} // namespace atlas::backends::nvidia
