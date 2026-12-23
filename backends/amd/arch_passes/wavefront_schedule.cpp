#include <memory>
#include <string>
#include "backends/common/backend_interface.h"
#include "ir/amd/amdgpu_ops.h"
#include "ir/amd/rocdl_intrinsics.h"

namespace atlas::backends::amd {

namespace {

// Inserts CDNA sched_group_barrier hints around MFMA ops to interleave VMEM/DS/MFMA issue slots.
void insert_sched_barriers(ir::Region& region) {
    auto& ops = region.mutable_ops();
    for (size_t i = 0; i < ops.size(); ++i) {
        if (dynamic_cast<ir::amd::MFMAOp*>(ops[i].get())) {
            // Interleave 1 VMEM load, 2 DS_READs, and 4 MFMAs to hide latency within 256 VGPRs.
            auto sched_vmem = std::make_unique<ir::amd::ROCDLIntrinsicOp>(
                ir::amd::ROCDLIntrinsic::kSchedGroupBarrier, 0x020u, 1u);
            auto sched_ds = std::make_unique<ir::amd::ROCDLIntrinsicOp>(
                ir::amd::ROCDLIntrinsic::kSchedGroupBarrier, 0x100u, 2u);
            auto sched_mfma = std::make_unique<ir::amd::ROCDLIntrinsicOp>(
                ir::amd::ROCDLIntrinsic::kSchedGroupBarrier, 0x008u, 4u);
            region.insert_op(i + 1, std::move(sched_mfma));
            region.insert_op(i + 1, std::move(sched_ds));
            region.insert_op(i + 1, std::move(sched_vmem));
            i += 3;
            continue;
        }
        for (ir::Region* child : ops[i]->nested_regions()) {
            if (child) insert_sched_barriers(*child);
        }
    }
}

} // namespace

// Schedules 64-lane CDNA wavefronts for VGPR/AGPR pressure relief and optional 8-XCD swizzling.
void run_wavefront_schedule_pass(ir::Region& region, bool enable_xcd_swizzle) {
    insert_sched_barriers(region);
    region.set_attr("wavefront_size", int64_t{64});
    region.set_attr("xcd_swizzle", enable_xcd_swizzle);
}

} // namespace atlas::backends::amd
