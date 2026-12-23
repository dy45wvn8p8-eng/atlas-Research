#include <string>
#include "backends/common/backend_interface.h"
#include "ir/amd/amdgpu_ops.h"
#include "ir/amd/rocdl_intrinsics.h"

namespace atlas::backends::amd {

namespace {

// Annotates GlobalLoadToLDS ops for direct 128-bit DMA transfer bypassing VGPRs.
void annotate_direct_lds(ir::Region& region) {
    for (auto& op : region.mutable_ops()) {
        if (auto* load = dynamic_cast<ir::amd::GlobalLoadToLDSOp*>(op.get())) {
            load->set_attr("rocdl_op", std::string(ir::amd::rocdl_builtin_name(
                ir::amd::ROCDLIntrinsic::kBufferLoadDwordx4Lds)));
            load->set_attr("vgpr_bypass", true);
        }
        for (ir::Region* child : op->nested_regions()) {
            if (child) annotate_direct_lds(*child);
        }
    }
}

} // namespace

// Optimizes global-to-LDS tile staging using CDNA2/CDNA3 direct buffer_load_lds transfers.
void run_lds_direct_load_pass(ir::Region& region) {
    annotate_direct_lds(region);
    region.set_attr("lds_direct_load", true);
}

} // namespace atlas::backends::amd
