#include "compiler/optimization/pass_manager.h"
#include "ir/gpu/gpu_ops.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::compiler::bufferization {

// Marks output buffers eligible for in-place accumulation when beta != 0 or residual add is active.
void run_inplace_analysis(ir::Region& region, optimization::CompileContext* ctx) {
    bool can_inplace = false;
    if (ctx) {
        can_inplace = (ctx->gemm_spec.beta != 0.0 ||
                       ctx->gemm_spec.epilogue == ir::tensor::EpilogueKind::kResidualAdd);
    }
    for (auto& op : region.mutable_ops()) {
        if (auto* alloc = dynamic_cast<ir::gpu::AllocOp*>(op.get())) {
            if (alloc->desc().symbol_name == "buf_D") {
                alloc->set_attr("inplace_reuse", can_inplace);
            }
        }
    }
}

} // namespace atlas::compiler::bufferization
