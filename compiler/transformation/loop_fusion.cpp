#include "compiler/optimization/pass_manager.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::compiler::transformation {

// Fuses a trailing elementwise EpilogueOp directly into the preceding MatmulOp specification.
void fuse_gemm_epilogue(ir::Region& region, optimization::CompileContext* ctx) {
    auto& ops = region.mutable_ops();
    for (size_t i = 0; i + 1 < ops.size();) {
        auto* matmul = dynamic_cast<ir::tensor::MatmulOp*>(ops[i].get());
        auto* epilogue = dynamic_cast<ir::tensor::EpilogueOp*>(ops[i + 1].get());
        if (matmul && epilogue) {
            matmul->mutable_spec().epilogue = epilogue->kind();
            if (!epilogue->results().empty()) {
                matmul->set_results(epilogue->results());
            }
            if (epilogue->operands().size() > 1) {
                auto new_operands = matmul->operands();
                new_operands.push_back(epilogue->operands()[1]);
                matmul->set_operands(std::move(new_operands));
            }
            matmul->set_attr("fused_epilogue", std::string(ir::tensor::epilogue_name(epilogue->kind())));
            if (ctx) ctx->gemm_spec.epilogue = epilogue->kind();
            ops.erase(ops.begin() + static_cast<std::ptrdiff_t>(i + 1));
            continue;
        }
        ++i;
    }
}

} // namespace atlas::compiler::transformation
