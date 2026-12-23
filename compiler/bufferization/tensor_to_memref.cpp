#include <memory>
#include <string>
#include "compiler/optimization/pass_manager.h"
#include "ir/gpu/gpu_ops.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::compiler::bufferization {

// Materializes explicit Global MemRef AllocOps for value-semantic MatmulOp operands and outputs.
void lower_tensor_to_memref(ir::Region& region, optimization::CompileContext* ctx) {
    ir::tensor::MatmulOp* matmul = nullptr;
    for (const auto& op : region.ops()) {
        if (auto* m = dynamic_cast<ir::tensor::MatmulOp*>(op.get())) {
            matmul = m;
            break;
        }
    }
    if (!matmul) return;

    const auto& spec = matmul->spec();
    const std::vector<std::string> names = {"buf_A", "buf_B", "buf_bias"};
    std::vector<std::unique_ptr<ir::Op>> allocs;

    auto make_global_alloc = [&](ir::Value* v, const std::string& sym, ir::ScalarType dtype,
                                 std::vector<int64_t> shape) {
        ir::gpu::MemRefDescriptor desc;
        desc.symbol_name = sym;
        desc.element_type = dtype;
        desc.shape = std::move(shape);
        desc.space = ir::gpu::AddressSpace::kGlobal;
        desc.alignment_bytes = 256;
        auto alloc = std::make_unique<ir::gpu::AllocOp>(v, desc);
        if (ctx && ctx->ir_ctx) alloc->set_id(ctx->ir_ctx->next_id());
        alloc->set_attr("bufferized", true);
        allocs.push_back(std::move(alloc));
    };

    if (matmul->operands().size() >= 2) {
        make_global_alloc(matmul->operands()[0], names[0], spec.input_dtype, {spec.m, spec.k});
        make_global_alloc(matmul->operands()[1], names[1], spec.input_dtype, {spec.k, spec.n});
    }
    if (matmul->operands().size() >= 3) {
        make_global_alloc(matmul->operands()[2], names[2], spec.output_dtype, {spec.n});
    }
    if (!matmul->results().empty()) {
        make_global_alloc(matmul->results()[0], "buf_D", spec.output_dtype, {spec.m, spec.n});
    }

    for (size_t i = allocs.size(); i > 0; --i) {
        region.insert_op(0, std::move(allocs[i - 1]));
    }
    region.set_attr("bufferized", true);
}

} // namespace atlas::compiler::bufferization
