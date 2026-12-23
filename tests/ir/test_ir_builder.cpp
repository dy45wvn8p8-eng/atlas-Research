#include <cassert>
#include <string>
#include "ir/core/builder.h"
#include "ir/core/visitor.h"
#include "ir/tensor/tensor_ops.h"
#include "ir/tensor/tensor_type.h"

namespace {

struct CountingVisitor : public atlas::ir::IRVisitor {
    int count = 0;
    void visit_op(atlas::ir::Op& op) override {
        ++count;
        atlas::ir::IRVisitor::visit_op(op);
    }
};

} // namespace

int main() {
    using namespace atlas::ir;
    // Verify scalar/vector bitwidths and vendor type formatting.
    assert((Type{ScalarType::kFP16, 8}.bitwidth()) == 128);
    assert((Type{ScalarType::kFP8E4M3, 16}.byte_size()) == 16);
    assert(std::string(Type::to_cuda_type(ScalarType::kBF16)) == "__nv_bfloat16");
    assert(std::string(Type::to_hip_type(ScalarType::kFP8E4M3)) == "__hip_fp8_e4m3_fnuz");

    // Verify TensorType shape and stride computation for row-major and col-major layouts.
    tensor::TensorType t_row(ScalarType::kFP16, {128, 64}, tensor::MatrixLayout::kRowMajor);
    tensor::TensorType t_col(ScalarType::kFP16, {128, 64}, tensor::MatrixLayout::kColMajor);
    assert(t_row.strides()[0] == 64 && t_row.strides()[1] == 1);
    assert(t_col.strides()[0] == 1 && t_col.strides()[1] == 128);
    assert(t_row.byte_size() == 128 * 64 * 2);

    // Build a Matmul + BiasGELU epilogue region and verify visitor and IR printer output.
    IRContext ctx;
    Region region;
    IRBuilder builder(ctx);
    builder.set_insertion_region(&region);

    Value* a = ctx.create_tensor_value(ScalarType::kFP16, {4096, 4096}, "A");
    Value* b = ctx.create_tensor_value(ScalarType::kFP16, {4096, 4096}, "B");
    Value* bias = ctx.create_tensor_value(ScalarType::kFP16, {4096}, "bias");
    Value* c = ctx.create_tensor_value(ScalarType::kFP16, {4096, 4096}, "C");
    Value* d = ctx.create_tensor_value(ScalarType::kFP16, {4096, 4096}, "D");

    tensor::GemmSpec spec;
    spec.m = 4096; spec.n = 4096; spec.k = 4096;
    spec.input_dtype = ScalarType::kFP16;
    builder.create<tensor::MatmulOp>(a, b, c, spec);
    builder.create<tensor::EpilogueOp>(c, bias, d, tensor::EpilogueKind::kBiasGELU);

    CountingVisitor visitor;
    visitor.visit_region(region);
    assert(visitor.count == 2);

    std::string dumped = region_to_string(region);
    assert(dumped.find("tensor.matmul") != std::string::npos);
    assert(dumped.find("tensor.epilogue") != std::string::npos);
    assert(dumped.find("bias_gelu") != std::string::npos);
    return 0;
}
