#pragma once
#include <cstdint>
#include <ostream>
#include <string>
#include "ir/core/ir_node.h"
#include "ir/tensor/tensor_type.h"

namespace atlas::ir::tensor {

// Supported fused GEMM epilogue activations keeping attention cleanly excluded.
enum class EpilogueKind : uint8_t {
    kNone = 0,
    kBias,
    kBiasReLU,
    kBiasGELU,
    kResidualAdd,
};

// Distributed sharding strategies including Flux-style tile-overlapped collectives.
enum class GemmShardingKind : uint8_t {
    kReplicated = 0,
    kRowParallel,
    kColumnParallel,
    kSplitK,
    kSumma2D,
    kFusedAllGatherGemm,
    kFusedGemmReduceScatter,
};

// Problem geometry and numerical metadata for a generalized GEMM D = epilogue(alpha*A@B + beta*C).
struct GemmSpec {
    int64_t m = 0;
    int64_t n = 0;
    int64_t k = 0;
    ScalarType input_dtype = ScalarType::kFP16;
    ScalarType accum_dtype = ScalarType::kFP32;
    ScalarType output_dtype = ScalarType::kFP16;
    MatrixLayout layout_a = MatrixLayout::kRowMajor;
    MatrixLayout layout_b = MatrixLayout::kColMajor;
    MatrixLayout layout_c = MatrixLayout::kRowMajor;
    double alpha = 1.0;
    double beta = 0.0;
    EpilogueKind epilogue = EpilogueKind::kNone;
    GemmShardingKind sharding = GemmShardingKind::kReplicated;
    uint32_t world_size = 1;
    uint32_t split_k = 1;
};

inline const char* epilogue_name(EpilogueKind kind) {
    switch (kind) {
        case EpilogueKind::kBias: return "bias";
        case EpilogueKind::kBiasReLU: return "bias_relu";
        case EpilogueKind::kBiasGELU: return "bias_gelu";
        case EpilogueKind::kResidualAdd: return "residual_add";
        default: return "none";
    }
}

inline const char* sharding_name(GemmShardingKind kind) {
    switch (kind) {
        case GemmShardingKind::kRowParallel: return "row_parallel";
        case GemmShardingKind::kColumnParallel: return "column_parallel";
        case GemmShardingKind::kSplitK: return "split_k";
        case GemmShardingKind::kSumma2D: return "summa_2d";
        case GemmShardingKind::kFusedAllGatherGemm: return "fused_ag_gemm";
        case GemmShardingKind::kFusedGemmReduceScatter: return "fused_gemm_rs";
        default: return "replicated";
    }
}

// Primary declarative GEMM operation lowered through Affine, GPU, and vendor dialects.
class MatmulOp : public Op {
public:
    MatmulOp(Value* lhs, Value* rhs, Value* out, GemmSpec spec = {})
        : spec_(spec) {
        operands_ = {lhs, rhs};
        results_ = {out};
        infer_dims_if_unset(lhs, rhs);
    }

    MatmulOp(Value* lhs, Value* rhs, Value* bias_or_c, Value* out, GemmSpec spec)
        : spec_(spec) {
        operands_ = {lhs, rhs, bias_or_c};
        results_ = {out};
        infer_dims_if_unset(lhs, rhs);
    }

    const char* op_name() const override { return "tensor.matmul"; }
    const GemmSpec& spec() const { return spec_; }
    GemmSpec& mutable_spec() { return spec_; }

    void print_extra(std::ostream& os) const override {
        os << " [M=" << spec_.m << ", N=" << spec_.n << ", K=" << spec_.k
           << ", in=" << Type::scalar_name(spec_.input_dtype)
           << ", acc=" << Type::scalar_name(spec_.accum_dtype)
           << ", epilogue=" << epilogue_name(spec_.epilogue)
           << ", sharding=" << sharding_name(spec_.sharding)
           << ", world=" << spec_.world_size << "]";
    }

private:
    void infer_dims_if_unset(Value* lhs, Value* rhs) {
        if (spec_.m == 0 && lhs && lhs->shape().size() >= 2) {
            spec_.m = lhs->shape()[lhs->shape().size() - 2];
            spec_.k = lhs->shape()[lhs->shape().size() - 1];
        }
        if (spec_.n == 0 && rhs && rhs->shape().size() >= 2) {
            spec_.n = rhs->shape()[rhs->shape().size() - 1];
        }
    }

    GemmSpec spec_;
};

// Extensible epilogue operation eligible for loop fusion into GEMM output stores.
class EpilogueOp : public Op {
public:
    EpilogueOp(Value* input, Value* bias, Value* out, EpilogueKind kind)
        : kind_(kind) {
        operands_ = bias ? std::vector<Value*>{input, bias} : std::vector<Value*>{input};
        results_ = {out};
    }

    const char* op_name() const override { return "tensor.epilogue"; }
    EpilogueKind kind() const { return kind_; }

    void print_extra(std::ostream& os) const override {
        os << " [kind=" << epilogue_name(kind_) << "]";
    }

private:
    EpilogueKind kind_;
};

// Extensible reduction operation preserved for Split-K epilogues and future operators.
class ReduceOp : public Op {
public:
    ReduceOp(Value* input, Value* out, int axis) : axis_(axis) {
        operands_ = {input};
        results_ = {out};
    }

    const char* op_name() const override { return "tensor.reduce"; }
    int axis() const { return axis_; }

    void print_extra(std::ostream& os) const override {
        os << " [axis=" << axis_ << "]";
    }

private:
    int axis_;
};

// Extensible broadcast operation preserved for bias addition and future operators.
class BroadcastOp : public Op {
public:
    BroadcastOp(Value* input, Value* out) {
        operands_ = {input};
        results_ = {out};
    }

    const char* op_name() const override { return "tensor.broadcast"; }
};

} // namespace atlas::ir::tensor
