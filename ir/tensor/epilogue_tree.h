#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>
#include "ir/tensor/tensor_ops.h"

namespace atlas::ir::tensor {

// Composable node kinds for a CUTLASS-style Epilogue Visitor Tree (EVT).
enum class EVTNodeKind : uint8_t {
    kAccFetch = 0,
    kScaleAlphaBeta,
    kBiasBroadcast,
    kReLU,
    kGELU,
    kSiLU,
    kResidualAdd,
    kClamp,
    kQuantizeFP8,
    kCollectiveSignal,
    kStoreD,
};

// Single node in a composable epilogue DAG applied in registers prior to HBM store.
struct EVTNode {
    EVTNodeKind kind = EVTNodeKind::kAccFetch;
    double param0 = 0.0;
    double param1 = 0.0;
    std::string label;
};

// Composable Epilogue Visitor Tree enabling arbitrary fused GEMM post-ops without kernel rewrites.
class EpilogueVisitorTree {
public:
    void add_node(EVTNode node) { nodes_.push_back(std::move(node)); }
    const std::vector<EVTNode>& nodes() const { return nodes_; }
    bool has_collective_signal() const {
        for (const auto& n : nodes_) {
            if (n.kind == EVTNodeKind::kCollectiveSignal) return true;
        }
        return false;
    }

    // Constructs a canonical EVT from an EpilogueKind and optional Flux collective overlap flag.
    static EpilogueVisitorTree from_epilogue(EpilogueKind kind, double alpha = 1.0, double beta = 0.0,
                                             bool emit_collective_signal = false) {
        EpilogueVisitorTree evt;
        evt.add_node({EVTNodeKind::kAccFetch, 0.0, 0.0, "acc"});
        evt.add_node({EVTNodeKind::kScaleAlphaBeta, alpha, beta, "linear"});
        if (kind == EpilogueKind::kBias || kind == EpilogueKind::kBiasReLU || kind == EpilogueKind::kBiasGELU) {
            evt.add_node({EVTNodeKind::kBiasBroadcast, 0.0, 0.0, "bias"});
        }
        if (kind == EpilogueKind::kBiasReLU) evt.add_node({EVTNodeKind::kReLU, 0.0, 0.0, "relu"});
        if (kind == EpilogueKind::kBiasGELU) evt.add_node({EVTNodeKind::kGELU, 0.0, 0.0, "gelu"});
        if (kind == EpilogueKind::kResidualAdd) evt.add_node({EVTNodeKind::kResidualAdd, 0.0, 0.0, "residual"});
        evt.add_node({EVTNodeKind::kStoreD, 0.0, 0.0, "store_D"});
        if (emit_collective_signal) {
            evt.add_node({EVTNodeKind::kCollectiveSignal, 0.0, 0.0, "tile_ready_signal"});
        }
        return evt;
    }

    // Evaluates the fused EVT on a scalar accumulator for CPU reference checking.
    double evaluate_scalar(double acc, double c_val, double bias_val) const {
        double v = acc;
        for (const auto& n : nodes_) {
            switch (n.kind) {
                case EVTNodeKind::kAccFetch: v = acc; break;
                case EVTNodeKind::kScaleAlphaBeta: v = n.param0 * v + n.param1 * c_val; break;
                case EVTNodeKind::kBiasBroadcast: v += bias_val; break;
                case EVTNodeKind::kReLU: v = std::max(0.0, v); break;
                case EVTNodeKind::kGELU:
                    v = 0.5 * v * (1.0 + std::tanh(0.7978845608 * (v + 0.044715 * v * v * v)));
                    break;
                case EVTNodeKind::kSiLU: v = v / (1.0 + std::exp(-v)); break;
                case EVTNodeKind::kResidualAdd: v += c_val; break;
                case EVTNodeKind::kClamp: v = std::min(n.param1, std::max(n.param0, v)); break;
                case EVTNodeKind::kQuantizeFP8: v = std::max(-448.0, std::min(448.0, v)); break;
                case EVTNodeKind::kCollectiveSignal:
                case EVTNodeKind::kStoreD: break;
            }
        }
        return v;
    }

    // Emits register-level CUDA/HIP statements implementing this EVT sequence.
    std::vector<std::string> emit_device_lines() const {
        std::vector<std::string> lines;
        lines.push_back("float val = alpha * acc_scalar + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);");
        for (const auto& n : nodes_) {
            switch (n.kind) {
                case EVTNodeKind::kBiasBroadcast:
                    lines.push_back("if (bias) val += static_cast<float>(bias[col]);");
                    break;
                case EVTNodeKind::kReLU:
                    lines.push_back("val = fmaxf(val, 0.0f);");
                    break;
                case EVTNodeKind::kGELU:
                    lines.push_back("val = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));");
                    break;
                case EVTNodeKind::kSiLU:
                    lines.push_back("val = val / (1.0f + expf(-val));");
                    break;
                case EVTNodeKind::kResidualAdd:
                    lines.push_back("val += (C ? static_cast<float>(C[out_idx]) : 0.0f);");
                    break;
                case EVTNodeKind::kClamp:
                    lines.push_back("val = fminf(fmaxf(val, " + std::to_string(n.param0) + "f), " +
                                    std::to_string(n.param1) + "f);");
                    break;
                case EVTNodeKind::kQuantizeFP8:
                    lines.push_back("val = fminf(fmaxf(val, -448.0f), 448.0f);");
                    break;
                case EVTNodeKind::kStoreD:
                    lines.push_back("if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);");
                    break;
                case EVTNodeKind::kCollectiveSignal:
                    lines.push_back("// Flux-style tile completion signal overlaps peer collective copy with remaining tiles.");
                    lines.push_back("if (tid == 0) { __threadfence_system(); }");
                    break;
                default:
                    break;
            }
        }
        return lines;
    }

private:
    std::vector<EVTNode> nodes_;
};

} // namespace atlas::ir::tensor
