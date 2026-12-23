#include <algorithm>
#include <cmath>
#include "autotuning/modeling/cost_model.h"

namespace atlas::autotuning {

// Computes high-precision FP64 reference GEMM with fused bias/activation epilogue.
std::vector<float> compute_reference_gemm(const std::vector<float>& a,
                                          const std::vector<float>& b,
                                          const std::vector<float>& c,
                                          const std::vector<float>& bias,
                                          const ir::tensor::GemmSpec& spec) {
    const int64_t M = spec.m;
    const int64_t N = spec.n;
    const int64_t K = spec.k;
    if (M <= 0 || N <= 0 || K <= 0) return {};

    std::vector<float> out(static_cast<size_t>(M * N), 0.0f);
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                double av = static_cast<double>(a[static_cast<size_t>(i * K + k)]);
                double bv = static_cast<double>(b[static_cast<size_t>(k * N + j)]);
                acc += av * bv;
            }
            double val = spec.alpha * acc;
            if (!c.empty() && spec.beta != 0.0) {
                val += spec.beta * static_cast<double>(c[static_cast<size_t>(i * N + j)]);
            }
            if (!bias.empty() &&
                (spec.epilogue == ir::tensor::EpilogueKind::kBias ||
                 spec.epilogue == ir::tensor::EpilogueKind::kBiasReLU ||
                 spec.epilogue == ir::tensor::EpilogueKind::kBiasGELU)) {
                val += static_cast<double>(bias[static_cast<size_t>(j)]);
            }
            if (spec.epilogue == ir::tensor::EpilogueKind::kBiasReLU) {
                val = std::max(0.0, val);
            } else if (spec.epilogue == ir::tensor::EpilogueKind::kBiasGELU) {
                val = 0.5 * val * (1.0 + std::tanh(0.7978845608 * (val + 0.044715 * val * val * val)));
            } else if (spec.epilogue == ir::tensor::EpilogueKind::kResidualAdd && !c.empty()) {
                val += static_cast<double>(c[static_cast<size_t>(i * N + j)]);
            }
            out[static_cast<size_t>(i * N + j)] = static_cast<float>(val);
        }
    }
    return out;
}

} // namespace atlas::autotuning
