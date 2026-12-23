#include <algorithm>
#include <cmath>
#include "autotuning/modeling/cost_model.h"

namespace atlas::autotuning {

// Validates kernel outputs against FP64 CPU reference with dtype-calibrated tolerances.
NumericalCheckResult check_numerical_accuracy(const std::vector<float>& actual,
                                              const std::vector<float>& expected,
                                              ir::ScalarType dtype,
                                              double atol,
                                              double rtol) {
    NumericalCheckResult res;
    if (actual.size() != expected.size() || actual.empty()) return res;

    if (atol < 0.0 || rtol < 0.0) {
        // Assign precision-aware tolerances for FP32, FP16, BF16, and FP8 GEMM kernels.
        switch (dtype) {
            case ir::ScalarType::kFP32: atol = 1e-4; rtol = 1e-4; break;
            case ir::ScalarType::kFP16: atol = 1e-2; rtol = 1e-2; break;
            case ir::ScalarType::kBF16: atol = 2e-2; rtol = 2e-2; break;
            case ir::ScalarType::kFP8E4M3:
            case ir::ScalarType::kFP8E5M2: atol = 5e-2; rtol = 5e-2; break;
            default: atol = 1e-2; rtol = 1e-2; break;
        }
    }

    double dot = 0.0, norm_a = 0.0, norm_e = 0.0;
    bool all_within_tol = true;
    for (size_t i = 0; i < actual.size(); ++i) {
        double a = static_cast<double>(actual[i]);
        double e = static_cast<double>(expected[i]);
        if (!std::isfinite(a) || !std::isfinite(e)) {
            res.has_nan_or_inf = true;
            res.passed = false;
            return res;
        }
        double diff = std::abs(a - e);
        double rel = diff / std::max(1e-8, std::abs(e));
        res.max_abs_error = std::max(res.max_abs_error, diff);
        res.max_rel_error = std::max(res.max_rel_error, rel);
        if (diff > atol + rtol * std::abs(e)) all_within_tol = false;
        dot += a * e;
        norm_a += a * a;
        norm_e += e * e;
    }

    double denom = std::sqrt(norm_a) * std::sqrt(norm_e);
    res.cosine_similarity = (denom > 1e-12) ? (dot / denom) : 1.0;
    res.passed = !res.has_nan_or_inf && all_within_tol;
    return res;
}

} // namespace atlas::autotuning
