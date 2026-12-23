#include "autotuning/modeling/cost_model.h"

namespace atlas::autotuning {

// Exhaustively evaluates feasible GEMM configs after pruning hardware resource violations.
SearchResult run_grid_search(const ir::tensor::GemmSpec& spec,
                             const backends::TargetInfo& target,
                             const SearchSpace& space,
                             const CostModel& model) {
    SearchResult result;
    for (const auto& cfg : space.candidates()) {
        auto breakdown = model.evaluate_gemm(spec, cfg, target);
        if (!breakdown.feasible) {
            ++result.pruned_count;
            continue;
        }
        ++result.evaluated_count;
        if (breakdown.total_us < result.best_cost_us) {
            result.best_cost_us = breakdown.total_us;
            result.predicted_tflops = breakdown.achieved_tflops;
            result.best_config = cfg;
        }
    }
    return result;
}

} // namespace atlas::autotuning
