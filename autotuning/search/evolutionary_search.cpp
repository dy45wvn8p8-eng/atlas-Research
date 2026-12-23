#include <algorithm>
#include <random>
#include <vector>
#include "autotuning/modeling/cost_model.h"

namespace atlas::autotuning {

namespace {

// Mutates a candidate tile, pipeline stage, or split-K parameter within hardware bounds.
TuningConfig mutate_config(TuningConfig cfg, const backends::TargetInfo& target, std::mt19937_64& rng) {
    const std::vector<uint32_t> tile_opts = (target.vendor == backends::Vendor::kNVIDIA)
                                                ? std::vector<uint32_t>{64, 128, 256}
                                                : std::vector<uint32_t>{64, 128, 256};
    const std::vector<uint32_t> k_opts = (target.vendor == backends::Vendor::kNVIDIA)
                                             ? std::vector<uint32_t>{32, 64, 128}
                                             : std::vector<uint32_t>{16, 32, 64};
    const std::vector<uint32_t> stage_opts = (target.vendor == backends::Vendor::kNVIDIA)
                                                 ? std::vector<uint32_t>{2, 3, 4, 5}
                                                 : std::vector<uint32_t>{2, 3};

    switch (rng() % 5) {
        case 0: cfg.block_tile_m = tile_opts[rng() % tile_opts.size()]; break;
        case 1: cfg.block_tile_n = tile_opts[rng() % tile_opts.size()]; break;
        case 2: cfg.block_tile_k = k_opts[rng() % k_opts.size()]; break;
        case 3: cfg.pipeline_stages = stage_opts[rng() % stage_opts.size()]; break;
        case 4: cfg.split_k = (rng() % 2 == 0) ? 1u : 2u; break;
    }
    return cfg;
}

// Recombines two parent GEMM schedules via uniform parameter crossover.
TuningConfig crossover(const TuningConfig& a, const TuningConfig& b, std::mt19937_64& rng) {
    TuningConfig child = a;
    if (rng() & 1) child.block_tile_n = b.block_tile_n;
    if (rng() & 1) child.block_tile_k = b.block_tile_k;
    if (rng() & 1) child.pipeline_stages = b.pipeline_stages;
    if (rng() & 1) child.split_k = b.split_k;
    return child;
}

} // namespace

// Evolves a population of GEMM schedules using tournament selection, crossover, and mutation.
SearchResult run_evolutionary_search(const ir::tensor::GemmSpec& spec,
                                     const backends::TargetInfo& target,
                                     const SearchSpace& space,
                                     const CostModel& model,
                                     uint32_t generations,
                                     uint32_t population_size,
                                     uint64_t seed) {
    SearchResult result;
    if (space.candidates().empty()) return result;

    std::mt19937_64 rng(seed);
    struct Individual {
        TuningConfig cfg;
        CostBreakdown score;
    };

    std::vector<Individual> pop;
    pop.reserve(population_size);
    for (uint32_t i = 0; i < population_size; ++i) {
        const auto& c = space.candidates()[rng() % space.candidates().size()];
        auto sc = model.evaluate_gemm(spec, c, target);
        if (!sc.feasible) ++result.pruned_count;
        else ++result.evaluated_count;
        pop.push_back({c, sc});
    }

    auto sort_pop = [&]() {
        std::sort(pop.begin(), pop.end(), [](const Individual& x, const Individual& y) {
            return x.score.total_us < y.score.total_us;
        });
    };

    sort_pop();
    for (uint32_t g = 0; g < generations; ++g) {
        const size_t elite_count = std::max<size_t>(2, population_size / 4);
        std::vector<Individual> next_gen(pop.begin(), pop.begin() + static_cast<std::ptrdiff_t>(std::min(elite_count, pop.size())));

        while (next_gen.size() < population_size) {
            const auto& p1 = pop[rng() % std::min<size_t>(elite_count * 2, pop.size())].cfg;
            const auto& p2 = pop[rng() % pop.size()].cfg;
            TuningConfig child = mutate_config(crossover(p1, p2, rng), target, rng);
            auto sc = model.evaluate_gemm(spec, child, target);
            if (!sc.feasible) ++result.pruned_count;
            else ++result.evaluated_count;
            next_gen.push_back({child, sc});
        }
        pop = std::move(next_gen);
        sort_pop();
    }

    if (!pop.empty() && pop.front().score.feasible) {
        result.best_config = pop.front().cfg;
        result.best_cost_us = pop.front().score.total_us;
        result.predicted_tflops = pop.front().score.achieved_tflops;
    }
    return result;
}

} // namespace atlas::autotuning
