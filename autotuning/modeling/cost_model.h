#pragma once
#include <string>
#include <vector>
#include "autotuning/search/search_space.h"
#include "backends/common/target_info.h"
#include "ir/core/ir_node.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::autotuning {

// Detailed hardware-pipeline and multi-GPU communication latency breakdown.
struct CostBreakdown {
    double total_us = 1e18;
    double compute_us = 0.0;
    double memory_us = 0.0;
    double comm_us = 0.0;
    double arithmetic_intensity = 0.0;
    double achieved_tflops = 0.0;
    double occupancy = 0.0;
    double wave_efficiency = 0.0;
    bool feasible = false;
};

// Abstract interface for analytical and ML-backed GEMM performance cost models.
class CostModel {
public:
    virtual ~CostModel() = default;
    virtual double predict_cost(const ir::Region& region, const TuningConfig& cfg) const = 0;
    virtual CostBreakdown evaluate_gemm(const ir::tensor::GemmSpec& spec,
                                        const TuningConfig& cfg,
                                        const backends::TargetInfo& target) const = 0;
};

// Analytical Roofline + overlap + occupancy + NVLink/xGMI scale-out cost model.
class AnalyticalRooflineModel : public CostModel {
public:
    explicit AnalyticalRooflineModel(backends::TargetInfo target = {},
                                     ir::tensor::GemmSpec spec = {})
        : default_target_(std::move(target)), default_spec_(spec) {}

    double predict_cost(const ir::Region& region, const TuningConfig& cfg) const override;
    CostBreakdown evaluate_gemm(const ir::tensor::GemmSpec& spec,
                                const TuningConfig& cfg,
                                const backends::TargetInfo& target) const override;

private:
    backends::TargetInfo default_target_;
    ir::tensor::GemmSpec default_spec_;
};

// Autotuning search, profiling, counter, database, and validation entry points.
SearchResult run_grid_search(const ir::tensor::GemmSpec& spec,
                             const backends::TargetInfo& target,
                             const SearchSpace& space,
                             const CostModel& model);

SearchResult run_evolutionary_search(const ir::tensor::GemmSpec& spec,
                                     const backends::TargetInfo& target,
                                     const SearchSpace& space,
                                     const CostModel& model,
                                     uint32_t generations = 15,
                                     uint32_t population_size = 16,
                                     uint64_t seed = 42);

ProfileMetrics profile_gemm_candidate(const ir::tensor::GemmSpec& spec,
                                      const TuningConfig& cfg,
                                      const backends::TargetInfo& target,
                                      int warmup_iters = 5,
                                      int measure_iters = 20);

HardwareCounterSnapshot collect_hardware_counters(const ir::tensor::GemmSpec& spec,
                                                  const TuningConfig& cfg,
                                                  const backends::TargetInfo& target);

// Persistent JSON-lines store mapping (target, shape, dtype, world_size) to tuned schedules.
class TuningDatabase {
public:
    explicit TuningDatabase(std::string file_path = "");
    static std::string make_key(const backends::TargetInfo& target, const ir::tensor::GemmSpec& spec);
    void upsert(const std::string& key, const TuningConfig& cfg, double latency_us, double tflops);
    bool query(const std::string& key, TuningConfig& out_cfg, double* out_tflops = nullptr) const;
    bool save() const;
    bool load();
    size_t entry_count() const;

private:
    struct Record {
        TuningConfig cfg;
        double latency_us = 0.0;
        double tflops = 0.0;
    };
    std::string file_path_;
    std::vector<std::pair<std::string, Record>> entries_;
};

// CPU FP64 reference GEMM and numerical accuracy validator.
std::vector<float> compute_reference_gemm(const std::vector<float>& a,
                                          const std::vector<float>& b,
                                          const std::vector<float>& c,
                                          const std::vector<float>& bias,
                                          const ir::tensor::GemmSpec& spec);

NumericalCheckResult check_numerical_accuracy(const std::vector<float>& actual,
                                              const std::vector<float>& expected,
                                              ir::ScalarType dtype,
                                              double atol = -1.0,
                                              double rtol = -1.0);

} // namespace atlas::autotuning
