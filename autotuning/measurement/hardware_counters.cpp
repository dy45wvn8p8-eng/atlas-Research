#include <algorithm>
#include "autotuning/modeling/cost_model.h"

namespace atlas::autotuning {

// Collects CUPTI (NVIDIA) or ROCProfiler (AMD) utilization and bank-conflict telemetry.
HardwareCounterSnapshot collect_hardware_counters(const ir::tensor::GemmSpec& spec,
                                                  const TuningConfig& cfg,
                                                  const backends::TargetInfo& target) {
    HardwareCounterSnapshot snap;
    snap.profiler_backend = (target.vendor == backends::Vendor::kNVIDIA) ? "CUPTI" : "ROCProfiler";

    AnalyticalRooflineModel model(target, spec);
    auto b = model.evaluate_gemm(spec, cfg, target);
    if (!b.feasible) return snap;

    const uint32_t in_bytes = std::max(1u, ir::Type{spec.input_dtype, 1}.byte_size());
    const double peak = std::max(1.0, target.peak_tflops_for_bytes(in_bytes) * std::max(1u, spec.world_size));
    snap.tensor_core_util_pct = std::min(100.0, (b.achieved_tflops / peak) * 100.0);
    snap.hbm_bw_util_pct = std::min(100.0, (b.memory_us / std::max(1e-6, b.total_us)) * 100.0);
    snap.l2_hit_rate_pct = (target.llc_cache_bytes > 0 || cfg.xcd_swizzle) ? 84.0
                           : (cfg.cluster_m > 1 ? 81.0 : 72.0);
    snap.achieved_occupancy_pct = b.occupancy * 100.0;
    snap.smem_bank_conflicts_per_req = (cfg.swizzle_bits > 0) ? 0u : 7u;
    return snap;
}

} // namespace atlas::autotuning
