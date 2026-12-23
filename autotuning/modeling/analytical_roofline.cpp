#include <algorithm>
#include <cmath>
#include "autotuning/modeling/cost_model.h"
#include "compiler/optimization/pass_manager.h"
#include "compiler/scheduling/tile_scheduler.h"
#include "runtime/distributed/communicator.h"

namespace atlas::autotuning {

// Evaluates hardware-calibrated Roofline + Stream-K + Flux collective overlap latency.
CostBreakdown AnalyticalRooflineModel::evaluate_gemm(const ir::tensor::GemmSpec& spec,
                                                     const TuningConfig& cfg,
                                                     const backends::TargetInfo& target) const {
    CostBreakdown out;
    if (spec.m <= 0 || spec.n <= 0 || spec.k <= 0 || target.compute_units == 0) return out;

    auto sched = cfg.to_schedule(spec, target);
    auto fp = compiler::analysis::estimate_memory_footprint(spec, sched, target);
    if (!fp.fits_hardware) return out;

    auto dist = runtime::distributed::plan_distributed_gemm(spec, target);
    const double m = static_cast<double>(dist.local_m);
    const double n = static_cast<double>(dist.local_n);
    const double k = static_cast<double>(dist.local_k);
    const double total_flops = 2.0 * static_cast<double>(spec.m) * spec.n * spec.k;
    const double local_flops = 2.0 * m * n * k;

    const uint32_t in_bytes = std::max(1u, ir::Type{spec.input_dtype, 1}.byte_size());
    const uint32_t out_bytes = std::max(1u, ir::Type{spec.output_dtype, 1}.byte_size());
    const bool is_bf16 = (spec.input_dtype == ir::ScalarType::kBF16);

    // Use Stream-K / Persistent tile scheduler to quantify wave efficiency accurately.
    auto tile_plan = compiler::scheduling::plan_tile_scheduler(
        dist.local_m, dist.local_n, dist.local_k,
        cfg.block_tile_m, cfg.block_tile_n, cfg.block_tile_k,
        cfg.split_k, fp.active_blocks_per_cu, target);
    const double wave_eff = tile_plan.wave_efficiency;

    const double tile_reuse_a = std::max(1.0, static_cast<double>(cfg.block_tile_n) / 16.0);
    const double tile_reuse_b = std::max(1.0, static_cast<double>(cfg.block_tile_m) / 16.0);
    const double multicast_gain = (cfg.cluster_m > 1 || cfg.xcd_swizzle) ? 0.85 : 1.0;
    const double l2_factor = (target.llc_cache_bytes > 0) ? 0.82
                             : (target.l2_cache_bytes >= 100u * 1024u * 1024u ? 0.80 : 0.90);

    const double hbm_bytes =
        ((m * k * in_bytes) * (1.0 + 1.0 / tile_reuse_a) +
         (k * n * in_bytes) * (1.0 + 1.0 / tile_reuse_b)) * multicast_gain * l2_factor +
        (m * n * out_bytes * std::max(1u, cfg.split_k));

    double peak_tflops = target.peak_tflops_for_dtype(in_bytes, is_bf16);
    double arch_eff = 0.84;
    if (cfg.warp_specialized && target.supports_warp_specialization) arch_eff += 0.05;
    if (cfg.use_tmem && target.supports_tcgen05) arch_eff += 0.04;
    if (cfg.use_lds_direct_load && target.supports_direct_global_to_lds) arch_eff += 0.03;
    if (target.arch == backends::TargetArch::kAmdCDNA1) arch_eff -= 0.04;
    if (cfg.swizzle_bits == 0) arch_eff *= 0.72;
    if (!target.supports_native_fp8 && in_bytes == 1) arch_eff *= 0.80;

    const double eff_tflops = peak_tflops * std::min(0.95, arch_eff) * std::max(0.25, wave_eff);
    const double compute_us = (local_flops / (eff_tflops * 1e12)) * 1e6;
    const double memory_us = (hbm_bytes / (target.hbm_bandwidth_gbps * 1e9)) * 1e6;

    const double overlap = std::min(0.92, 0.45 + 0.14 * static_cast<double>(cfg.pipeline_stages));
    const double kernel_us = std::max(compute_us, memory_us) +
                             (1.0 - overlap) * std::min(compute_us, memory_us);
    const double fixup_us = (tile_plan.fixup_workspace_bytes > 0)
                                ? (static_cast<double>(tile_plan.fixup_workspace_bytes) /
                                   (target.hbm_bandwidth_gbps * 1e9)) * 1e6 * 0.5
                                : 0.0;
    const double local_exec_us = kernel_us + fixup_us;

    // Flux-style fused collectives overlap peer NVLink/xGMI transfers with active compute waves.
    double total_us = local_exec_us + dist.estimated_comm_us;
    if (dist.comm_overlap_ratio > 0.0 && dist.estimated_comm_us > 0.0) {
        total_us = std::max(local_exec_us, dist.estimated_comm_us) +
                   (1.0 - dist.comm_overlap_ratio) * std::min(local_exec_us, dist.estimated_comm_us);
    }

    out.feasible = true;
    out.compute_us = compute_us;
    out.memory_us = memory_us;
    out.comm_us = dist.estimated_comm_us;
    out.total_us = total_us;
    out.arithmetic_intensity = local_flops / std::max(1.0, hbm_bytes);
    out.achieved_tflops = (total_flops / (out.total_us * 1e-6)) / 1e12;
    out.occupancy = fp.occupancy_ratio;
    out.wave_efficiency = wave_eff;
    return out;
}

double AnalyticalRooflineModel::predict_cost(const ir::Region& region, const TuningConfig& cfg) const {
    ir::tensor::GemmSpec spec = default_spec_;
    if (region.has_attr("gemm_m")) {
        spec.m = region.get_attr_or<int64_t>("gemm_m", spec.m);
        spec.n = region.get_attr_or<int64_t>("gemm_n", spec.n);
        spec.k = region.get_attr_or<int64_t>("gemm_k", spec.k);
    }
    return evaluate_gemm(spec, cfg, default_target_).total_us;
}

} // namespace atlas::autotuning
