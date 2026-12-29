#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "backends/common/target_info.h"
#include "compiler/scheduling/schedule_tree.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::autotuning {

// Discrete candidate configuration in the GEMM autotuning search space.
struct TuningConfig {
    uint32_t block_tile_m = 128;
    uint32_t block_tile_n = 128;
    uint32_t block_tile_k = 64;
    uint32_t num_warps = 8;
    uint32_t pipeline_stages = 3;
    uint32_t swizzle_bits = 3;
    uint32_t cluster_m = 1;
    uint32_t cluster_n = 1;
    uint32_t split_k = 1;
    bool warp_specialized = false;
    bool use_tmem = false;
    bool use_lds_direct_load = false;
    bool xcd_swizzle = false;

    // Converts a tuning candidate into a full compiler GemmSchedule for a target GPU.
    compiler::scheduling::GemmSchedule to_schedule(const ir::tensor::GemmSpec& spec,
                                                   const backends::TargetInfo& target) const {
        auto base = compiler::scheduling::generate_initial_gemm_schedule(spec, target).schedule();
        base.block_m = block_tile_m;
        base.block_n = block_tile_n;
        base.block_k = block_tile_k;
        base.num_warps = num_warps;
        base.threads_per_block = num_warps * target.warp_size;
        base.pipeline_stages = pipeline_stages;
        base.swizzle_bits = swizzle_bits;
        base.cluster_m = cluster_m;
        base.cluster_n = cluster_n;
        base.split_k = split_k;
        base.warp_specialized = warp_specialized;
        base.use_tmem = use_tmem && (target.tensor_memory_bytes_per_sm > 0);
        base.use_lds_direct_load = use_lds_direct_load && target.supports_direct_global_to_lds;
        base.xcd_swizzle = xcd_swizzle && (target.xcd_count > 1);
        return base;
    }
};

// Enumerates candidate GEMM schedules tailored to H100, H200, B200, CDNA2, or CDNA3.
class SearchSpace {
public:
    void add_candidate(TuningConfig cfg) { candidates_.push_back(cfg); }
    const std::vector<TuningConfig>& candidates() const { return candidates_; }
    size_t size() const { return candidates_.size(); }

    // Generates architecture-valid GEMM tile, stage, cluster, and split-K candidates.
    static SearchSpace generate_for_gemm(const ir::tensor::GemmSpec& spec,
                                         const backends::TargetInfo& target) {
        SearchSpace space;
        const bool is_fp8 = ir::Type{spec.input_dtype, 1}.is_fp8();
        if (target.vendor == backends::Vendor::kNVIDIA) {
            const bool is_a100 = (target.arch == backends::TargetArch::kNvidiaA100);
            const bool is_sm120 = (target.arch == backends::TargetArch::kNvidiaRTX5070Ti);
            std::vector<uint32_t> bm_opts = is_sm120
                                                ? ((spec.m >= 128) ? std::vector<uint32_t>{128}
                                                                   : std::vector<uint32_t>{64, 128})
                                                : std::vector<uint32_t>{64, 128};
            std::vector<uint32_t> bn_opts = is_sm120 ? std::vector<uint32_t>{128}
                                                     : std::vector<uint32_t>{128, 256};
            std::vector<uint32_t> bk_opts = is_sm120
                                                ? (is_fp8 ? std::vector<uint32_t>{64}
                                                          : std::vector<uint32_t>{32})
                                                : ((is_fp8 && target.supports_native_fp8)
                                                       ? std::vector<uint32_t>{64, 128}
                                                       : std::vector<uint32_t>{32, 64});
            std::vector<uint32_t> stage_opts = (target.arch == backends::TargetArch::kNvidiaH200 ||
                                                target.arch == backends::TargetArch::kNvidiaB200)
                                                   ? std::vector<uint32_t>{3, 4, 5}
                                                   : (is_sm120 ? std::vector<uint32_t>{2, 3}
                                                               : std::vector<uint32_t>{2, 3, 4});
            std::vector<uint32_t> sk_opts = is_sm120 ? std::vector<uint32_t>{1u}
                                                     : std::vector<uint32_t>{1u, 2u};
            for (uint32_t bm : bm_opts) {
                for (uint32_t bn : bn_opts) {
                    for (uint32_t bk : bk_opts) {
                        for (uint32_t st : stage_opts) {
                            for (uint32_t sk : sk_opts) {
                                TuningConfig c;
                                c.block_tile_m = bm;
                                c.block_tile_n = bn;
                                c.block_tile_k = bk;
                                c.num_warps = (is_a100 || is_sm120 || target.supports_tcgen05) ? 8u : 12u;
                                c.pipeline_stages = st;
                                c.swizzle_bits = 3u;
                                c.cluster_m = target.default_cluster_m;
                                c.cluster_n = target.default_cluster_n;
                                c.split_k = sk;
                                c.warp_specialized = target.supports_warp_specialization;
                                c.use_tmem = target.supports_tcgen05;
                                space.add_candidate(c);
                            }
                        }
                    }
                }
            }
        } else {
            // CDNA1/CDNA2/CDNA3 search space constrained by 64 KB LDS and 64-lane wavefront occupancy.
            std::vector<uint32_t> bm_opts = (target.arch == backends::TargetArch::kAmdCDNA3)
                                                ? std::vector<uint32_t>{64, 128, 256}
                                                : std::vector<uint32_t>{64, 128};
            std::vector<uint32_t> bn_opts = {64, 128};
            std::vector<uint32_t> bk_opts = (is_fp8 && target.supports_native_fp8)
                                                ? std::vector<uint32_t>{32, 64}
                                                : std::vector<uint32_t>{16, 32};
            for (uint32_t bm : bm_opts) {
                for (uint32_t bn : bn_opts) {
                    for (uint32_t bk : bk_opts) {
                        for (uint32_t st : {2u, 3u}) {
                            for (uint32_t sk : {1u, 2u}) {
                                TuningConfig c;
                                c.block_tile_m = bm;
                                c.block_tile_n = bn;
                                c.block_tile_k = bk;
                                c.num_warps = 4;
                                c.pipeline_stages = st;
                                c.swizzle_bits = 3;
                                c.split_k = sk;
                                c.use_lds_direct_load = target.supports_direct_global_to_lds;
                                c.xcd_swizzle = (target.xcd_count > 1);
                                space.add_candidate(c);
                            }
                        }
                    }
                }
            }
        }
        return space;
    }

private:
    std::vector<TuningConfig> candidates_;
};

// Result returned by grid or evolutionary GEMM autotuning search.
struct SearchResult {
    TuningConfig best_config;
    double best_cost_us = 1e18;
    double predicted_tflops = 0.0;
    size_t evaluated_count = 0;
    size_t pruned_count = 0;
};

// Profiling latency summary for a candidate GEMM kernel execution.
struct ProfileMetrics {
    double median_us = 0.0;
    double p95_us = 0.0;
    double achieved_tflops = 0.0;
    double effective_bandwidth_gbps = 0.0;
    int warmup_iters = 0;
    int measure_iters = 0;
};

// Hardware counter snapshot mirroring CUPTI and ROCProfiler metrics.
struct HardwareCounterSnapshot {
    std::string profiler_backend;
    double tensor_core_util_pct = 0.0;
    double hbm_bw_util_pct = 0.0;
    double l2_hit_rate_pct = 0.0;
    double achieved_occupancy_pct = 0.0;
    uint32_t smem_bank_conflicts_per_req = 0;
};

// Numerical verification summary comparing GPU output against FP64 CPU reference.
struct NumericalCheckResult {
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    double cosine_similarity = 1.0;
    bool has_nan_or_inf = false;
    bool passed = false;
};

} // namespace atlas::autotuning
