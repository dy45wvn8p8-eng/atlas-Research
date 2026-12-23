#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include "backends/common/target_info.h"

namespace atlas::compiler::scheduling {

// Tile scheduling policy inspired by CUTLASS 3.x Stream-K/Persistent and CK XCD schedulers.
enum class TileSchedulerKind : uint8_t {
    kDataParallel = 0,
    kSplitK,
    kStreamK,
    kPersistentCluster,
    kPersistentXcdSwizzle,
};

inline const char* scheduler_kind_name(TileSchedulerKind k) {
    switch (k) {
        case TileSchedulerKind::kSplitK: return "split_k";
        case TileSchedulerKind::kStreamK: return "stream_k";
        case TileSchedulerKind::kPersistentCluster: return "persistent_cluster";
        case TileSchedulerKind::kPersistentXcdSwizzle: return "persistent_xcd_swizzle";
        default: return "data_parallel";
    }
}

// Computed grid launch geometry, Stream-K partial-tile split, and wave efficiency estimate.
struct TileSchedulerPlan {
    TileSchedulerKind kind = TileSchedulerKind::kDataParallel;
    uint32_t grid_x = 1;
    uint32_t grid_y = 1;
    uint32_t grid_z = 1;
    uint64_t total_output_tiles = 1;
    uint64_t sk_tiles = 0;
    uint64_t dp_tiles = 0;
    uint32_t active_ctas = 1;
    size_t fixup_workspace_bytes = 0;
    double wave_efficiency = 1.0;
};

// Selects an optimal GEMM tile scheduler balancing wave quantization against Stream-K fixup cost.
inline TileSchedulerPlan plan_tile_scheduler(int64_t m, int64_t n, int64_t k,
                                             uint32_t block_m, uint32_t block_n, uint32_t block_k,
                                             uint32_t split_k, uint32_t active_blocks_per_cu,
                                             const backends::TargetInfo& target) {
    TileSchedulerPlan plan;
    const uint64_t tiles_m = static_cast<uint64_t>((m + block_m - 1) / std::max(1u, block_m));
    const uint64_t tiles_n = static_cast<uint64_t>((n + block_n - 1) / std::max(1u, block_n));
    const uint64_t k_iters = static_cast<uint64_t>((k + block_k - 1) / std::max(1u, block_k));
    plan.total_output_tiles = std::max<uint64_t>(1, tiles_m * tiles_n);

    const uint64_t ctas_per_wave = std::max<uint64_t>(1, target.compute_units * std::max(1u, active_blocks_per_cu));
    const uint64_t dp_waves = (plan.total_output_tiles + ctas_per_wave - 1) / ctas_per_wave;
    const double dp_wave_eff = static_cast<double>(plan.total_output_tiles) /
                               static_cast<double>(dp_waves * ctas_per_wave);

    if (split_k > 1) {
        plan.kind = TileSchedulerKind::kSplitK;
        plan.grid_x = static_cast<uint32_t>(tiles_n);
        plan.grid_y = static_cast<uint32_t>(tiles_m);
        plan.grid_z = split_k;
        plan.dp_tiles = plan.total_output_tiles;
        plan.active_ctas = static_cast<uint32_t>(plan.total_output_tiles * split_k);
        plan.fixup_workspace_bytes = static_cast<size_t>(m * n) * 4u * split_k;
        const uint64_t waves = (plan.active_ctas + ctas_per_wave - 1) / ctas_per_wave;
        plan.wave_efficiency = static_cast<double>(plan.active_ctas) / static_cast<double>(waves * ctas_per_wave);
        return plan;
    }

    // Activate Stream-K when trailing wave quantization drops below 82% efficiency with deep K.
    if (dp_wave_eff < 0.82 && k_iters >= 8 && plan.total_output_tiles < ctas_per_wave * 4) {
        plan.kind = TileSchedulerKind::kStreamK;
        const uint64_t full_waves = plan.total_output_tiles / ctas_per_wave;
        plan.dp_tiles = (full_waves > 0 ? (full_waves - 1) : 0) * ctas_per_wave;
        plan.sk_tiles = plan.total_output_tiles - plan.dp_tiles;
        plan.active_ctas = static_cast<uint32_t>(ctas_per_wave);
        plan.grid_x = plan.active_ctas;
        plan.grid_y = 1;
        plan.grid_z = 1;
        plan.fixup_workspace_bytes = static_cast<size_t>(plan.active_ctas) * block_m * block_n * 4u;
        // Stream-K splits MAC iterations uniformly across all SMs/CUs, achieving ~96% wave balance.
        plan.wave_efficiency = 0.96;
        return plan;
    }

    if (target.xcd_count > 1 && plan.total_output_tiles >= target.compute_units) {
        plan.kind = TileSchedulerKind::kPersistentXcdSwizzle;
        plan.grid_x = static_cast<uint32_t>(tiles_n);
        plan.grid_y = static_cast<uint32_t>(tiles_m);
        plan.dp_tiles = plan.total_output_tiles;
        plan.active_ctas = target.compute_units;
        plan.wave_efficiency = std::min(1.0, dp_wave_eff * 1.03);
        return plan;
    }

    if (target.supports_cluster && target.default_cluster_m > 1 && plan.total_output_tiles >= target.compute_units) {
        plan.kind = TileSchedulerKind::kPersistentCluster;
        plan.grid_x = static_cast<uint32_t>(tiles_n);
        plan.grid_y = static_cast<uint32_t>(((tiles_m + target.default_cluster_m - 1) / target.default_cluster_m) *
                                            target.default_cluster_m);
        plan.dp_tiles = plan.total_output_tiles;
        plan.active_ctas = target.compute_units;
        plan.wave_efficiency = dp_wave_eff;
        return plan;
    }

    plan.kind = TileSchedulerKind::kDataParallel;
    plan.grid_x = static_cast<uint32_t>(tiles_n);
    plan.grid_y = static_cast<uint32_t>(tiles_m);
    plan.dp_tiles = plan.total_output_tiles;
    plan.active_ctas = static_cast<uint32_t>(plan.total_output_tiles);
    plan.wave_efficiency = dp_wave_eff;
    return plan;
}

} // namespace atlas::compiler::scheduling
