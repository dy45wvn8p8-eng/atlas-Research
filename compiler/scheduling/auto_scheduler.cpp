#include <algorithm>
#include "backends/nvidia/target/sm_arch.h"
#include "compiler/scheduling/schedule_tree.h"

namespace atlas::compiler::scheduling {

// Generates a hardware-calibrated GEMM schedule for A100/H100/H200/B200 and CDNA1/2/3.
ScheduleTree generate_initial_gemm_schedule(const ir::tensor::GemmSpec& spec,
                                            const backends::TargetInfo& target) {
    GemmSchedule s;
    const bool is_fp8 = ir::Type{spec.input_dtype, 1}.is_fp8();
    const bool is_bf16 = (spec.input_dtype == ir::ScalarType::kBF16);
    const uint32_t elem_bytes = ir::Type{spec.input_dtype, 1}.byte_size();
    s.vector_width = std::max(1u, 16u / std::max(1u, elem_bytes));
    s.sharding = spec.sharding;
    s.world_size = std::max(1u, spec.world_size);
    s.split_k = std::max(1u, spec.split_k);
    s.fuse_epilogue = (spec.epilogue != ir::tensor::EpilogueKind::kNone);

    switch (target.arch) {
        case backends::TargetArch::kNvidiaA100: {
            // Ampere A100: 3-stage cp.async + ldmatrix + warp-level mma.sync.m16n8k16 inside 163 KB SMEM.
            s.block_m = 128;
            s.block_n = (spec.n >= 2048) ? 256 : 128;
            s.block_k = 32;
            s.warp_m = 64;
            s.warp_n = (s.block_n >= 256) ? 64 : 64;
            s.mma_m = 16;
            s.mma_n = 8;
            s.mma_k = 16;
            s.num_warps = 8;
            s.threads_per_block = 256;
            s.pipeline_stages = (s.block_n == 256) ? 3 : 4;
            s.swizzle_bits = 3;
            s.cluster_m = 1;
            s.cluster_n = 1;
            s.use_cp_async = true;
            s.use_ldmatrix = true;
            break;
        }
        case backends::TargetArch::kNvidiaH100: {
            // Hopper H100: warp-specialized TMA + WGMMA with 2x1 cluster multicast.
            s.block_m = 128;
            s.block_n = (spec.n >= 2048) ? 256 : 128;
            s.block_k = is_fp8 ? 128 : 64;
            s.warp_m = 64;
            s.warp_n = s.block_n;
            s.mma_m = 64;
            s.mma_n = (s.block_n >= 256) ? 256 : 128;
            s.mma_k = is_fp8 ? 32 : 16;
            s.num_warps = 12;
            s.threads_per_block = 384;
            s.pipeline_stages = (s.block_n == 256) ? 3 : 4;
            s.swizzle_bits = 3;
            s.cluster_m = 2;
            s.cluster_n = 1;
            s.warp_specialized = true;
            s.use_tma = true;
            s.persistent_ctas = target.compute_units;
            break;
        }
        case backends::TargetArch::kNvidiaH200: {
            // Hopper H200: leverages 4.8 TB/s HBM3e with deeper TMA pipeline stages and wider N tile.
            s.block_m = 128;
            s.block_n = (spec.n >= 1024) ? 256 : 128;
            s.block_k = is_fp8 ? 128 : 64;
            s.warp_m = 64;
            s.warp_n = s.block_n;
            s.mma_m = 64;
            s.mma_n = (s.block_n >= 256) ? 256 : 128;
            s.mma_k = is_fp8 ? 32 : 16;
            s.num_warps = 12;
            s.threads_per_block = 384;
            s.pipeline_stages = (s.block_n == 256) ? 4 : 5;
            s.swizzle_bits = 3;
            s.cluster_m = 2;
            s.cluster_n = 1;
            s.warp_specialized = true;
            s.use_tma = true;
            s.persistent_ctas = target.compute_units;
            break;
        }
        case backends::TargetArch::kNvidiaB200: {
            // Blackwell B200: 2-CTA collaborative tcgen05 UMMA backed by 256 KB per-SM TMEM.
            s.block_m = 128;
            s.block_n = 256;
            s.block_k = is_fp8 ? 128 : 64;
            s.warp_m = 128;
            s.warp_n = 256;
            s.mma_m = 128;
            s.mma_n = 256;
            s.mma_k = is_fp8 ? 32 : 16;
            s.num_warps = 8;
            s.threads_per_block = 256;
            s.pipeline_stages = 4;
            s.swizzle_bits = 3;
            s.cluster_m = 2;
            s.cluster_n = 1;
            s.warp_specialized = true;
            s.use_tma = true;
            s.use_tcgen05 = true;
            s.use_tmem = true;
            s.persistent_ctas = target.compute_units;
            break;
        }
        case backends::TargetArch::kAmdCDNA1: {
            // CDNA1 MI100: VGPR-staged 64 KB LDS, split AGPR/VGPR, k=4 BF16 or 32x32x8 FP16 MFMA.
            s.block_m = 128;
            s.block_n = 128;
            s.block_k = is_bf16 ? 16 : 32;
            s.warp_m = 64;
            s.warp_n = 64;
            s.mma_m = is_bf16 ? 16 : 32;
            s.mma_n = is_bf16 ? 16 : 32;
            s.mma_k = is_bf16 ? 4 : 8;
            s.num_warps = 4;
            s.threads_per_block = 256;
            s.pipeline_stages = 2;
            s.swizzle_bits = 3;
            s.use_lds_direct_load = false;
            s.requires_agpr_read = true;
            s.xcd_swizzle = false;
            break;
        }
        case backends::TargetArch::kAmdCDNA2: {
            // CDNA2 MI250X: 4x 64-lane wavefronts, 64 KB double-buffered LDS, direct global-to-LDS, MFMA.
            s.block_m = 128;
            s.block_n = 128;
            s.block_k = 32;
            s.warp_m = 64;
            s.warp_n = 64;
            s.mma_m = is_bf16 ? 16 : 32;
            s.mma_n = is_bf16 ? 16 : 32;
            s.mma_k = 8;
            s.num_warps = 4;
            s.threads_per_block = 256;
            s.pipeline_stages = 2;
            s.swizzle_bits = 3;
            s.use_lds_direct_load = true;
            s.xcd_swizzle = false;
            break;
        }
        case backends::TargetArch::kAmdCDNA3: {
            // CDNA3 MI300X: 8-XCD swizzled tiles, native FP8 16x16x32 or FP16 16x16x16 MFMA, 64 KB LDS.
            s.block_m = (spec.m >= 2048 && !is_fp8) ? 256 : 128;
            s.block_n = 128;
            s.block_k = is_fp8 ? 64 : 32;
            s.warp_m = s.block_m / 2;
            s.warp_n = s.block_n / 2;
            s.mma_m = 16;
            s.mma_n = 16;
            s.mma_k = is_fp8 ? 32 : 16;
            s.num_warps = 4;
            s.threads_per_block = 256;
            s.pipeline_stages = 2;
            s.swizzle_bits = 3;
            s.use_lds_direct_load = true;
            s.xcd_swizzle = true;
            s.persistent_ctas = target.compute_units;
            break;
        }
    }

    auto sched_plan = plan_tile_scheduler(
        std::max<int64_t>(1, spec.m), std::max<int64_t>(1, spec.n), std::max<int64_t>(1, spec.k),
        s.block_m, s.block_n, s.block_k, s.split_k, 1u, target);
    s.scheduler_kind = sched_plan.kind;

    ScheduleTree tree(s);
    apply_split(tree, "m", s.block_m);
    apply_split(tree, "n", s.block_n);
    apply_split(tree, "k", s.block_k);
    apply_pipeline(tree, s.pipeline_stages);
    apply_swizzle(tree, s.swizzle_bits);
    if (s.use_tma) apply_cache_read(tree, "A_B", "tma");
    else if (s.use_cp_async) apply_cache_read(tree, "A_B", "cp_async");
    if (s.use_lds_direct_load) apply_cache_read(tree, "A_B", "lds_direct");
    if (s.use_tmem) apply_cache_write(tree, "Acc", "tmem");
    if (s.world_size > 1) apply_sharding(tree, s.sharding, s.world_size);
    return tree;
}

ScheduleTree generate_initial_schedule() {
    ir::tensor::GemmSpec default_spec;
    default_spec.m = 4096;
    default_spec.n = 4096;
    default_spec.k = 4096;
    return generate_initial_gemm_schedule(default_spec,
                                          backends::nvidia::get_sm_target_info(backends::nvidia::SMArch::kH100));
}

} // namespace atlas::compiler::scheduling
