#include <algorithm>
#include "compiler/scheduling/schedule_tree.h"
#include "ir/affine/affine_ops.h"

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
        case backends::TargetArch::kNvidiaRTX5070Ti: {
            // GeForce Blackwell RTX 5070 Ti (sm_120): 1-CTA TMA (SWIZZLE_64B) + ldmatrix +
            // warp-level mma.sync (m16n8k16 FP16/BF16, native m16n8k32 FP8) inside 99 KB opt-in SMEM.
            s.block_m = 128;
            s.block_n = 128;
            s.block_k = is_fp8 ? 64 : 32;
            s.warp_m = 32;
            s.warp_n = 64;
            s.mma_m = 16;
            s.mma_n = 8;
            s.mma_k = is_fp8 ? 32 : 16;
            s.num_warps = 8;
            s.threads_per_block = 256;
            s.pipeline_stages = 3;
            s.swizzle_bits = 3;
            s.cluster_m = 1;
            s.cluster_n = 1;
            s.use_tma = true;
            s.use_ldmatrix = true;
            s.use_cp_async = false;
            s.warp_specialized = false;
            s.use_tcgen05 = false;
            s.use_tmem = false;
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

namespace {

void scan_loop_schedule_hints(const ir::Region& region, GemmSchedule& s) {
    for (const auto& op : region.ops()) {
        if (auto* loop = dynamic_cast<const ir::affine::AffineForOp*>(op.get())) {
            if (loop->step() > 0) {
                if (loop->axis_name() == "bm") s.block_m = static_cast<uint32_t>(loop->step());
                else if (loop->axis_name() == "bn") s.block_n = static_cast<uint32_t>(loop->step());
                else if (loop->axis_name() == "bk") {
                    s.block_k = static_cast<uint32_t>(loop->step());
                    int64_t ps = loop->get_attr_or<int64_t>("pipeline_stages", 0);
                    if (ps > 0) s.pipeline_stages = static_cast<uint32_t>(ps);
                }
            }
        }
        for (const ir::Region* child : op->nested_regions()) {
            if (child) scan_loop_schedule_hints(*child, s);
        }
    }
}

ir::tensor::GemmShardingKind parse_sharding_attr(const std::string& name) {
    if (name == "row_parallel") return ir::tensor::GemmShardingKind::kRowParallel;
    if (name == "column_parallel") return ir::tensor::GemmShardingKind::kColumnParallel;
    if (name == "split_k") return ir::tensor::GemmShardingKind::kSplitK;
    if (name == "summa_2d") return ir::tensor::GemmShardingKind::kSumma2D;
    if (name == "fused_ag_gemm") return ir::tensor::GemmShardingKind::kFusedAllGatherGemm;
    if (name == "fused_gemm_rs") return ir::tensor::GemmShardingKind::kFusedGemmReduceScatter;
    return ir::tensor::GemmShardingKind::kReplicated;
}

} // namespace

GemmSchedule recover_schedule_from_region(const ir::Region& region,
                                          const ir::tensor::GemmSpec& spec,
                                          const backends::TargetInfo& target) {
    GemmSchedule s = generate_initial_gemm_schedule(spec, target).schedule();

    // First recover loop-carried tile/pipeline hints directly from lowered AffineForOps.
    scan_loop_schedule_hints(region, s);

    // Override with authoritative schedule attributes persisted by middle-end passes.
    if (int64_t v = region.get_attr_or<int64_t>("sched_block_m", 0); v > 0) s.block_m = static_cast<uint32_t>(v);
    if (int64_t v = region.get_attr_or<int64_t>("sched_block_n", 0); v > 0) s.block_n = static_cast<uint32_t>(v);
    if (int64_t v = region.get_attr_or<int64_t>("sched_block_k", 0); v > 0) s.block_k = static_cast<uint32_t>(v);
    if (int64_t v = region.get_attr_or<int64_t>("sched_pipeline_stages", 0); v > 0) {
        s.pipeline_stages = static_cast<uint32_t>(v);
    }
    if (region.has_attr("sched_swizzle_bits")) {
        s.swizzle_bits = static_cast<uint32_t>(std::max<int64_t>(0, region.get_attr_or<int64_t>("sched_swizzle_bits", s.swizzle_bits)));
    }
    if (int64_t v = region.get_attr_or<int64_t>("sched_num_warps", 0); v > 0) {
        s.num_warps = static_cast<uint32_t>(v);
    }
    if (int64_t v = region.get_attr_or<int64_t>("sched_threads_per_block", 0); v > 0) {
        s.threads_per_block = static_cast<uint32_t>(v);
    } else if (s.num_warps > 0) {
        s.threads_per_block = s.num_warps * std::max(1u, target.warp_size);
    }
    if (int64_t v = region.get_attr_or<int64_t>("sched_cluster_m", 0); v > 0) s.cluster_m = static_cast<uint32_t>(v);
    if (int64_t v = region.get_attr_or<int64_t>("sched_cluster_n", 0); v > 0) s.cluster_n = static_cast<uint32_t>(v);
    if (int64_t v = region.get_attr_or<int64_t>("sched_split_k", 0); v > 0) s.split_k = static_cast<uint32_t>(v);
    if (region.has_attr("sched_warp_specialized")) {
        s.warp_specialized = region.get_attr_or<bool>("sched_warp_specialized", s.warp_specialized);
    }
    if (region.has_attr("sched_use_tma")) s.use_tma = region.get_attr_or<bool>("sched_use_tma", s.use_tma);
    if (region.has_attr("sched_use_tmem")) s.use_tmem = region.get_attr_or<bool>("sched_use_tmem", s.use_tmem);
    if (region.has_attr("sched_use_lds_direct_load")) {
        s.use_lds_direct_load = region.get_attr_or<bool>("sched_use_lds_direct_load", s.use_lds_direct_load);
    }
    if (region.has_attr("sched_xcd_swizzle")) {
        s.xcd_swizzle = region.get_attr_or<bool>("sched_xcd_swizzle", s.xcd_swizzle);
    }
    if (region.has_attr("gemm_sharding")) {
        s.sharding = parse_sharding_attr(region.get_attr_or<std::string>("gemm_sharding", "replicated"));
    }
    if (int64_t w = region.get_attr_or<int64_t>("world_size", 0); w > 0) {
        s.world_size = static_cast<uint32_t>(w);
    }

    // Recompute tile scheduler plan for the recovered tile/split_k configuration.
    auto sched_plan = plan_tile_scheduler(
        std::max<int64_t>(1, spec.m), std::max<int64_t>(1, spec.n), std::max<int64_t>(1, spec.k),
        s.block_m, s.block_n, s.block_k, s.split_k, 1u, target);
    s.scheduler_kind = sched_plan.kind;
    return s;
}

ScheduleTree generate_initial_schedule() {
    ir::tensor::GemmSpec default_spec;
    default_spec.m = 4096;
    default_spec.n = 4096;
    default_spec.k = 4096;
    // Construct minimal H100 TargetInfo inline to keep atlas_compiler strictly independent of atlas_backends.
    backends::TargetInfo h100_default;
    h100_default.vendor = backends::Vendor::kNVIDIA;
    h100_default.arch = backends::TargetArch::kNvidiaH100;
    h100_default.device_name = "NVIDIA_H100_SXM5";
    h100_default.arch_name = "sm_90a";
    h100_default.warp_size = 32;
    h100_default.compute_units = 132;
    h100_default.max_shared_mem_per_block = 232448;
    h100_default.supports_tma = true;
    h100_default.supports_wgmma = true;
    h100_default.supports_cluster = true;
    h100_default.supports_warp_specialization = true;
    h100_default.supports_native_fp8 = true;
    h100_default.default_cluster_m = 2;
    return generate_initial_gemm_schedule(default_spec, h100_default);
}

} // namespace atlas::compiler::scheduling
