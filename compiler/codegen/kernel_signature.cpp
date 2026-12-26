#include <algorithm>
#include <sstream>
#include "compiler/codegen/c_emitter.h"

namespace atlas::compiler::codegen {

// Formats a CUDA or HIP GEMM kernel declaration with launch bounds and TMA/raw pointer args.
KernelSignature build_gemm_kernel_signature(const std::string& kernel_name,
                                            const ir::tensor::GemmSpec& spec,
                                            const scheduling::GemmSchedule& sched,
                                            const backends::TargetInfo& target,
                                            size_t dynamic_shared_bytes) {
    KernelSignature sig;
    sig.kernel_name = kernel_name;
    sig.block_x = sched.threads_per_block;
    sig.cluster_x = std::max(1u, sched.cluster_m);
    sig.cluster_y = std::max(1u, sched.cluster_n);
    sig.dynamic_shared_bytes = dynamic_shared_bytes;
    sig.min_blocks_per_cu = (target.vendor == backends::Vendor::kAMD) ? 2u : 1u;

    int64_t eff_m = spec.m;
    int64_t eff_n = spec.n;
    if (sched.world_size > 1 &&
        (sched.sharding == ir::tensor::GemmShardingKind::kColumnParallel ||
         sched.sharding == ir::tensor::GemmShardingKind::kFusedAllGatherGemm)) {
        eff_n = (spec.n + sched.world_size - 1) / sched.world_size;
    } else if (sched.world_size > 1 && sched.sharding == ir::tensor::GemmShardingKind::kSumma2D) {
        uint32_t side = 1;
        while ((side + 1) * (side + 1) <= sched.world_size) ++side;
        eff_m = (spec.m + side - 1) / side;
        eff_n = (spec.n + side - 1) / side;
    }

    uint32_t tiles_m = static_cast<uint32_t>((eff_m + sched.block_m - 1) / std::max(1u, sched.block_m));
    uint32_t tiles_n = static_cast<uint32_t>((eff_n + sched.block_n - 1) / std::max(1u, sched.block_n));
    // Round grid dimensions to cluster multiples on Hopper/Blackwell.
    if (sig.cluster_x > 1) tiles_m = ((tiles_m + sig.cluster_x - 1) / sig.cluster_x) * sig.cluster_x;
    if (sig.cluster_y > 1) tiles_n = ((tiles_n + sig.cluster_y - 1) / sig.cluster_y) * sig.cluster_y;

    sig.grid_x = std::max(1u, tiles_n);
    sig.grid_y = std::max(1u, tiles_m);
    sig.grid_z = std::max(1u, sched.split_k);

    std::ostringstream oss;
    const bool is_nvidia = (target.vendor == backends::Vendor::kNVIDIA);
    const char* in_ty = is_nvidia ? ir::Type::to_cuda_type(spec.input_dtype)
                                  : ir::Type::to_hip_type(spec.input_dtype);
    const char* out_ty = is_nvidia ? ir::Type::to_cuda_type(spec.output_dtype)
                                   : ir::Type::to_hip_type(spec.output_dtype);

    if (is_nvidia && target.supports_cluster && (sig.cluster_x > 1 || sig.cluster_y > 1)) {
        oss << "__global__ __cluster_dims__(" << sig.cluster_x << ", " << sig.cluster_y << ", 1) ";
    } else {
        oss << "__global__ ";
    }
    oss << "__launch_bounds__(" << sig.block_x << ", " << sig.min_blocks_per_cu << ")\n";
    oss << "void " << kernel_name << "(\n";
    if (is_nvidia && sched.use_tma) {
        oss << "    const __grid_constant__ CUtensorMap tma_a,\n";
        oss << "    const __grid_constant__ CUtensorMap tma_b,\n";
    } else {
        oss << "    const " << in_ty << "* __restrict__ A,\n";
        oss << "    const " << in_ty << "* __restrict__ B,\n";
    }
    oss << "    const " << out_ty << "* __restrict__ C,\n";
    oss << "    " << out_ty << "* __restrict__ D,\n";
    if (spec.epilogue == ir::tensor::EpilogueKind::kBias ||
        spec.epilogue == ir::tensor::EpilogueKind::kBiasReLU ||
        spec.epilogue == ir::tensor::EpilogueKind::kBiasGELU) {
        oss << "    const " << out_ty << "* __restrict__ bias,\n";
    }
    oss << "    int M, int N, int K, float alpha, float beta)";
    sig.declaration = oss.str();
    return sig;
}

} // namespace atlas::compiler::codegen
