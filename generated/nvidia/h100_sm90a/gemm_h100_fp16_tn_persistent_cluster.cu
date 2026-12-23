// Auto-generated ATLAS GEMM shard for H100 (sm_90a) fp16 tn persistent_cluster.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c1_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 73920, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s3_c2_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c1_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 64x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_64x128x64_s4_c2_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c1_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98496, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s3_c2_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c1_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x64_s4_c2_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c1_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 147648, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s3_c2_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c1_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x256x64 s=4 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x256x64_s4_c2_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c1_persistent_cluster_residual_add_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_none_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_relu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_bias_gelu_fused_gemm_rs_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster replicated.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_replicated_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_replicated(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_replicated_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster row_parallel.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_row_parallel_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_row_parallel(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_row_parallel_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_ag_gemm.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_fused_ag_gemm_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_fused_ag_gemm(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_fused_ag_gemm_ns

// Specialized H100 (sm_90a) GEMM kernel: fp16 tn 128x128x128 s=3 persistent_cluster fused_gemm_rs.
namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_fused_gemm_rs_ns {
using InT = __half;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 128, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196800, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_fused_gemm_rs(
    const __grid_constant__ CUtensorMap tma_a,
    const __grid_constant__ CUtensorMap tma_b,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));
    const int tile_m = static_cast<int>(blockIdx.y) * kBM;
    const int tile_n = static_cast<int>(blockIdx.x) * kBN;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int wg_id = tid >> 7;
    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mb));
        }
    }
    __syncthreads();
    if (wg_id == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        int stage = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            if (tid == 0) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mb), "r"(kStageBytes));
                uint16_t mask = 0x3;
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_a), "l"(&tma_a), "r"(k), "r"(tile_m), "r"(mb), "h"(mask));
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n" :: "r"(smem_b), "l"(&tma_b), "r"(k), "r"(tile_n), "r"(mb), "h"(mask));
            }
            stage = (stage + 1) % kStages;
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        int stage = 0, phase = 0;
        for (int k = 0; k < K; k += kBK) {
            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));
            uint32_t ready = 0;
            while (!ready) { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n" : "=r"(ready) : "r"(mb), "r"(phase)); }
            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;
            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "l"(desc_a), "l"(desc_b));
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
            stage = (stage + 1) % kStages;
            if (stage == 0) phase ^= 1;
        }
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_h100_fp16_tn_128x128x128_s3_c2_persistent_cluster_residual_add_fused_gemm_rs_ns

