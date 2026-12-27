// Auto-generated ATLAS GEMM shard for H200 (sm_90a) bf16 tn stream_k.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_none_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_none_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 98560, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s4_c2_stream_k_residual_add_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_none_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_none_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 64x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 64, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 123200, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_64x128x64_s5_c2_stream_k_residual_add_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_none_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_none_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 131328, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s4_c2_stream_k_residual_add_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_none_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_none_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k replicated.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x128x64 s=5 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 5, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 164160, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[64] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x128x64_s5_c2_stream_k_residual_add_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_none_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_none_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k replicated.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_replicated_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_replicated(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_replicated_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k row_parallel.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_row_parallel_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_row_parallel(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_row_parallel_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_ag_gemm.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_fused_ag_gemm_ns

// Specialized H200 (sm_90a) GEMM kernel: bf16 tn 128x256x64 s=4 stream_k fused_gemm_rs.
namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_bfloat16;
using StageT = __nv_bfloat16;
using OutT = __nv_bfloat16;
static constexpr int kBM = 128, kBN = 256, kBK = 64, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 2, kSmemBytes = 196864, kThreads = 384;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
void atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_m = (M + kBM - 1) / kBM;
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);
    const int tile_m = (linear_tile / total_tiles_n) * kBM;
    const int tile_n = (linear_tile % total_tiles_n) * kBN;
    float acc[128] = {0.0f};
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
            asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, 1, 1, 1, 0, 0;\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63]), "+f"(acc[64]), "+f"(acc[65]), "+f"(acc[66]), "+f"(acc[67]), "+f"(acc[68]), "+f"(acc[69]), "+f"(acc[70]), "+f"(acc[71]), "+f"(acc[72]), "+f"(acc[73]), "+f"(acc[74]), "+f"(acc[75]), "+f"(acc[76]), "+f"(acc[77]), "+f"(acc[78]), "+f"(acc[79]), "+f"(acc[80]), "+f"(acc[81]), "+f"(acc[82]), "+f"(acc[83]), "+f"(acc[84]), "+f"(acc[85]), "+f"(acc[86]), "+f"(acc[87]), "+f"(acc[88]), "+f"(acc[89]), "+f"(acc[90]), "+f"(acc[91]), "+f"(acc[92]), "+f"(acc[93]), "+f"(acc[94]), "+f"(acc[95]), "+f"(acc[96]), "+f"(acc[97]), "+f"(acc[98]), "+f"(acc[99]), "+f"(acc[100]), "+f"(acc[101]), "+f"(acc[102]), "+f"(acc[103]), "+f"(acc[104]), "+f"(acc[105]), "+f"(acc[106]), "+f"(acc[107]), "+f"(acc[108]), "+f"(acc[109]), "+f"(acc[110]), "+f"(acc[111]), "+f"(acc[112]), "+f"(acc[113]), "+f"(acc[114]), "+f"(acc[115]), "+f"(acc[116]), "+f"(acc[117]), "+f"(acc[118]), "+f"(acc[119]), "+f"(acc[120]), "+f"(acc[121]), "+f"(acc[122]), "+f"(acc[123]), "+f"(acc[124]), "+f"(acc[125]), "+f"(acc[126]), "+f"(acc[127]) : "l"(desc_a), "l"(desc_b));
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
} // namespace atlas_h200_bf16_tn_128x256x64_s4_c2_stream_k_residual_add_fused_gemm_rs_ns

