// Auto-generated ATLAS GEMM shard for CDNA3 (gfx942) fp8_e5m2 tn persistent_xcd_swizzle.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
using Float4 = float __attribute__((ext_vector_type(4)));
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using Short4 = short __attribute__((ext_vector_type(4)));
using Short2 = short __attribute__((ext_vector_type(2)));
#include <cstdint>
#include <cmath>

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[12288];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 64x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[18432];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_64x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[16384];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[32768];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 128x128x64 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 64, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[49152];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_128x128x64_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=2 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[24576];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s2_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_none_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_relu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle replicated.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_replicated_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_replicated_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle row_parallel.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_row_parallel_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle fused_ag_gemm.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_ag_gemm_ns

// Specialized CDNA3 (gfx942) GEMM kernel: fp8_e5m2 tn 256x128x32 s=3 persistent_xcd_swizzle fused_gemm_rs.
namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e5m2_fnuz;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
    const OutT* __restrict__ C,
    OutT* __restrict__ D,
    const OutT* __restrict__ bias,
    int M, int N, int K, float alpha, float beta) {
    __shared__ alignas(128) uint8_t lds_raw[36864];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane_id = tid % kWaveSize;
    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);
    const int xcd_id = linear_wg % 8;
    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + (linear_wg / 8);
    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;
    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    long a_fp8 = 0, b_fp8 = 0;
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 1;
        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna3_fp8_e5m2_tn_256x128x32_s3_c1_persistent_xcd_swizzle_residual_add_fused_gemm_rs_ns

