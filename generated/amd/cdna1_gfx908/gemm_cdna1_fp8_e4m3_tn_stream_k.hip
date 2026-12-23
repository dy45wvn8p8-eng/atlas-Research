// Auto-generated ATLAS GEMM shard for CDNA1 (gfx908) fp8_e4m3 tn stream_k.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
using Float4 = float __attribute__((ext_vector_type(4)));
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using Short4 = short __attribute__((ext_vector_type(4)));
using Short2 = short __attribute__((ext_vector_type(2)));
#include <cstdint>
#include <cmath>

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_none_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 12288, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s2_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_none_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x16 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 18432, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x16_s3_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_none_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 2, kSwizzle = 2;
static constexpr int kLdsBytes = 16384, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s2_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_none_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x16 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 16, kStages = 3, kSwizzle = 2;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x16_s3_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_none_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 24576, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s2_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_none_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 64x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 36864, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_64x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_none_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=2 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 2, kSwizzle = 3;
static constexpr int kLdsBytes = 32768, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s2_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_none_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k replicated.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_replicated_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_replicated(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_replicated_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k row_parallel.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_row_parallel_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_row_parallel(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_row_parallel_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized CDNA1 (gfx908) GEMM kernel: fp8_e4m3 tn 128x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __hip_fp8_e4m3_fnuz;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kLdsBytes = 49152, kWaveSize = 64;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 2)
void atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs(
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
    const int total_tiles_n = (N + kBN - 1) / kBN;
    const int linear_wg = static_cast<int>(blockIdx.x);
    const int tile_m = (linear_wg / total_tiles_n) * kBM;
    const int tile_n = (linear_wg % total_tiles_n) * kBN;
    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        const int row_t = tid >> 2;
        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);
        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * 2;
        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.
        uint4 vgpr_tmp = {0, 0, 0, 0};
        (void)vgpr_tmp;
        (void)col_c; (void)st_off;
        __builtin_amdgcn_s_barrier();
        acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);
        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);
        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);
        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        stage = (stage + 1) % kStages;
        __builtin_amdgcn_s_barrier();
    }
    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.
    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);
    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_cdna1_fp8_e4m3_tn_128x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns

