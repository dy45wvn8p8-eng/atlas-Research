// Auto-generated ATLAS GEMM shard for A100 (sm_80) fp8_e4m3 nn stream_k.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_none_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 36864, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_none_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 64x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 64, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_64x128x32_s4_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_none_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 49152, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_none_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 65536, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x128x32_s4_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_none_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_none_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 128x256x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 128, kBN = 256, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_128x256x32_s4_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_none_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=3 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 3, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 73728, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s3_c1_stream_k_residual_add_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_none_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_relu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    float x = val + static_cast<float>(bias[col]);
    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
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
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_bias_gelu_fused_gemm_rs_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k replicated.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_replicated_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_replicated(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_replicated_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k row_parallel.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_row_parallel_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_row_parallel(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_row_parallel_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k fused_ag_gemm.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_fused_ag_gemm_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_fused_ag_gemm(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_fused_ag_gemm_ns

// Specialized A100 (sm_80) GEMM kernel: fp8_e4m3 nn 256x128x32 s=4 stream_k fused_gemm_rs.
namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_fused_gemm_rs_ns {
using InT = __nv_fp8_e4m3;
using StageT = __half;
using OutT = __half;
static constexpr int kBM = 256, kBN = 128, kBK = 32, kStages = 4, kSwizzle = 3;
static constexpr int kClusterM = 1, kSmemBytes = 98304, kThreads = 256;
static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;

__global__ __launch_bounds__(256, 1)
void atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_fused_gemm_rs(
    const InT* __restrict__ A,
    const InT* __restrict__ B,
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
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;
    const int swz_row = tid >> 2;
    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);
    for (int s = 0; s < kStages - 1; ++s) {
        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));
        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(smem_a), "l"(gmem_a));
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    int stage = 0;
    for (int k = 0; k < K; k += kBK) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
        __syncthreads();
        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));
        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_ptr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(smem_ptr_b));
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        stage = (stage + 1) % kStages;
        __syncthreads();
    }
    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);
    const int col = tile_n + (lane_id & 3) * 4;
    const int out_idx = row * N + col;
    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);
    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);
    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);
    if (tid == 0) { __threadfence_system(); }
}
} // namespace atlas_a100_fp8_e4m3_nn_256x128x32_s4_c1_stream_k_residual_add_fused_gemm_rs_ns

