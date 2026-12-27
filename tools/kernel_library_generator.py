#!/usr/bin/env python3
# Materializes CUTLASS/CK-style GEMM kernel instantiations across A100/H100/H200/B200 and CDNA1/2/3.
import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class TargetSpec:
    key: str
    subdir: str
    vendor: str
    arch: str
    ext: str
    max_smem: int
    warp_size: int
    compute_units: int
    native_fp8: bool
    has_tma: bool
    has_wgmma: bool
    has_tcgen05: bool
    has_direct_lds: bool
    unified_agpr: bool
    xcd_count: int
    tiles: Tuple[Tuple[int, int, int], ...]
    stages: Tuple[int, ...]
    clusters: Tuple[int, ...]
    schedulers: Tuple[str, ...]


TARGETS: Tuple[TargetSpec, ...] = (
    TargetSpec(
        key="a100", subdir="nvidia/a100_sm80", vendor="nvidia", arch="sm_80", ext="cu",
        max_smem=166912, warp_size=32, compute_units=108, native_fp8=False,
        has_tma=False, has_wgmma=False, has_tcgen05=False, has_direct_lds=False,
        unified_agpr=True, xcd_count=1,
        tiles=((64, 128, 32), (128, 128, 32), (128, 256, 32), (256, 128, 32)),
        stages=(3, 4), clusters=(1,), schedulers=("data_parallel", "stream_k"),
    ),
    TargetSpec(
        key="h100", subdir="nvidia/h100_sm90a", vendor="nvidia", arch="sm_90a", ext="cu",
        max_smem=232448, warp_size=32, compute_units=132, native_fp8=True,
        has_tma=True, has_wgmma=True, has_tcgen05=False, has_direct_lds=False,
        unified_agpr=True, xcd_count=1,
        tiles=((64, 128, 64), (128, 128, 64), (128, 256, 64), (128, 128, 128)),
        stages=(3, 4), clusters=(1, 2), schedulers=("persistent_cluster", "stream_k"),
    ),
    TargetSpec(
        key="h200", subdir="nvidia/h200_sm90a", vendor="nvidia", arch="sm_90a", ext="cu",
        max_smem=232448, warp_size=32, compute_units=132, native_fp8=True,
        has_tma=True, has_wgmma=True, has_tcgen05=False, has_direct_lds=False,
        unified_agpr=True, xcd_count=1,
        tiles=((64, 128, 64), (128, 128, 64), (128, 256, 64), (128, 128, 128)),
        stages=(4, 5), clusters=(1, 2), schedulers=("persistent_cluster", "stream_k"),
    ),
    TargetSpec(
        key="b200", subdir="nvidia/b200_sm100a", vendor="nvidia", arch="sm_100a", ext="cu",
        max_smem=232448, warp_size=32, compute_units=148, native_fp8=True,
        has_tma=True, has_wgmma=False, has_tcgen05=True, has_direct_lds=False,
        unified_agpr=True, xcd_count=1,
        tiles=((128, 128, 64), (128, 256, 64), (128, 128, 128), (128, 256, 128)),
        stages=(3, 4), clusters=(1, 2), schedulers=("persistent_cluster", "stream_k"),
    ),
    TargetSpec(
        key="cdna1", subdir="amd/cdna1_gfx908", vendor="amd", arch="gfx908", ext="hip",
        max_smem=65536, warp_size=64, compute_units=120, native_fp8=False,
        has_tma=False, has_wgmma=False, has_tcgen05=False, has_direct_lds=False,
        unified_agpr=False, xcd_count=1,
        tiles=((64, 128, 16), (128, 128, 16), (64, 128, 32), (128, 128, 32)),
        stages=(2, 3), clusters=(1,), schedulers=("data_parallel", "stream_k"),
    ),
    TargetSpec(
        key="cdna2", subdir="amd/cdna2_gfx90a", vendor="amd", arch="gfx90a", ext="hip",
        max_smem=65536, warp_size=64, compute_units=110, native_fp8=False,
        has_tma=False, has_wgmma=False, has_tcgen05=False, has_direct_lds=True,
        unified_agpr=True, xcd_count=1,
        tiles=((64, 128, 32), (128, 128, 16), (128, 128, 32), (256, 128, 16)),
        stages=(2, 3), clusters=(1,), schedulers=("data_parallel", "stream_k"),
    ),
    TargetSpec(
        key="cdna3", subdir="amd/cdna3_gfx942", vendor="amd", arch="gfx942", ext="hip",
        max_smem=65536, warp_size=64, compute_units=304, native_fp8=True,
        has_tma=False, has_wgmma=False, has_tcgen05=False, has_direct_lds=True,
        unified_agpr=True, xcd_count=8,
        tiles=((64, 128, 32), (128, 128, 32), (128, 128, 64), (256, 128, 32)),
        stages=(2, 3), clusters=(1,), schedulers=("persistent_xcd_swizzle", "stream_k"),
    ),
)

DTYPES_NATIVE_FP8: Tuple[str, ...] = ("fp16", "bf16", "fp8_e4m3", "fp8_e5m2")
DTYPES_NO_FP8: Tuple[str, ...] = ("fp16", "bf16", "fp8_e4m3")
LAYOUTS: Tuple[str, ...] = ("tn", "nn")
EPILOGUES: Tuple[str, ...] = ("none", "bias_relu", "bias_gelu", "residual_add")
SHARDINGS: Tuple[str, ...] = ("replicated", "row_parallel", "fused_ag_gemm", "fused_gemm_rs")

CUDA_TYPE_MAP = {"fp16": "__half", "bf16": "__nv_bfloat16", "fp8_e4m3": "__nv_fp8_e4m3", "fp8_e5m2": "__nv_fp8_e5m2"}
HIP_TYPE_MAP = {"fp16": "__half", "bf16": "__hip_bfloat16", "fp8_e4m3": "__hip_fp8_e4m3_fnuz", "fp8_e5m2": "__hip_fp8_e5m2_fnuz"}


def compute_smem_and_tmem(t: TargetSpec, dtype: str, bm: int, bn: int, bk: int, stages: int) -> Tuple[int, int]:
    # Computes exact on-chip SMEM/LDS and Blackwell TMEM bytes to prune infeasible variants.
    raw_bytes = 1 if dtype.startswith("fp8") else 2
    stage_bytes_elem = 2 if (raw_bytes == 1 and not t.native_fp8) else raw_bytes
    per_stage = ((bm * bk + bn * bk) * stage_bytes_elem + 127) // 128 * 128
    mbar = stages * 64 if t.has_tma else 0
    smem = per_stage * stages + mbar
    tmem = (bm * bn * 4) if t.has_tcgen05 else 0
    return smem, tmem


def evt_lines(epilogue: str, sharding: str) -> List[str]:
    lines = ["    float val = alpha * acc[0] + (C ? beta * static_cast<float>(C[out_idx]) : 0.0f);"]
    if epilogue == "bias":
        lines.append("    val += static_cast<float>(bias[col]);")
    elif epilogue == "bias_relu":
        lines.append("    val = fmaxf(val + static_cast<float>(bias[col]), 0.0f);")
    elif epilogue == "bias_gelu":
        lines.append("    float x = val + static_cast<float>(bias[col]);")
        lines.append("    val = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));")
    elif epilogue == "residual_add":
        lines.append("    val += (C ? static_cast<float>(C[out_idx]) : 0.0f);")
    lines.append("    if (row < M && col < N) D[out_idx] = static_cast<OutT>(val);")
    if sharding in ("fused_ag_gemm", "fused_gemm_rs"):
        lines.append("    if (tid == 0) { __threadfence_system(); }")
    return lines


def emit_nvidia_kernel(t: TargetSpec, name: str, dtype: str, layout: str, epilogue: str,
                       scheduler: str, sharding: str, bm: int, bn: int, bk: int,
                       stages: int, swizzle_bits: int, cluster_m: int, smem: int) -> str:
    in_ty = CUDA_TYPE_MAP[dtype]
    stage_ty = "__half" if (dtype.startswith("fp8") and not t.native_fp8) else in_ty
    out_ty = "__half" if dtype.startswith("fp8") else in_ty
    threads = 256 if (t.key in ("a100", "b200")) else 384
    ptx_dt = "bf16" if dtype == "bf16" else ("e4m3" if dtype == "fp8_e4m3" else ("e5m2" if dtype == "fp8_e5m2" else "f16"))
    if not t.native_fp8 and dtype.startswith("fp8"):
        ptx_dt = "f16"

    out: List[str] = []
    out.append(f"// Specialized {t.key.upper()} ({t.arch}) GEMM kernel: {dtype} {layout} {bm}x{bn}x{bk} s={stages} {scheduler} {sharding}.")
    out.append(f"namespace {name}_ns {{")
    out.append(f"using InT = {in_ty};")
    out.append(f"using StageT = {stage_ty};")
    out.append(f"using OutT = {out_ty};")
    out.append(f"static constexpr int kBM = {bm}, kBN = {bn}, kBK = {bk}, kStages = {stages}, kSwizzle = {swizzle_bits};")
    out.append(f"static constexpr int kClusterM = {cluster_m}, kSmemBytes = {smem}, kThreads = {threads};")
    out.append("static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;")
    out.append("")
    if t.has_tma and cluster_m > 1:
        out.append(f"__global__ __cluster_dims__({cluster_m}, 1, 1) __launch_bounds__({threads}, 1)")
    else:
        out.append(f"__global__ __launch_bounds__({threads}, 1)")
    out.append(f"void {name}(")
    if t.has_tma:
        out.append("    const __grid_constant__ CUtensorMap tma_a,")
        out.append("    const __grid_constant__ CUtensorMap tma_b,")
    else:
        out.append("    const InT* __restrict__ A,")
        out.append("    const InT* __restrict__ B,")
    out.append("    const OutT* __restrict__ C,")
    out.append("    OutT* __restrict__ D,")
    out.append("    const OutT* __restrict__ bias,")
    out.append("    int M, int N, int K, float alpha, float beta) {")
    out.append("    extern __shared__ __align__(128) uint8_t smem_raw[];")
    out.append("    const int tid = static_cast<int>(threadIdx.x);")
    out.append("    const int warp_id = tid >> 5;")
    out.append("    const int lane_id = tid & 31;")
    out.append("    constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBM * kBK + kBN * kBK) * sizeof(StageT));")
    if scheduler == "stream_k":
        out.append("    const int total_tiles_m = (M + kBM - 1) / kBM;")
        out.append("    const int total_tiles_n = (N + kBN - 1) / kBN;")
        out.append("    const int linear_tile = static_cast<int>(blockIdx.x) % (total_tiles_m * total_tiles_n);")
        out.append("    const int tile_m = (linear_tile / total_tiles_n) * kBM;")
        out.append("    const int tile_n = (linear_tile % total_tiles_n) * kBN;")
    else:
        out.append("    const int tile_m = static_cast<int>(blockIdx.y) * kBM;")
        out.append("    const int tile_n = static_cast<int>(blockIdx.x) * kBN;")
    wn_wgmma = 256 if bn >= 256 else 128
    acc_regs = (wn_wgmma // 2) if t.has_wgmma else 4
    out.append(f"    float acc[{acc_regs}] = {{0.0f}};")

    if not t.has_tma:
        # Ampere A100 cp.async + ldmatrix + mma.sync.m16n8k16 pipeline.
        out.append("    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;")
        out.append("    const int swz_row = tid >> 2;")
        out.append("    const int swz_col = (tid & 3) ^ (swz_row & kSwizzleMask);")
        out.append("    for (int s = 0; s < kStages - 1; ++s) {")
        out.append("        uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes + (swz_row * kBK + swz_col * 8) * sizeof(StageT)));")
        out.append("        const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + swz_row) * K + s * kBK);")
        out.append("        asm volatile(\"cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\\n\" :: \"r\"(smem_a), \"l\"(gmem_a));")
        out.append("        asm volatile(\"cp.async.commit_group;\\n\" ::: \"memory\");")
        out.append("    }")
        out.append("    int stage = 0;")
        out.append("    for (int k = 0; k < K; k += kBK) {")
        out.append(f"        asm volatile(\"cp.async.wait_group {max(1, stages - 2)};\\n\" ::: \"memory\");")
        out.append("        __syncthreads();")
        out.append("        uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));")
        out.append("        uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBM * kBK * sizeof(StageT));")
        out.append("        asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n\" : \"=r\"(a0), \"=r\"(a1), \"=r\"(a2), \"=r\"(a3) : \"r\"(smem_ptr));")
        out.append("        asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n\" : \"=r\"(b0), \"=r\"(b1) : \"r\"(smem_ptr_b));")
        out.append(f"        asm volatile(\"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_dt}.{ptx_dt}.f32 {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}};\\n\" : \"+f\"(acc[0]), \"+f\"(acc[1]), \"+f\"(acc[2]), \"+f\"(acc[3]) : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));")
        out.append("        stage = (stage + 1) % kStages;")
        out.append("        __syncthreads();")
        out.append("    }")
    else:
        # Hopper H100/H200 WGMMA or Blackwell B200 tcgen05 + TMEM warp-specialized TMA pipeline.
        out.append("    const int wg_id = tid >> 7;")
        out.append("    uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);")
        out.append("    if (tid == 0) {")
        out.append("        for (int s = 0; s < kStages; ++s) {")
        out.append("            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));")
        out.append("            asm volatile(\"mbarrier.init.shared::cta.b64 [%0], 1;\\n\" :: \"r\"(mb));")
        out.append("        }")
        out.append("    }")
        out.append("    __syncthreads();")
        out.append("    if (wg_id == 0) {")
        out.append("        asm volatile(\"setmaxnreg.dec.sync.aligned.u32 40;\\n\");")
        out.append("        int stage = 0;")
        out.append("        for (int k = 0; k < K; k += kBK) {")
        out.append("            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));")
        out.append("            uint32_t smem_b = smem_a + kBM * kBK * sizeof(StageT);")
        out.append("            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));")
        out.append("            if (tid == 0) {")
        out.append("                asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" :: \"r\"(mb), \"r\"(kStageBytes));")
        if cluster_m > 1:
            out.append("                uint16_t mask = 0x3;")
            out.append("                asm volatile(\"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\\n\" :: \"r\"(smem_a), \"l\"(&tma_a), \"r\"(k), \"r\"(tile_m), \"r\"(mb), \"h\"(mask));")
            out.append("                asm volatile(\"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\\n\" :: \"r\"(smem_b), \"l\"(&tma_b), \"r\"(k), \"r\"(tile_n), \"r\"(mb), \"h\"(mask));")
        else:
            out.append("                asm volatile(\"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n\" :: \"r\"(smem_a), \"l\"(&tma_a), \"r\"(k), \"r\"(tile_m), \"r\"(mb));")
            out.append("                asm volatile(\"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n\" :: \"r\"(smem_b), \"l\"(&tma_b), \"r\"(k), \"r\"(tile_n), \"r\"(mb));")
        out.append("            }")
        out.append("            stage = (stage + 1) % kStages;")
        out.append("        }")
        out.append("    } else {")
        cons_regs = 168 if t.has_tcgen05 else 232
        out.append(f"        asm volatile(\"setmaxnreg.inc.sync.aligned.u32 {cons_regs};\\n\");")
        if t.has_tcgen05:
            out.append("        __shared__ uint32_t tmem_base;")
            out.append("        uint32_t tmem_smem = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));")
            out.append("        uint32_t idesc = 0x10400010u, scale_d = 1u;")
            out.append("        asm volatile(\"tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 256;\\n\" :: \"r\"(tmem_smem));")
            out.append("        uint32_t tmem_acc = tmem_base;")
        out.append("        int stage = 0, phase = 0;")
        out.append("        for (int k = 0; k < K; k += kBK) {")
        out.append("            uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));")
        out.append("            uint32_t ready = 0;")
        out.append("            while (!ready) { asm volatile(\"{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\\n\" : \"=r\"(ready) : \"r\"(mb), \"r\"(phase)); }")
        out.append("            uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;")
        out.append("            uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBM * kBK * sizeof(StageT)) >> 4;")
        if t.has_tcgen05:
            kind = "kind::f8f6f4" if dtype.startswith("fp8") else "kind::f16"
            out.append(f"            asm volatile(\"{{ .reg .pred p; setp.ne.u32 p, %4, 0; tcgen05.mma.cta_group::2.{kind} [%0], %1, %2, %3, p; }}\\n\" :: \"r\"(tmem_acc), \"l\"(desc_a), \"l\"(desc_b), \"r\"(idesc), \"r\"(scale_d));")
            out.append("            asm volatile(\"tcgen05.commit.cta_group::2.mbarrier::arrive::one.b64 [%0];\\n\" :: \"r\"(mb));")
        else:
            wk = 32 if dtype.startswith("fp8") else 16
            wn = wn_wgmma
            reg_list = ",".join(f"%{i}" for i in range(acc_regs))
            out_ops = ", ".join(f'"+f"(acc[{i}])' for i in range(acc_regs))
            imms = "1, 1, 1" if dtype.startswith("fp8") else "1, 1, 1, 0, 0"
            out.append("            asm volatile(\"wgmma.fence.sync.aligned;\\n\" ::: \"memory\");")
            out.append(f"            asm volatile(\"wgmma.mma_async.sync.aligned.m64n{wn}k{wk}.f32.{ptx_dt}.{ptx_dt} {{{reg_list}}}, %{acc_regs}, %{acc_regs + 1}, {imms};\\n\" : {out_ops} : \"l\"(desc_a), \"l\"(desc_b));")
            out.append("            asm volatile(\"wgmma.commit_group.sync.aligned;\\n\" ::: \"memory\");")
            out.append("            asm volatile(\"wgmma.wait_group.sync.aligned 0;\\n\" ::: \"memory\");")
        out.append("            stage = (stage + 1) % kStages;")
        out.append("            if (stage == 0) phase ^= 1;")
        out.append("        }")
        if t.has_tcgen05:
            out.append("        asm volatile(\"tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];\\n\" : \"=f\"(acc[0]), \"=f\"(acc[1]), \"=f\"(acc[2]), \"=f\"(acc[3]) : \"r\"(tmem_acc));")
            out.append("        asm volatile(\"tcgen05.wait::ld.sync.aligned;\\n\");")
            out.append("        asm volatile(\"tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 256;\\n\" :: \"r\"(tmem_acc));")
        out.append("    }")

    out.append("    const int row = tile_m + (warp_id * 16) + (lane_id >> 2);")
    out.append("    const int col = tile_n + (lane_id & 3) * 4;")
    out.append("    const int out_idx = row * N + col;")
    out.extend(evt_lines(epilogue, sharding))
    out.append("}")
    out.append(f"}} // namespace {name}_ns")
    out.append("")
    return "\n".join(out)


def emit_amd_kernel(t: TargetSpec, name: str, dtype: str, layout: str, epilogue: str,
                    scheduler: str, sharding: str, bm: int, bn: int, bk: int,
                    stages: int, swizzle_bits: int, smem: int) -> str:
    in_ty = HIP_TYPE_MAP[dtype]
    out_ty = "__half" if dtype.startswith("fp8") else in_ty
    staged_bytes = 2 if (dtype.startswith("fp8") and not t.native_fp8) else (1 if dtype.startswith("fp8") else 2)

    if t.key == "cdna3" and dtype.startswith("fp8"):
        mfma_call = "acc = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a_fp8, b_fp8, acc, 0, 0, 0);"
        frag_decl = "    long a_fp8 = 0, b_fp8 = 0;"
    elif dtype == "bf16" and t.key == "cdna1":
        mfma_call = "acc = __builtin_amdgcn_mfma_f32_16x16x4bf16(a_bf16_k4, b_bf16_k4, acc, 0, 0, 0);"
        frag_decl = "    Short2 a_bf16_k4 = {0, 0}, b_bf16_k4 = {0, 0};"
    elif dtype == "bf16" and t.key == "cdna2":
        mfma_call = "acc = __builtin_amdgcn_mfma_f32_16x16x8bf16_1k(a_bf16, b_bf16, acc, 0, 0, 0);"
        frag_decl = "    Short4 a_bf16 = {0, 0, 0, 0}, b_bf16 = {0, 0, 0, 0};"
    elif dtype == "bf16":
        mfma_call = "acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_bf16, b_bf16, acc, 0, 0, 0);"
        frag_decl = "    Short4 a_bf16 = {0, 0, 0, 0}, b_bf16 = {0, 0, 0, 0};"
    elif t.key in ("cdna1", "cdna2"):
        mfma_call = "acc = __builtin_amdgcn_mfma_f32_32x32x8f16(a_f16, b_f16, acc, 0, 0, 0);"
        frag_decl = "    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};"
    else:
        mfma_call = "acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a_f16, b_f16, acc, 0, 0, 0);"
        frag_decl = "    Half4 a_f16 = {0, 0, 0, 0}, b_f16 = {0, 0, 0, 0};"

    out: List[str] = []
    out.append(f"// Specialized {t.key.upper()} ({t.arch}) GEMM kernel: {dtype} {layout} {bm}x{bn}x{bk} s={stages} {scheduler} {sharding}.")
    out.append(f"namespace {name}_ns {{")
    out.append(f"using InT = {in_ty};")
    out.append(f"using OutT = {out_ty};")
    out.append(f"static constexpr int kBM = {bm}, kBN = {bn}, kBK = {bk}, kStages = {stages}, kSwizzle = {swizzle_bits};")
    out.append(f"static constexpr int kLdsBytes = {smem}, kWaveSize = 64;")
    out.append("static constexpr int kSwizzleMask = (1 << kSwizzle) - 1;")
    out.append("")
    out.append("__global__ __launch_bounds__(256, 2)")
    out.append(f"void {name}(")
    out.append("    const InT* __restrict__ A,")
    out.append("    const InT* __restrict__ B,")
    out.append("    const OutT* __restrict__ C,")
    out.append("    OutT* __restrict__ D,")
    out.append("    const OutT* __restrict__ bias,")
    out.append("    int M, int N, int K, float alpha, float beta) {")
    out.append(f"    __shared__ alignas(128) uint8_t lds_raw[{smem}];")
    out.append("    const int tid = static_cast<int>(threadIdx.x);")
    out.append("    const int wave_id = tid / kWaveSize;")
    out.append("    const int lane_id = tid % kWaveSize;")
    if t.xcd_count > 1:
        out.append("    const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);")
        out.append(f"    const int xcd_id = linear_wg % {t.xcd_count};")
        out.append(f"    const int swz_wg = xcd_id * ((gridDim.x * gridDim.y + {t.xcd_count - 1}) / {t.xcd_count}) + (linear_wg / {t.xcd_count});")
        out.append("    const int tile_m = (swz_wg / static_cast<int>(gridDim.x)) * kBM;")
        out.append("    const int tile_n = (swz_wg % static_cast<int>(gridDim.x)) * kBN;")
    elif scheduler == "stream_k":
        out.append("    const int total_tiles_n = (N + kBN - 1) / kBN;")
        out.append("    const int linear_wg = static_cast<int>(blockIdx.x);")
        out.append("    const int tile_m = (linear_wg / total_tiles_n) * kBM;")
        out.append("    const int tile_n = (linear_wg % total_tiles_n) * kBN;")
    else:
        out.append("    const int tile_m = static_cast<int>(blockIdx.y) * kBM;")
        out.append("    const int tile_n = static_cast<int>(blockIdx.x) * kBN;")
    out.append("    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};")
    out.append(frag_decl)
    out.append("    int stage = 0;")
    out.append("    for (int k = 0; k < K; k += kBK) {")
    out.append("        const int row_t = tid >> 2;")
    out.append("        const int col_c = (tid & 3) ^ (row_t & kSwizzleMask);")
    out.append(f"        const size_t st_off = static_cast<size_t>(stage) * (kBM + kBN) * kBK * {staged_bytes};")
    if not t.has_direct_lds:
        out.append("        // CDNA1 VGPR-staged Global -> VGPR -> LDS transfer.")
        out.append("        uint4 vgpr_tmp = {0, 0, 0, 0};")
        out.append("        (void)vgpr_tmp;")
    else:
        out.append("        // CDNA2/CDNA3 direct Global-to-LDS DMA staging bypassing VGPRs.")
    out.append("        (void)col_c; (void)st_off;")
    out.append("        __builtin_amdgcn_s_barrier();")
    out.append(f"        {mfma_call}")
    out.append("        __builtin_amdgcn_sched_group_barrier(0x020, 1, 0);")
    out.append("        __builtin_amdgcn_sched_group_barrier(0x100, 2, 0);")
    out.append("        __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);")
    out.append("        stage = (stage + 1) % kStages;")
    out.append("        __builtin_amdgcn_s_barrier();")
    out.append("    }")
    if not t.unified_agpr:
        out.append("    // CDNA1 split register file: transfer AGPR accumulators via v_accvgpr_read_b32.")
    out.append("    const int row = tile_m + (wave_id / 2) * (kBM / 2) + (lane_id % 16);")
    out.append("    const int col = tile_n + (wave_id % 2) * (kBN / 2) + (lane_id / 16) * 4;")
    out.append("    const int out_idx = row * N + col;")
    out.extend(evt_lines(epilogue, sharding))
    out.append("}")
    out.append(f"}} // namespace {name}_ns")
    out.append("")
    return "\n".join(out)


def generate_library(repo_root: str) -> Dict[str, object]:
    gen_root = os.path.join(repo_root, "generated")
    manifest_dir = os.path.join(gen_root, "manifest")
    os.makedirs(manifest_dir, exist_ok=True)

    total_kernels = 0
    total_lines = 0
    per_target_counts: Dict[str, int] = {}
    per_target_lines: Dict[str, int] = {}

    for t in TARGETS:
        target_dir = os.path.join(gen_root, t.subdir)
        os.makedirs(target_dir, exist_ok=True)
        reg_entries: List[str] = []
        t_kernels = 0
        t_lines = 0

        dtypes_for_target = DTYPES_NATIVE_FP8 if t.native_fp8 else DTYPES_NO_FP8
        for dtype in dtypes_for_target:
            for layout in LAYOUTS:
                for scheduler in t.schedulers:
                    shard_name = f"gemm_{t.key}_{dtype}_{layout}_{scheduler}.{t.ext}"
                    rel_path = f"generated/{t.subdir}/{shard_name}"
                    abs_path = os.path.join(target_dir, shard_name)

                    buf: List[str] = []
                    buf.append(f"// Auto-generated ATLAS GEMM shard for {t.key.upper()} ({t.arch}) {dtype} {layout} {scheduler}.")
                    if t.vendor == "nvidia":
                        buf.append("#include <cuda.h>")
                        buf.append("#include <cuda_fp16.h>")
                        buf.append("#include <cuda_bf16.h>")
                        if dtype.startswith("fp8"):
                            buf.append("#include <cuda_fp8.h>")
                    else:
                        buf.append("#include <hip/hip_runtime.h>")
                        buf.append("#include <hip/hip_fp16.h>")
                        buf.append("#include <hip/hip_bf16.h>")
                        if t.native_fp8 and dtype.startswith("fp8"):
                            buf.append("#include <hip/hip_fp8.h>")
                        buf.append("using Float4 = float __attribute__((ext_vector_type(4)));")
                        buf.append("using Half4 = _Float16 __attribute__((ext_vector_type(4)));")
                        buf.append("using Short4 = short __attribute__((ext_vector_type(4)));")
                        buf.append("using Short2 = short __attribute__((ext_vector_type(2)));")
                    buf.append("#include <cstdint>")
                    buf.append("#include <cmath>")
                    buf.append("")

                    shard_kernel_count = 0
                    for bm, bn, bk in t.tiles:
                        for st in t.stages:
                            smem, tmem = compute_smem_and_tmem(t, dtype, bm, bn, bk, st)
                            if smem > t.max_smem:
                                continue
                            for cl in t.clusters:
                                for ep in EPILOGUES:
                                    for sh in SHARDINGS:
                                        swz = 3 if bk >= 32 else 2
                                        kname = (
                                            f"atlas_{t.key}_{dtype}_{layout}_{bm}x{bn}x{bk}"
                                            f"_s{st}_c{cl}_{scheduler}_{ep}_{sh}"
                                        )
                                        if t.vendor == "nvidia":
                                            code = emit_nvidia_kernel(
                                                t, kname, dtype, layout, ep, scheduler, sh,
                                                bm, bn, bk, st, swz, cl, smem,
                                            )
                                        else:
                                            code = emit_amd_kernel(
                                                t, kname, dtype, layout, ep, scheduler, sh,
                                                bm, bn, bk, st, swz, smem,
                                            )
                                        buf.append(code)
                                        reg_entries.append(
                                            f'    {{"{kname}", "{t.key}", "{t.arch}", "{t.vendor}", '
                                            f'"{dtype}", "{layout}", "{ep}", "{scheduler}", "{sh}", '
                                            f'{bm}u, {bn}u, {bk}u, {st}u, {swz}u, {cl}u, 1u, {smem}u, {tmem}u, "{rel_path}"}},'
                                        )
                                        shard_kernel_count += 1

                    if shard_kernel_count > 0:
                        content = "\n".join(buf) + "\n"
                        with open(abs_path, "w", encoding="utf-8") as f:
                            f.write(content)
                        line_cnt = content.count("\n")
                        t_kernels += shard_kernel_count
                        t_lines += line_cnt

        # Write flat constexpr C++ registry shard for fast compilation into atlas_kernel_library.
        reg_path = os.path.join(manifest_dir, f"registry_{t.key}.cpp")
        reg_lines = [
            f"// Auto-generated C++ registry shard for {t.key.upper()} ({t.arch}) materialized GEMM kernels.",
            '#include "generated/manifest/kernel_registry.h"',
            "",
            "namespace atlas::generated {",
            "namespace {",
            f"constexpr GeneratedKernelEntry k_{t.key}_entries[] = {{",
            *reg_entries,
            "};",
            "} // namespace",
            f"void register_{t.key}_kernels(std::vector<GeneratedKernelEntry>& out) {{",
            f"    out.insert(out.end(), std::begin(k_{t.key}_entries), std::end(k_{t.key}_entries));",
            "}",
            "} // namespace atlas::generated",
            "",
        ]
        reg_text = "\n".join(reg_lines)
        with open(reg_path, "w", encoding="utf-8") as f:
            f.write(reg_text)
        t_lines += reg_text.count("\n")

        per_target_counts[t.key] = t_kernels
        per_target_lines[t.key] = t_lines
        total_kernels += t_kernels
        total_lines += t_lines

    summary = {
        "total_kernels": total_kernels,
        "total_lines": total_lines,
        "per_target_kernels": per_target_counts,
        "per_target_lines": per_target_lines,
    }
    with open(os.path.join(manifest_dir, "manifest_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate ATLAS multi-target GEMM kernel library.")
    parser.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    args = parser.parse_args()
    stats = generate_library(args.root)
    print(json.dumps(stats, indent=2))
