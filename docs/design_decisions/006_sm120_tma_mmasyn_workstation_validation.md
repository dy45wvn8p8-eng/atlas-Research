# ADR 006: GeForce Blackwell (`sm_120`) 1-CTA TMA + `mma.sync` Local Workstation Validation Target

## Status
Archived / Rolled Back to `pre-sm120` (Originally Implemented & Silicon Verified on Physical `NVIDIA GeForce RTX 5070 Ti` / `sm_120` in `ab785e6`; Active Codebase Rolled Back to the 7-Target `pre-sm120` Baseline in `ae0c25f` to Pursue `ncu`-Verifiable Profiling; Preserved for Historical Reference)

> **Archive & Verification Scope Notice**
> - **Codebase Rollback Notice**: The `rtx5070ti` (`sm_120`) implementation documented below has been removed from the active `main` source tree (`ae0c25f`) so hardware validation can proceed from the `pre-sm120` 7-datacenter-target baseline (`ac8a861`) in an **`ncu`-verifiable GPU environment**. The original `sm_120` source snapshot remains preserved in Git history at commit `ab785e6`.
> - **Historical Physical Silicon Record (`MEASURED_HW`, at `ab785e6`)**: Local **`rtx5070ti` (`sm_120`, GB203)** end-to-end dynamic CUDA codegen, emitted `cuTensorMapEncodeTiled` host launcher, FP64 CPU reference numerical validation across `fp16`/`bf16`/`fp8_e4m3`/`fp8_e5m2` (`BiasGELU` on non-tile-multiple `264×256×128`), and live `cudaEventElapsedTime` benchmarking vs. `cuBLAS`.
> - **Not Yet Verified on Physical Datacenter Silicon**: The 7 datacenter targets (`a100`, `h100`, `h200`, `b200`, `cdna1`, `cdna2`, `cdna3`) and the 16,896 static `generated/` kernel configurations remain `OFFLINE_COMPILE` / `ESTIMATED_MODEL` until executed on physical datacenter hardware.

---

## 1. Context & Architectural Motivation

Prior to this ADR, ATLAS-GlassBox supported 7 datacenter GPU targets (`a100`, `h100`, `h200`, `b200`, `cdna1`, `cdna2`, `cdna3`) whose emitted kernels were verified only via host unit tests and offline `nvcc -cubin` assembly (ADR 005). Extending ATLAS to a local **GeForce Blackwell workstation target (`rtx5070ti` / `sm_120`)** closes the full **compile → launch → FP64 numerical check → live TFLOPS benchmark → model-vs-hardware residual** loop locally at zero cloud cost before running cloud datacenter validations.

### Critical ISA Distinction: GeForce Blackwell (`sm_120`) vs. Datacenter Blackwell (`sm_100a`)

Despite sharing the Blackwell architecture family name, **`sm_120` has a fundamentally different Tensor Core and CTA execution model than B200 (`sm_100a`) and H100 (`sm_90a`)**:

| Capability | A100 (`sm_80`) | H100 / H200 (`sm_90a`) | B200 (`sm_100a`) | **RTX 5070 Ti (`sm_120`, Workstation)** |
| :--- | :-: | :-: | :-: | :-: |
| **Async Global→SMEM** | `cp.async` | 2-CTA TMA Multicast | 2-CTA TMA Multicast | **1-CTA TMA (`shared::cta`)** + `cp.async` |
| **Tensor Core MMA** | `mma.sync.m16n8k16` | `wgmma.mma_async` | `tcgen05.mma` (TMEM) | **`mma.sync.m16n8k16` & `m16n8k32` (FP8)** |
| **Native FP8** | No (upcast) | Yes (`wgmma`) | Yes (`tcgen05`) | **Yes (`mma.sync.m16n8k32`)** |
| **WGMMA / TMEM / Clusters** | No / No / No | Yes / No / Yes | No / Yes (256 KB) / Yes | **No / No / No** |
| **Opt-in SMEM / Block** | 163 KB | 227 KB | 227 KB | **99 KB (`101,376 B`, silicon-queried)** |
| **SMEM / SM** | 164 KB | 228 KB | 228 KB | **100 KB (`102,400 B`, silicon-queried)** |
| **SMs / L2 / Memory** | 108 / 40 MB / 80 GB HBM2e | 132 / 50 MB / 80–141 GB HBM3(e) | 148 / 126 MB / 192 GB HBM3e | **70 / 48 MiB / 16 GiB GDDR7 (896 GB/s)** |
| **Dense FP32-Acc Peak** | 312.0 TF (FP16/BF16) | 989.5 / 1979.0 TF | 2250.0 / 4500.0 TF | **110.7 / 221.5 TF** *(at 3.09 GHz max boost)* |

---

## 2. Design & Implementation Across the Acyclic DAG

All changes strictly preserve the unidirectional CMake dependency DAG (`atlas_ir -> atlas_compiler -> atlas_backends -> atlas_autotuning -> atlas_bridge`, `atlas_ir -> atlas_runtime -> atlas_autotuning`):

1. **IR (`ir/gpu/target_info.h`, `ir/nvidia/ptx_intrinsics.h`)**:
   - Added `TargetArch::kNvidiaRTX5070Ti` (`"rtx5070ti"`) and `sm_120` PTX intrinsics (`kCpAsyncBulkTensor2DCta`, `kLdMatrixX2Trans`, `kMmaSyncM16N8K32FP8E4M3`, `kMmaSyncM16N8K32FP8E5M2`).
2. **Backend Target & MMA Atom (`backends/nvidia/target/sm_arch.h`, `backends/common/mma_atom.h`, `backends/common/backend_interface.h`)**:
   - Calibrated `SMArch::kRTX5070Ti` directly from physical `cudaDeviceProp` / `nvidia-smi` queries (`70` SMs, `101,376 B` opt-in SMEM, `48 MiB` L2, `896.0 GB/s` GDDR7, `supports_tma = true`, `supports_wgmma = false`, `supports_tcgen05 = false`, `supports_cluster = false`, `supports_native_fp8 = true`).
   - Added `SM120_16x8x16_F32{F16F16,BF16BF16}F32` and native `SM120_16x8x32_F32{E4M3E4M3,E5M2E5M2}F32` warp-level atoms (`issue_threads = 32`, `MmaIssueScope::kWarp`, `kSwizzle64B`).
3. **Lowering & Codegen (`gpu_to_nvgpu.cpp`, `async_copy_pass.cpp`, `cuda_codegen.cpp`, `host_stub_generator.cpp`)**:
   - Lowered `TileCopyOp` → 1-CTA `TMALoadOp` (`swizzle=64B`, `tma_scope="cta"`, mnemonic `cp.async.bulk.tensor.2d.shared::cta...`) and `TiledMmaOp` → `MMASyncOp` + `ldmatrix`.
   - Implemented `emit_blackwell_sm120_tma_body()` in `backends/nvidia/codegen/cuda_codegen.cpp`:
     - **Chunked 64B-swizzled TMA**: Tiles `A` and `B` in 64-byte-wide hardware-swizzled chunks (`kAtomCols = 64 / sizeof(InT)`), matching `CU_TENSOR_MAP_SWIZZLE_64B` = CuTe `Swizzle<2,4,3>` (`c16 ^ ((r >> 1) & 3)`, independently verified with `0 / 1024` byte mismatches on silicon).
     - **Software-pipelined `mbarrier` ring buffer**: Emits `fence.proxy.async.shared::cta;` after `mbarrier.init` to order the generic and async proxies per PTX ISA 8.x, overlaps TMA prefetch for `kt + (kStages - 1)` with warp MMA execution on `kt % kStages`, tracks parity via `(kt / kStages) & 1`, and enforces compile-time `static_assert` checks on tile/atom/warp divisibility.
     - **Fragment loads & MMA**: Uses `ldmatrix.sync.aligned.m8n8.x4.shared.b16` for `A` (all 4 dtypes), `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16` for FP16/BF16 `B`, and swizzled 4-byte packed register loads for row-major FP8 `B` (since `ldmatrix.trans.b16` transposes 16-bit elements rather than 8-bit FP8 bytes), feeding `mma.sync.aligned.m16n8k16` (FP16/BF16) and `mma.sync.aligned.m16n8k32` (FP8 E4M3/E5M2).
     - **Bounds-safe EVT epilogue**: Evaluates `EpilogueVisitorTree` (`none`, `bias`, `bias_relu`, `bias_gelu`, `residual_add`) across every `(kTilesM × kTilesN × 4)` accumulator inside `if (row < M && col < N)` (with null-checked `C` and `bias`) so non-tile-multiple edge shapes never perform out-of-bounds reads or writes.
   - Updated `host_stub_generator.cpp` so `sm_120` emits a runnable `launch_atlas_gemm_NVIDIA_RTX_5070_TI_<dtype>()` host function that validates 16-byte TMA stride alignment (`K * sizeof(InT)` and `N * sizeof(InT)`), checks `cuTensorMapEncodeTiled` (`CU_TENSOR_MAP_SWIZZLE_64B`) and `cudaFuncSetAttribute` error statuses before launching, and launches the kernel directly.
4. **Cloud & Local Verification Pipeline (`tools/cloud_verification_report.py`, `scripts/cloud_verify.sh`)**:
   - Auto-detects `sm_120` (`rtx5070ti`), compiles unmodified ATLAS-emitted `.cu` sources via `nvcc -O3 -arch=sm_120 -lcuda`, runs FP64 CPU reference numerical validation across all 4 dtypes (`264×256×128`, `bias_gelu`), benchmarks live `cudaEventElapsedTime` throughput across configured shapes, and renders a 3-way `Analytical Pred (ESTIMATED_MODEL)` vs. `cuBLAS (MEASURED_HW)` vs. `ATLAS Kernel (MEASURED_HW)` residual table.
   - Note: `generated/` retains its 16,896 datacenter kernel entries without inflating repository size with consumer shards; `rtx5070ti` is exercised through dynamic IR-to-CUDA codegen.

---

## 3. Open-Source References, Licenses & Usage Scope

Consistent with ATLAS-GlassBox's attribution policy ([README.md](../../README.md), [polyhedral_affine.md](../research_notes/polyhedral_affine.md)), every external specification and open-source concept referenced during the `sm_120` implementation is explicitly scoped below:

| External Reference / Project | License | Referenced Concepts / Specifications | Exact Usage Scope in ATLAS-GlassBox | Verbatim Code Copied? |
| :--- | :--- | :--- | :--- | :-: |
| **[NVIDIA CUTLASS 3.x (CuTe)](https://github.com/NVIDIA/cutlass)** | BSD-3-Clause | `include/cute/swizzle.hpp` (`Swizzle<2,4,3>` ↔ `SWIZZLE_64B` byte mapping), `include/cute/atom/mma_traits_sm80.hpp` / `mma_traits_sm89.hpp` / `mma_traits_sm120.hpp` (`ThrID = Layout<_32>`, warp `m16n8k16` & `m16n8k32` FP8 atom shapes/layouts), `include/cute/atom/copy_traits_sm90_tma.hpp` (chunked 64B TMA box tiling) | Informed `SM120_*` atom descriptors in `backends/common/mma_atom.h` and chunked 64B-swizzled TMA addressing math in `backends/nvidia/codegen/cuda_codegen.cpp` | **No** (0 lines copied; no CUTLASS headers linked) |
| **[OpenAI Triton](https://github.com/triton-lang/triton)** | MIT | `include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td` (`SwizzledSharedEncodingAttr` `perPhase=2, maxPhase=4` on 64B rows) | Aligned `SwizzlingPass` & `TritonSwizzleSpec` (`swizzle_bits=3` auto-clamping to 2 bits on 64B tiles for conflict-free 32-bank layout) | **No** (0 lines copied; no Triton dependency) |
| **NVIDIA PTX ISA 8.7+ & CUDA Driver/cuBLAS API** | Proprietary Vendor Spec / SDK | Inline PTX syntax (`cp.async.bulk.tensor.2d.shared::cta`, `mbarrier.*`, `ldmatrix.m8n8.{x4,x2.trans}`, `mma.sync.aligned.m16n8k{16,32}`), `cuTensorMapEncodeTiled` (`<cuda.h>`), `cublasGemmEx` (`<cublas_v2.h>`) | Emitted as target device source text in `cuda_codegen.cpp` / `host_stub_generator.cpp` and compiled externally by `nvcc` during verification probes in `tools/cloud_verification_report.py`. Core C++17 libraries (`atlas_ir`, `atlas_compiler`, `atlas_backends`, `atlas_runtime`, `atlas_autotuning`) have **zero compile-time link/header dependency** on CUDA SDKs. | N/A (standard ISA / public C ABI) |

---

## 4. Physical Silicon Verification Results (`MEASURED_HW` on RTX 5070 Ti `sm_120`)

### 4.1 Silicon-Driven Occupancy Calibration (`4096 × 4096 × 4096`, Standalone Tile Sweep — `MEASURED_HW`)

Initial uncalibrated autotuning on `sm_120` selected `64×64×64, s=4` (FP16) and `64×64×128, s=4` (FP8) because `AnalyticalRooflineModel` rewarded 4 pipeline stages without modeling `sm_120`'s **50 KB per-CTA SMEM threshold for 2 resident CTAs/SM** (`sharedMemPerMultiprocessor = 102,400 B`). A standalone silicon tile sweep (separate from the `./scripts/cloud_verify.sh` run in Table 4.3) revealed a sharp occupancy cliff:

| Dtype | Tile & Stages | SMEM / CTA (128B-aligned) | Resident CTAs / SM | Sweep Latency (`MEASURED_HW`) | Sweep TFLOPS (`MEASURED_HW`) |
| :--- | :--- | ---: | :-: | ---: | ---: |
| `fp16` | `64×64×64, s=4` *(pre-calibration)* | 65,792 B | 1 | 2,041.4 us | 67.32 TF |
| `fp16` | `64×128×64, s=4` | 98,560 B | 1 | 1,863.3 us | 73.76 TF |
| `fp16` | `128×128×32, s=4` | 65,792 B | 1 | 1,863.8 us | 73.74 TF |
| `fp16` | **`128×128×32, s=3` *(calibrated)*** | **49,408 B** | **2** | **1,502.7 us** | **91.46 TF (+35.9%)** |
| `fp8_e4m3` | `64×64×128, s=4` *(pre-calibration)* | 65,792 B | 1 | 1,824.1 us | 75.35 TF |
| `fp8_e4m3` | `64×128×128, s=4` | 98,560 B | 1 | 1,664.9 us | 82.55 TF |
| `fp8_e4m3` | **`128×128×64, s=3` *(calibrated)*** | **49,408 B** | **1** *(166 regs)* | **1,083.9 us** | **126.80 TF (+68.3%)** |

Restricting `SearchSpace` on `sm_120` to the 49 KB 2-CTA/SM envelope (`128×128×32, s={2,3}`, `split_k=1` for FP16/BF16 and `128×128×64, s={2,3}`, `split_k=1` for FP8) lifted real silicon throughput by **+35% (FP16)** and **+67% (FP8)** while keeping all 7 datacenter targets' analytical projections untouched.

### 4.2 End-to-End Numerical Verification (`MEASURED_HW` vs. FP64 CPU Reference, `264×256×128`, `BiasGELU`)

| Dtype | Emitted Tile | PTX Resource Audit (`OFFLINE_COMPILE`) | Max Abs Error | Cosine Similarity | Non-Finite | Status |
| :--- | :--- | :--- | ---: | ---: | :-: | :-: |
| `fp16` | `128×128×32, s=3` | 120 regs, 0 B spill | `0.000242` (≤ `0.01`) | `0.99999998` | 0 | **PASS** |
| `bf16` | `128×128×32, s=3` | 120 regs, 0 B spill | `0.001944` (≤ `0.02`) | `0.99999847` | 0 | **PASS** |
| `fp8_e4m3` | `128×128×64, s=3` | 166 regs, 0 B spill | `0.000242` (≤ `0.05`) | `0.99999998` | 0 | **PASS** |
| `fp8_e5m2` | `128×128×64, s=3` | 166 regs, 0 B spill | `0.000239` (≤ `0.05`) | `0.99999998` | 0 | **PASS** |

Additionally, an independent 9-case silicon stress suite verified all 5 EVT epilogues (`none`, `bias`, `bias_relu`, `bias_gelu`, `residual_add`), non-trivial `alpha`/`beta`/`C`, odd non-tile-multiple shapes (`137×144×96`, `193×208×160`, `145×160×128`, `200×224×128`), and custom `Schedule` overrides (`64×128×32 s=2`, `128×128×64 s=2`) with `9 / 9 PASS` (`max_abs = 0.000000–0.003852`, `cos >= 0.99999867`, `0` non-finite), alongside `cuobjdump --dump-sass` confirming `UTMALDG` + `LDSM` + Tensor Core MMA with zero `WGMMA`/`UTCMMA` and zero local-memory spills (`LDL`/`STL`).

### 4.3 Analytical Roofline (`ESTIMATED_MODEL`) vs. Physical RTX 5070 Ti (`MEASURED_HW` — `./scripts/cloud_verify.sh`)

| Shape | Dtype | Analytical Pred (`ESTIMATED_MODEL`) | cuBLAS (`MEASURED_HW`) | ATLAS Kernel (`MEASURED_HW`) | ATLAS / cuBLAS | ATLAS / Pred |
| :--- | :--- | ---: | ---: | ---: | :-: | :-: |
| `4096×4096×4096` | `fp16` | 84.25 TF (`1631.3 us`) | 99.90 TF (`1375.7 us`) | **91.12 TF** (`1508.4 us`) | **91.2%** | **108.2%** |
| `4096×4096×4096` | `bf16` | 84.25 TF (`1631.3 us`) | 99.52 TF (`1381.0 us`) | **91.08 TF** (`1509.1 us`) | **91.5%** | **108.1%** |
| `4096×4096×4096` | `fp8_e4m3` | 168.07 TF (`817.7 us`) | — | **125.95 TF** (`1091.2 us`) | — | **74.9%** |
| `1024×1024×1024` | `fp16` | 71.35 TF (`30.1 us`) | 24.56 TF (`87.5 us`) | **31.79 TF** (`67.6 us`) | **129.4%** | **44.6%** |
| `1024×1024×1024` | `bf16` | 71.35 TF (`30.1 us`) | 31.18 TF (`68.9 us`) | **33.64 TF** (`63.8 us`) | **107.9%** | **47.1%** |
| `1024×1024×1024` | `fp8_e4m3` | 120.95 TF (`17.8 us`) | — | **22.45 TF** (`95.6 us`) | — | **18.6%** |

**Observed Hardware Residuals**:
1. **Large compute-bound FP16/BF16 (`4096³`)**: ATLAS achieves **91.2%–91.5% of cuBLAS** (`91.1 TF` vs `99.5–99.9 TF`) and tracks `AnalyticalRooflineModel` within **~8%**.
2. **Large FP8 (`4096³`, 74.9% of model)**: Row-major `B` requires scalar SMEM byte-gathering into `mma.sync.m16n8k32` `.col` registers (`166` regs → 1 CTA/SM) because `ldmatrix.trans.b16` transposes 16-bit elements; adding column-major `B` (`TN` layout) with direct `ldmatrix.x2.b16` is identified as a clear next optimization.
3. **Small grid (`1024³`, 64 CTAs on 70 SMs)**: `AnalyticalRooflineModel` omits fixed kernel launch / WSL2 WDDM submission jitter and single-wave ramp-up overhead (~30–60 µs).
