# ATLAS-GlassBox Cloud Verification & Roofline Report

> **Generated**: 2026-12-29 02:37:02 KST (2026-12-28 17:37:02 UTC)  
> **Host**: `sandbox` — Linux 6.18.58.1-microsoft-standard-WSL2 (x86_64)  
> **Git Revision**: `main@0d25183` (dirty)  
> **Detected GPU(s)**: NVIDIA GeForce RTX 5070 Ti (`sm_120`)

> **Provenance Classification Notice (ADR 003 / Glass-Box Standard)**
> Every metric in this report is explicitly tagged with its verification provenance so analytical projections are never conflated with physical GPU measurements:
> - **`HOST_VERIFIED`**: Host C++17 build, `ctest` unit tests, and Python DSL integration tests.
> - **`OFFLINE_COMPILE`**: Real vendor compiler (`nvcc -cubin` / `hipcc`) compilation & static resource audit (registers, SMEM/LDS, spills, binary size) without physical GPU execution.
> - **`MEASURED_HW`**: Live measurements executed and timed on physical GPU silicon (device query, `cuBLAS`/`rocBLAS` GEMM events, arch-matched ATLAS kernel smoke launch, and optional hardware profiler counters).
> - **`ESTIMATED_MODEL`**: Analytical roofline & multi-GPU scale-out estimates from `atlas.compile_gemm()` (`AnalyticalRooflineModel`), **not** physical hardware measurements.

---

## 1. Verification Scorecard

| Stage | Provenance | Status | Summary |
| :--- | :--- | :-: | :--- |
| C++17 CMake Build | `HOST_VERIFIED` | **PASS** | Elapsed `0.2s`, warnings `0` |
| C++ Unit Tests (`ctest`) | `HOST_VERIFIED` | **PASS** | `10 / 10` C++ unit tests passed (`0.24s`) |
| Python E2E Integration | `HOST_VERIFIED` | **PASS** | `3 / 3` Python E2E suites passed |
| Offline Kernel Compilation | `OFFLINE_COMPILE` | **PASS** | Dynamic codegen `16 / 16` PASS, generated shards `15 / 15` PASS |
| Physical GPU Benchmark & Smoke | `MEASURED_HW` | **PASS** | NVIDIA GeForce RTX 5070 Ti (`sm_120`), 4 live GEMM points; ATLAS smoke: `SKIPPED` |
| Analytical Roofline Baseline | `ESTIMATED_MODEL` | **PASS** | 7-target single-GPU (`4096³`) & 8-GPU Flux scale-out projections computed |

---

## 2. Environment, Toolchain & Hardware Snapshot

| Item | Value |
| :--- | :--- |
| Host / OS | `sandbox` — Linux 6.18.58.1-microsoft-standard-WSL2 (x86_64) |
| CPU / RAM | AMD Ryzen 7 7800X3D 8-Core Processor (`16` logical cores) / 15.2 GiB |
| Git | `main@0d25183` (`dirty`) |
| CMake | cmake version 4.2.3 |
| Ninja | 1.13.2 |
| C++ Compiler | c++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0 |
| Python | Python 3.14.4 (numpy: not installed) |
| CUDA Toolkit (`nvcc`) | CUDA 13.2 (V13.2.86) |
| Nsight Compute (`ncu`) | _not installed_ |
| ROCm HIP (`hipcc`) | _not installed_ |
| ROCProfiler (`rocprofv3`) | _not installed_ |

### Detected Physical GPUs (`MEASURED_HW` Inventory)

| Index | Vendor | Device Name | Arch | Memory | Driver / Runtime | Matched ATLAS Target |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 0 | NVIDIA | NVIDIA GeForce RTX 5070 Ti | `sm_120` | 16303 MiB | 617.42 | _unmapped (non-datacenter / custom)_ |

---

## 3. Host Build, Unit Tests & Python Integration (`HOST_VERIFIED`)

### C++ Unit Tests (`ctest`)

| # | Test Target | Status | Duration |
| :-: | :--- | :-: | ---: |
| 1 | `test_ir_builder` | **PASS** | 0.00 s |
| 2 | `test_affine_map` | **PASS** | 0.01 s |
| 3 | `test_dependence` | **PASS** | 0.00 s |
| 4 | `test_tiling_fusion` | **PASS** | 0.00 s |
| 5 | `test_bufferization` | **PASS** | 0.00 s |
| 6 | `test_cuda_codegen` | **PASS** | 0.01 s |
| 7 | `test_hip_codegen` | **PASS** | 0.01 s |
| 8 | `test_mma_atom` | **PASS** | 0.00 s |
| 9 | `test_allocator` | **PASS** | 0.00 s |
| 10 | `test_module_loader` | **PASS** | 0.15 s |

### Python Integration Suites

| Suite | Status | Duration | Notes |
| :--- | :-: | ---: | :--- |
| `tests/integration/test_e2e_gemm.py` | **PASS** | 0.11 s | test_e2e_gemm PASSED |
| `tests/integration/test_e2e_elementwise.py` | **PASS** | 0.07 s | test_e2e_elementwise PASSED |
| `tests/integration/test_multi_gpu_comm.py` | **PASS** | 0.12 s | test_multi_gpu_comm PASSED |

---

## 4. Offline Kernel Compilation & Resource Audit (`OFFLINE_COMPILE`)

> **Scope Notice**: Compiles ATLAS-emitted kernels through real vendor toolchains (`nvcc -cubin -Xptxas=-v` / `hipcc -c -O3`) to verify ISA/PTX/ROCDL assembly legality and register/SMEM/LDS/spill budgets. Does **not** verify runtime execution or numerical accuracy.

### 4.1 Dynamic Codegen (`atlas.compile_gemm`, `4096×4096×4096`, `bias_gelu`)

| Target | Arch | Dtype | Status | Binary Size | Compiler Resource Summary | Time | Notes |
| :--- | :--- | :--- | :-: | ---: | :--- | ---: | :--- |
| `a100` | `sm_80` | `fp16` | **PASS** | 8,608 B | 24 regs, 0 B spill | 0.64 s | - |
| `a100` | `sm_80` | `bf16` | **PASS** | 8,736 B | 24 regs, 0 B spill | 0.63 s | - |
| `a100` | `sm_80` | `fp8_e4m3` | **PASS** | 8,864 B | 24 regs, 0 B spill | 0.68 s | - |
| `a100` | `sm_80` | `fp8_e5m2` | **PASS** | 8,864 B | 24 regs, 0 B spill | 0.69 s | - |
| `h100` | `sm_90a` | `fp16` | **PASS** | 11,784 B | 168 regs, 0 B spill | 0.69 s | - |
| `h100` | `sm_90a` | `bf16` | **PASS** | 11,912 B | 168 regs, 0 B spill | 0.74 s | - |
| `h100` | `sm_90a` | `fp8_e4m3` | **PASS** | 11,784 B | 168 regs, 0 B spill | 0.73 s | - |
| `h100` | `sm_90a` | `fp8_e5m2` | **PASS** | 11,784 B | 168 regs, 0 B spill | 0.72 s | - |
| `h200` | `sm_90a` | `fp16` | **PASS** | 11,784 B | 168 regs, 0 B spill | 0.72 s | - |
| `h200` | `sm_90a` | `bf16` | **PASS** | 11,912 B | 168 regs, 0 B spill | 0.73 s | - |
| `h200` | `sm_90a` | `fp8_e4m3` | **PASS** | 11,784 B | 168 regs, 0 B spill | 0.73 s | - |
| `h200` | `sm_90a` | `fp8_e5m2` | **PASS** | 11,784 B | 168 regs, 0 B spill | 0.73 s | - |
| `b200` | `sm_100a` | `fp16` | **PASS** | 20,216 B | 168 regs, 128 B smem, 0 B spill | 0.64 s | - |
| `b200` | `sm_100a` | `bf16` | **PASS** | 20,344 B | 168 regs, 128 B smem, 0 B spill | 0.62 s | - |
| `b200` | `sm_100a` | `fp8_e4m3` | **PASS** | 20,216 B | 168 regs, 128 B smem, 0 B spill | 0.66 s | - |
| `b200` | `sm_100a` | `fp8_e5m2` | **PASS** | 20,216 B | 168 regs, 128 B smem, 0 B spill | 0.64 s | - |

### 4.2 Representative Generated Kernel Shards (`generated/`)

| Target | Arch | Dtype | Shard File | Status | Binary Size | Compiler Resource Summary | Time |
| :--- | :--- | :--- | :--- | :-: | ---: | :--- | ---: |
| `a100` | `sm_80` | `fp16` | `gemm_a100_fp16_nn_data_parallel.cu` | **PASS** | 871,200 B | 24 regs, 0 B spill | 2.64 s |
| `a100` | `sm_80` | `bf16` | `gemm_a100_bf16_nn_data_parallel.cu` | **PASS** | 882,464 B | 24 regs, 0 B spill | 2.70 s |
| `a100` | `sm_80` | `fp8_e4m3` | `gemm_a100_fp8_e4m3_nn_data_parallel.cu` | **PASS** | 904,224 B | 24 regs, 0 B spill | 2.69 s |
| `h100` | `sm_90a` | `fp16` | `gemm_h100_fp16_nn_persistent_cluster.cu` | **PASS** | 2,408,984 B | 168 regs, 0 B spill | 10.74 s |
| `h100` | `sm_90a` | `bf16` | `gemm_h100_bf16_nn_persistent_cluster.cu` | **PASS** | 2,434,072 B | 168 regs, 0 B spill | 10.62 s |
| `h100` | `sm_90a` | `fp8_e4m3` | `gemm_h100_fp8_e4m3_nn_persistent_cluster.cu` | **PASS** | 2,772,760 B | 168 regs, 0 B spill | 12.23 s |
| `h100` | `sm_90a` | `fp8_e5m2` | `gemm_h100_fp8_e5m2_nn_persistent_cluster.cu` | **PASS** | 2,772,760 B | 168 regs, 0 B spill | 12.03 s |
| `h200` | `sm_90a` | `fp16` | `gemm_h200_fp16_nn_persistent_cluster.cu` | **PASS** | 1,716,120 B | 168 regs, 0 B spill | 7.47 s |
| `h200` | `sm_90a` | `bf16` | `gemm_h200_bf16_nn_persistent_cluster.cu` | **PASS** | 1,734,040 B | 168 regs, 0 B spill | 7.47 s |
| `h200` | `sm_90a` | `fp8_e4m3` | `gemm_h200_fp8_e4m3_nn_persistent_cluster.cu` | **PASS** | 2,792,728 B | 168 regs, 0 B spill | 12.74 s |
| `h200` | `sm_90a` | `fp8_e5m2` | `gemm_h200_fp8_e5m2_nn_persistent_cluster.cu` | **PASS** | 2,792,728 B | 168 regs, 0 B spill | 12.53 s |
| `b200` | `sm_100a` | `fp16` | `gemm_b200_fp16_nn_persistent_cluster.cu` | **PASS** | 3,067,392 B | 168 regs, 128 B smem, 0 B spill | 6.51 s |
| `b200` | `sm_100a` | `bf16` | `gemm_b200_bf16_nn_persistent_cluster.cu` | **PASS** | 3,087,872 B | 168 regs, 128 B smem, 0 B spill | 6.59 s |
| `b200` | `sm_100a` | `fp8_e4m3` | `gemm_b200_fp8_e4m3_nn_persistent_cluster.cu` | **PASS** | 4,916,640 B | 168 regs, 128 B smem, 0 B spill | 10.38 s |
| `b200` | `sm_100a` | `fp8_e5m2` | `gemm_b200_fp8_e5m2_nn_persistent_cluster.cu` | **PASS** | 4,916,640 B | 168 regs, 128 B smem, 0 B spill | 10.55 s |

---

## 5. Physical GPU Execution & Vendor Baseline (`MEASURED_HW`)

- **Active Device**: `NVIDIA GeForce RTX 5070 Ti` (`sm_120`, `70` SMs/CUs, `15.9 GiB` HBM/VRAM, driver `13.4`, runtime `13.2`)
- **Measured Vendor Baseline**: cuBLAS (`cublasGemmEx`, FP32 accumulate)

### 5.1 Live Vendor GEMM Measurements (`MEASURED_HW` — 10 warmup + 40 timed iterations)

| Provenance | Device (`Arch`) | Shape | Dtype | Median Latency | P95 Latency | Measured TFLOPS |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `MEASURED_HW` | NVIDIA GeForce RTX 5070 Ti (`sm_120`) | `1024x1024x1024` | `fp16` | 36.0 us | 122.8 us | **59.65 TF** |
| `MEASURED_HW` | NVIDIA GeForce RTX 5070 Ti (`sm_120`) | `4096x4096x4096` | `fp16` | 1389.4 us | 2686.4 us | **98.92 TF** |
| `MEASURED_HW` | NVIDIA GeForce RTX 5070 Ti (`sm_120`) | `1024x1024x1024` | `bf16` | 33.9 us | 56.6 us | **63.43 TF** |
| `MEASURED_HW` | NVIDIA GeForce RTX 5070 Ti (`sm_120`) | `4096x4096x4096` | `bf16` | 1377.7 us | 2538.3 us | **99.76 TF** |

### 5.2 ATLAS Emitted Kernel Smoke Launch (`MEASURED_HW`)

- **Status**: **SKIPPED** (target: `unmapped`) — Physical GPU (NVIDIA GeForce RTX 5070 Ti, sm_120) is not one of ATLAS's 7 datacenter targets

---

## 6. Analytical Roofline (`ESTIMATED_MODEL`) vs. Physical Hardware (`MEASURED_HW`)

### 6.1 Side-by-Side Model vs. Hardware Comparison

> **Note**: The attached physical GPU (`NVIDIA GeForce RTX 5070 Ti`, `sm_120`) is not one of ATLAS's 7 datacenter targets (`a100`, `h100`, `h200`, `b200`, `cdna1`, `cdna2`, `cdna3`). Live hardware telemetry is reported in Section 5 (`MEASURED_HW`) without computing misleading cross-GPU model residuals; when run on an A100/H100/H200/B200 or MI100/MI250X/MI300X cloud instance, this table automatically populates `Measured / Predicted %` and `Latency Delta`.

### 6.2 7-Target Single-GPU Roofline Reference (`4096×4096×4096`, `bias_gelu` — `ESTIMATED_MODEL`)

| Target | Arch | Provenance | FP16 TFLOPS (Latency) | BF16 TFLOPS (Latency) | FP8 E4M3 TFLOPS (Latency) | Autotuned FP16 Tile | SMEM / TMEM | AI (FP16) |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| **`a100`** | `sm_80` | `ESTIMATED_MODEL` | 259.5 TF (`529.6 us`) | 259.5 TF (`529.6 us`) | 208.4 TF (`659.5 us`) | `64x128x64`, `s=4` | 98,304 B / 0 B | 1305.5 |
| **`h100`** | `sm_90a` | `ESTIMATED_MODEL` | 842.8 TF (`163.1 us`) | 842.8 TF (`163.1 us`) | 1677.3 TF (`81.9 us`) | `128x256x32`, `s=4` | 98,560 B / 0 B | 1532.1 |
| **`h200`** | `sm_90a` | `ESTIMATED_MODEL` | 846.1 TF (`162.4 us`) | 846.1 TF (`162.4 us`) | 1686.4 TF (`81.5 us`) | `128x256x32`, `s=4` | 98,560 B / 0 B | 1532.1 |
| **`b200`** | `sm_100a` | `ESTIMATED_MODEL` | 2042.2 TF (`67.3 us`) | 2042.2 TF (`67.3 us`) | 4064.1 TF (`33.8 us`) | `128x128x64`, `s=4` | 131,328 B / 65,536 B | 1619.0 |
| **`cdna1`** | `gfx908` | `ESTIMATED_MODEL` | 138.5 TF (`992.3 us`) | 69.6 TF (`1973.8 us`) | 111.4 TF (`1234.1 us`) | `128x128x16`, `s=3` | 24,576 B / 0 B | 1354.0 |
| **`cdna2`** | `gfx90a` | `ESTIMATED_MODEL` | 161.7 TF (`850.2 us`) | 161.7 TF (`850.2 us`) | 129.9 TF (`1057.8 us`) | `64x128x16`, `s=3` | 18,432 B / 0 B | 1305.5 |
| **`cdna3`** | `gfx942` | `ESTIMATED_MODEL` | 1107.3 TF (`124.1 us`) | 1107.3 TF (`124.1 us`) | 2200.1 TF (`62.5 us`) | `64x128x16`, `s=3` | 18,432 B / 0 B | 1542.5 |

### 6.3 8-GPU Scale-Out Projections (`4096×4096×16384` — `ESTIMATED_MODEL`)

| Target (8 GPUs) | Arch | Provenance | FP16 `row_parallel` | FP16 `fused_gemm_rs` (Flux) | Flux Speedup | FP8 `fused_gemm_rs` | Comm (`row_parallel`) |
| :--- | :--- | :--- | ---: | ---: | :-: | ---: | ---: |
| **`8× a100`** | `sm_80` | `ESTIMATED_MODEL` | 1513.2 TF | **1979.8 TF** (`277.7 us`) | 1.31× | 1604.4 TF | 97.9 us |
| **`8× h100`** | `sm_90a` | `ESTIMATED_MODEL` | 3735.1 TF | **6101.8 TF** (`90.1 us`) | 1.63× | 11100.0 TF | 65.2 us |
| **`8× h200`** | `sm_90a` | `ESTIMATED_MODEL` | 3746.4 TF | **6132.0 TF** (`89.7 us`) | 1.64× | 11177.5 TF | 65.2 us |
| **`8× b200`** | `sm_100a` | `ESTIMATED_MODEL` | 8274.4 TF | **14507.1 TF** (`37.9 us`) | 1.75× | 25987.6 TF | 32.6 us |
| **`8× cdna1`** | `gfx908` | `ESTIMATED_MODEL` | 773.6 TF | **1048.1 TF** (`524.5 us`) | 1.35× | 851.8 TF | 212.8 us |
| **`8× cdna2`** | `gfx90a` | `ESTIMATED_MODEL` | 959.0 TF | **1236.0 TF** (`444.8 us`) | 1.29× | 1002.1 TF | 146.8 us |
| **`8× cdna3`** | `gfx942` | `ESTIMATED_MODEL` | 4294.8 TF | **7780.0 TF** (`70.7 us`) | 1.81× | 13514.3 TF | 65.5 us |

---

## 7. Reproducibility

```bash
./scripts/cloud_verify.sh
```
