# GEMM Roofline Analysis Across All 7 Target Architectures

> **Provenance & Hardware Verification Notice (Analytical Model — Not Hardware Measurements)**: **None of the performance numbers in Sections 2 and 3 have been measured or verified on physical GPU hardware.** All TFLOPS, latency, and speedup figures below are strictly **Analytical Model — Not Hardware Measurements** outputs computed by `atlas.compile_gemm()` (`AnalyticalRooflineModel` + `run_grid_search` + `plan_distributed_gemm`). Likewise, actual runtime execution of the generated kernels across the 7 GPU targets has **not yet been verified on real hardware**. Section 4 documents the Nsight Compute (`ncu`) and `rocprofv3` scripts prepared for future physical hardware validation (see also [mi300x_hardware_validation_plan.md](./mi300x_hardware_validation_plan.md)).

---

## 1. Hardware Specifications & Computed Roofline Ridge Points

Ridge point = $`\frac{\text{Peak TFLOPS} \times 10^3}{\text{HBM BW (GB/s)}}`$ (FLOPs / HBM byte). Any GEMM with Arithmetic Intensity (AI) above the ridge point is **Compute-Bound**; below is **Memory-Bandwidth-Bound**.

| Target | Arch | SMs/CUs | HBM BW | FP16 Peak (Ridge) | BF16 Peak (Ridge) | FP8 Peak (Ridge) | Interconnect |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| **NVIDIA A100** | `sm_80` | 108 | 2,039 GB/s | 312.0 TF (`153.0`) | 312.0 TF (`153.0`) | Upcast (`153.0`) | 600 GB/s NVLink 3 |
| **NVIDIA H100** | `sm_90a` | 132 | 3,350 GB/s | 989.5 TF (`295.4`) | 989.5 TF (`295.4`) | 1979.0 TF (`590.7`) | 900 GB/s NVLink 4 |
| **NVIDIA H200** | `sm_90a` | 132 | 4,800 GB/s | 989.5 TF (`206.1`) | 989.5 TF (`206.1`) | 1979.0 TF (`412.3`) | 900 GB/s NVLink 4 |
| **NVIDIA B200** | `sm_100a` | 148 | 8,000 GB/s | 2250.0 TF (`281.3`) | 2250.0 TF (`281.3`) | 4500.0 TF (`562.5`) | 1800 GB/s NVLink 5 |
| **AMD CDNA1** | `gfx908` | 120 | 1,228 GB/s | 184.6 TF (`150.3`) | **92.3 TF (`75.2`)** | Upcast (`150.3`) | 276 GB/s xGMI/PCIe |
| **AMD CDNA2** | `gfx90a` | 110/GCD | 1,638 GB/s | 191.5 TF (`116.9`) | 191.5 TF (`116.9`) | Upcast (`116.9`) | 400 GB/s xGMI |
| **AMD CDNA3** | `gfx942` | 304 (8 XCD) | 5,300 GB/s | 1307.0 TF (`246.6`) | 1307.0 TF (`246.6`) | 2614.0 TF (`493.2`) | 896 GB/s xGMI |

---

## 2. Single-GPU GEMM Projections (`4096 × 4096 × 4096`, Fused `BiasGELU` — Analytical Model — Not Hardware Measurements)

Computed by the analytical cost model via `atlas.compile_gemm(4096, 4096, 4096, epilogue="bias_gelu", autotune=True)` *(not measured on physical GPUs)*:

| Target | FP16 TFLOPS (Latency) | BF16 TFLOPS (Latency) | FP8 E4M3 TFLOPS (Latency) | Autotuned FP16 Tile & Stages | SMEM / TMEM | AI (FP16) |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| **A100 (`sm_80`)** | 259.5 TF (`529.6 us`) | 259.5 TF (`529.6 us`) | 208.4 TF (`659.5 us`) | `64×128×64`, `s=4` | 98,304 B / 0 B | 1,305.5 |
| **H100 (`sm_90a`)** | 842.8 TF (`163.1 us`) | 842.8 TF (`163.1 us`) | 1,677.3 TF (`81.9 us`) | `128×256×32`, `s=4` | 98,560 B / 0 B | 1,532.1 |
| **H200 (`sm_90a`)** | 846.1 TF (`162.4 us`) | 846.1 TF (`162.4 us`) | 1,686.4 TF (`81.5 us`) | `128×256×32`, `s=4` | 98,560 B / 0 B | 1,532.1 |
| **B200 (`sm_100a`)** | 2,042.2 TF (`67.3 us`) | 2,042.2 TF (`67.3 us`) | 4,064.1 TF (`33.8 us`) | `128×128×64`, `s=4` | 131,328 B / 65,536 B | 1,619.0 |
| **CDNA1 (`gfx908`)** | 138.5 TF (`992.3 us`) | **69.6 TF (`1973.8 us`)** | 111.4 TF (`1234.1 us`) | `128×128×16`, `s=3` | 24,576 B / 0 B | 1,354.0 |
| **CDNA2 (`gfx90a`)** | 161.7 TF (`850.2 us`) | 161.7 TF (`850.2 us`) | 129.9 TF (`1057.8 us`) | `64×128×16`, `s=3` | 18,432 B / 0 B | 1,305.5 |
| **CDNA3 (`gfx942`)** | 1,107.3 TF (`124.1 us`) | 1,107.3 TF (`124.1 us`) | 2,200.1 TF (`62.5 us`) | `64×128×16`, `s=3` | 18,432 B / 0 B | 1,542.5 |

### Key Modeled Architectural Observations
- **CDNA1 BF16 Half-Rate Bottleneck**: Because `gfx908` BF16 MFMA operates at `k=4` (`v_mfma_f32_16x16x4bf16`), modeled BF16 throughput drops cleanly by 2× vs FP16 (`69.6` vs `138.5 TFLOPS` estimated).
- **Non-Native FP8 Upcast Penalty**: On A100, CDNA1, and CDNA2, modeled FP8 trails FP16 by ~20% due to software upcast staging in SMEM/LDS; on H100, H200, B200, and CDNA3, native FP8 doubles modeled throughput.
- **H100 vs H200 Divergence**: At 4096³ (compute-bound, AI `1532 >> 295`), modeled H100 and H200 throughput is nearly identical (`842.8` vs `846.1 TFLOPS` estimated); H200's 1.43× HBM3e advantage manifests in the model on skinny/small-batch GEMMs below AI ~295.

---

## 3. 8-GPU Scale-Out Projections (`4096 × 4096 × 16384`, FP16 & FP8 — Analytical Model — Not Hardware Measurements)

Comparing modeled serialized `row_parallel` (AllReduce after compute) vs. Flux-style `fused_gemm_rs` (tile-overlapped ReduceScatter) *(analytical model estimates, not measured on physical multi-GPU hardware)*:

| Target (8 GPUs) | FP16 `row_parallel` | FP16 `fused_gemm_rs` (Flux) | Flux Speedup | FP8 `fused_gemm_rs` | Comm Time (`row_parallel`) |
| :--- | ---: | ---: | :-: | ---: | ---: |
| **8× A100** | 1,513.2 TF | **1,979.8 TF** (`277.7 us`) | 1.31× | 1,604.4 TF | 97.9 us |
| **8× H100** | 3,735.1 TF | **6,101.8 TF** (`90.1 us`) | 1.63× | 11,100.0 TF | 65.2 us |
| **8× H200** | 3,746.4 TF | **6,132.0 TF** (`89.7 us`) | 1.64× | 11,177.5 TF | 65.2 us |
| **8× B200** | 8,274.4 TF | **14,507.1 TF** (`37.9 us`) | **1.75×** | **25,987.6 TF** | 32.6 us |
| **8× CDNA1** | 773.6 TF | **1,048.1 TF** (`524.5 us`) | 1.35× | 851.8 TF | 212.8 us |
| **8× CDNA2** | 959.0 TF | **1,236.0 TF** (`444.8 us`) | 1.29× | 1,002.1 TF | 146.8 us |
| **8× CDNA3** | 4,294.8 TF | **7,780.0 TF** (`70.7 us`) | **1.81×** | **13,514.3 TF** | 65.5 us |

---

## 4. Hardware Profiling Workflows (`benchmarks/hardware_metrics/`)
- **NVIDIA Nsight Compute (`collect_ncu.sh`)**: Captures `sm__pipe_tensor_cycles_active`, `dram__throughput`, and `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`.
- **AMD ROCProfiler (`collect_rocprof.sh`)**: Captures `SQ_INSTS_MFMA`, `SQ_LDS_BANK_CONFLICT`, `TCC_HIT`, `TCC_MISS`, `FETCH_SIZE`, `WRITE_SIZE` via `rocprofv3`.
- **Roofline Visualizer (`roofline_plotter.py`)**: Renders ASCII tables universally and exports PNG bar/roofline plots when `matplotlib` is installed.
