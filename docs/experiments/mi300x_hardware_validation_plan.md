# AMD Instinct MI300X (`gfx942` / CDNA3) Hardware Validation Plan

## 1. Objective & Scope

All CDNA3 (`gfx942`) GEMM performance numbers and kernel configurations currently documented in ATLAS-GlassBox are **Analytical Model — Not Hardware Measurements** outputs, and the generated CDNA3 kernel configurations (`generated/amd/cdna3_gfx942/`) have not yet been compiled or executed on physical AMD GPU hardware.

This document defines a **5-hour (300-minute) reproducible hardware validation plan** targeting an **AMD Instinct MI300X (`gfx942`)** instance (e.g., via AMD Developer Cloud / AMD Developer Credits) to:
1. Verify end-to-end HIP/ROCDL kernel compilation and execution on physical `gfx942` silicon.
2. Validate numerical accuracy across FP16, BF16, and native FP8 (`16x16x32` MFMA) GEMM shapes and fused epilogues against FP64 CPU and rocBLAS references.
3. Measure actual hardware counters (`rocprofv3`) and replace analytical assumptions with ground-truth telemetry (`MEASURED_HW`).
4. Quantify the delta between `AnalyticalRooflineModel` predictions and physical MI300X measurements and produce a reproducible validation report.

---

## 2. Execution Schedule & Deliverables Overview (Total: 300 Minutes / 5 Hours)

| Stage | Experiment | Allocated Time | Primary Deliverable |
| :-: | :--- | :-: | :--- |
| **1** | **ROCm Environment & Device Verification** | 30 min | Environment & hardware topology snapshot (`env_report.txt`) |
| **2** | **HIP Kernel Compilation & Execution** | 60 min | `hipcc` / HIPRTC compilation & launch logs (`compile_exec_log.txt`) |
| **3** | **GEMM Numerical Validation** | 90 min | Numerical error analysis report (`numerical_validation.csv` / `.md`) |
| **4** | **ROCProfiler Hardware Counter Measurement** | 60 min | `rocprofv3` hardware counter & roofline comparison (`rocprof_reports/`) |
| **5** | **Repeated Runs & Reproducible Report** | 60 min | Reproducible validation package, updated `TuningDatabase`, and final report |

---

## 3. Detailed Stage-by-Stage Procedure

### Stage 1 — ROCm Environment & Device Verification (30 min)
**Goal**: Confirm the ROCm software stack, compiler toolchain, profiler availability, and MI300X (`gfx942`) hardware topology before building or running kernels.

- **Checks & Commands**:
  - Verify ROCm driver, runtime, and device visibility: `rocm-smi`, `rocminfo` (confirming `gfx942`, 304 CUs across 8 XCDs, 192 GB HBM3, 64 KB LDS per CU).
  - Verify toolchain and profiler versions: `hipcc --version`, `hipconfig --full`, `rocprofv3 --version`, `cmake --version`, `python3 --version`.
  - Build ATLAS-GlassBox host libraries and run the existing C++ unit test suite (`ctest`) and Python integration tests on the target host to establish a clean baseline.
- **Deliverable**:
  - **Environment Information (`env_report.txt`)**: Complete record of OS/kernel, ROCm version, `hipcc`/LLVM version, `rocprofv3` version, MI300X PCIe/XCD topology, power/clock state, and host test baseline status.

---

### Stage 2 — HIP Kernel Compilation & Execution (60 min)
**Goal**: Verify that ATLAS-emitted HIP/ROCDL GEMM kernels and representative CDNA3 configurations compile cleanly for `gfx942` and launch without runtime faults (memory access errors, illegal instructions, or LDS/register limit violations).

- **Scope of Kernels**:
  - Compiler-emitted HIP kernels (`backends/amd/codegen/hip_codegen.cpp`) and representative slices from `generated/amd/cdna3_gfx942/` covering:
    - **FP16 & BF16** (`16x16x16` MFMA), **native FP8 E4M3/E5M2** (`16x16x32` MFMA).
    - **Direct Global-to-LDS** (`__builtin_amdgcn_raw_buffer_load_lds`) and **3-bit XOR LDS swizzling**.
    - **8-XCD workgroup swizzle** (`xcd_id = linear_wg % 8`) and `__builtin_amdgcn_sched_group_barrier` scheduling.
    - Tile sizes (`64×128×16`, `128×128×32`, `128×128×64` for FP8) and epilogues (`None`, `Bias`, `BiasGELU`).
- **Checks & Commands**:
  - Compile with `hipcc --offload-arch=gfx942 -O3` (and test dynamic `libhiprtc.so` loading via `hiprtc_compiler.cpp`), inspecting `amdhsa` VGPR/AGPR/SGPR usage, register spill counts (`scratch_size`), and LDS bytes per workgroup.
  - Execute smoke launches across small (`256³`), medium (`1024³`), and large (`4096³`) GEMMs with `hipDeviceSynchronize()` and explicit `hipGetLastError()` checking.
  - Document any syntax, intrinsic, or register-allocation fixes required on real `hipcc`/ROCm toolchains.
- **Deliverable**:
  - **Compilation & Execution Logs (`compile_exec_log.txt`)**: Per-kernel pass/fail matrix, `hipcc` compiler diagnostics, VGPR/AGPR/LDS/scratch-spill summaries, and runtime launch status.

---

### Stage 3 — GEMM Numerical Validation (90 min)
**Goal**: Verify numerical correctness of physical MI300X GEMM outputs across data types, matrix shapes, and reduction strategies.

- **Test Matrix**:
  - **Dtypes**: `FP16`, `BF16`, `FP8 E4M3`, `FP8 E5M2` (with FP32 accumulation).
  - **Shapes**: Aligned square (`512³`, `1024³`, `4096³`), rectangular / LLM-like projections (`4096×4096×14336`, `128×4096×4096`), and non-tile-multiple edge cases (e.g., `1000×1024×768`).
  - **Epilogues & Schedulers**: `None`, `Bias`, `BiasReLU`, `BiasGELU`, `ResidualAdd`; Data-Parallel vs. Split-K / Stream-K non-deterministic reduction paths.
- **Reference Comparison**:
  - Compare GPU outputs against ATLAS CPU FP64 `compute_reference_gemm()` + `check_numerical_accuracy()` (`autotuning/validation/`) for small/medium sizes, and against `rocBLAS` / `hipBLASLt` on-device baselines for large (`4096³+`) shapes.
  - Enforce default dtype tolerances (`FP16`: `1e-2`, `BF16`: `2e-2`, `FP8`: `5e-2`), finite-value checks (zero `NaN`/`Inf`), and cosine similarity thresholds (`>= 0.999`).
- **Deliverable**:
  - **Numerical Error Analysis Report (`numerical_validation.csv` & summary table)**: Per-shape/dtype `max_abs_error`, `max_rel_error`, `cosine_similarity`, finite-check pass/fail status, and Split-K/Stream-K reduction variance notes.

---

### Stage 4 — ROCProfiler Hardware Counter Measurement (60 min)
**Goal**: Collect real MI300X hardware performance counters using `rocprofv3` and compare physical behavior against ATLAS static/analytical model assumptions.

- **Profiling Workflow**:
  - Run `benchmarks/hardware_metrics/collect_rocprof.sh` wrapping the validated MI300X GEMM benchmark harness:
    ```bash
    ./benchmarks/hardware_metrics/collect_rocprof.sh ./rocprof_reports ./build/atlas_mi300x_bench
    ```
  - Capture key CDNA3 hardware counters:
    - **Compute / MFMA utilization**: `SQ_INSTS_MFMA` and device event timing (`hipEventElapsedTime`) → measured TFLOPS.
    - **LDS bank conflicts**: `SQ_LDS_BANK_CONFLICT` (verifying that XOR-swizzled layouts eliminate bank conflicts vs. unswizzled baselines).
    - **Cache & Infinity Cache locality**: `TCC_HIT`, `TCC_MISS` (measuring real L2 / 256 MB Infinity Cache hit rates with and without 8-XCD workgroup swizzle).
    - **HBM3 memory traffic**: `FETCH_SIZE`, `WRITE_SIZE` → measured effective HBM3 bandwidth (GB/s).
- **Model-vs-Hardware Audit**:
  - Compare measured TFLOPS, latency, bank conflicts, and cache hit rates directly against `AnalyticalRooflineModel` (`docs/experiments/gemm_roofline_analysis.md`) to quantify model residuals (register spills, clock throttling, tail predication, LDS/HBM bottlenecks).
- **Deliverable**:
  - **Hardware Counter Results (`rocprof_reports/`)**: Raw `rocprofv3` CSV outputs, extracted counter summaries, and a side-by-side `Analytical Model` vs. `Measured MI300X` comparison table.

---

### Stage 5 — Repeated Runs & Reproducible Report (60 min)
**Goal**: Confirm measurement stability across repeated runs, persist measured schedules, and package everything into a reproducible artifact for the repository.

- **Stability & Calibration**:
  - Execute warmup + repeated timed runs (e.g., 20 warmup iterations + 100 timed iterations across multiple trials with L2 cache flush between runs) to report **median, p95, and variance** of kernel latency and achieved TFLOPS.
  - Record validated MI300X measurements into `TuningDatabase` tagged with `MEASURED_HW` provenance (device info, ROCm version, shape, dtype, measured latency).
  - Refit or calibrate `AnalyticalRooflineModel` / `LearnedCostModel` parameters using the collected MI300X residuals where warranted.
- **Deliverable**:
  - **Reproducible Validation Report**: Updated `docs/experiments/` report separating `Analytical Model` vs. `Measured MI300X (gfx942)` tables, exact command lines and scripts to reproduce all runs, roofline plots (`benchmarks/hardware_metrics/roofline_plotter.py`), and archived logs.
