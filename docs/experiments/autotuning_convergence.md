# Autotuning Search, Persistent Caching & Numerical Validation

> **Hardware Verification Notice**: Autotuning search, profiling, and hardware counter collection in this repository are currently driven by `AnalyticalRooflineModel` (**`ESTIMATED_MODEL`**). Neither `profile_gemm_candidate()` nor `collect_hardware_counters()` executes kernels on physical GPUs or collects real CUPTI/ROCProfiler hardware telemetry yet.

## 1. Target-Aware Search Space (`autotuning/search/search_space.h`)

`SearchSpace::generate_for_gemm(spec, target)` generates discrete `TuningConfig` candidates tailored to each vendor's on-chip constraints:

| Vendor / Target | `block_tile_m` | `block_tile_n` | `block_tile_k` | `pipeline_stages` | `num_warps` | `split_k` | Arch Flags |
| :--- | :--- | :--- | :--- | :--- | :-: | :--- | :--- |
| **A100 (`sm_80`)** | `{64, 128}` | `{128, 256}` | `{32, 64}` | `{2, 3, 4}` | 8 (256 thr) | `{1, 2}` | `swizzle=3`, `cluster=1` |
| **H100 (`sm_90a`)** | `{64, 128}` | `{128, 256}` | `{32, 64}` / `{64, 128}` (FP8) | `{2, 3, 4}` | 12 (384 thr) | `{1, 2}` | `warp_spec=true`, `cluster=2×1` |
| **H200 (`sm_90a`)** | `{64, 128}` | `{128, 256}` | `{32, 64}` / `{64, 128}` (FP8) | `{3, 4, 5}` | 12 (384 thr) | `{1, 2}` | `warp_spec=true`, `cluster=2×1` |
| **B200 (`sm_100a`)** | `{64, 128}` | `{128, 256}` | `{32, 64}` / `{64, 128}` (FP8) | `{3, 4, 5}` | 8 (256 thr) | `{1, 2}` | `use_tmem=true`, `cluster=2×1` |
| **CDNA1/CDNA2** | `{64, 128}` | `{64, 128}` | `{16, 32}` | `{2, 3}` | 4 (256 thr) | `{1, 2}` | `lds_direct` (CDNA2 only) |
| **CDNA3 (`gfx942`)** | `{64, 128, 256}` | `{64, 128}` | `{16, 32}` / `{32, 64}` (FP8) | `{2, 3}` | 4 (256 thr) | `{1, 2}` | `lds_direct=true`, `xcd_swizzle=true` |

---

## 2. Search Algorithms (`autotuning/search/`)

### Pruned Grid Search (`grid_search.cpp`)
- Evaluates every candidate through `CostModel::evaluate_gemm()`.
- Immediately prunes candidates where `breakdown.feasible == false` (SMEM/LDS overflow, TMEM overflow, register overflow) and tracks exact `pruned_count` vs `evaluated_count`.
- Guarantees the global optimum within `SearchSpace` in sub-millisecond host time when using `AnalyticalRooflineModel`.

### Evolutionary Search (`evolutionary_search.cpp`)
- Designed for larger/unbounded search spaces (e.g., when combined with live hardware measurement or extended tile/cluster dimensions).
- Seeded deterministic `std::mt19937_64` RNG with:
  - Initial random population of size `population_size` (default 16)
  - Elitism retaining top `max(2, population_size / 4)` schedules per generation
  - Uniform parameter crossover across `(block_tile_n, block_tile_k, pipeline_stages, split_k)`
  - 5-way bounded mutation over `(block_tile_m, block_tile_n, block_tile_k, pipeline_stages, split_k)` across `generations` (default 15).

---

## 3. Modeled Profiling, Hardware Counter Estimators & Tuning Database (`autotuning/measurement/`)

*Note: Both `profile_gemm_candidate()` and `collect_hardware_counters()` currently evaluate candidates through `AnalyticalRooflineModel` on the host CPU (`ESTIMATED_MODEL`) rather than executing kernels on physical GPUs or querying live CUPTI/ROCProfiler counters.*

- **`profile_gemm_candidate()`** (`profiler_runner.cpp`): Evaluates `AnalyticalRooflineModel` with deterministic synthetic jitter across `measure_iters` samples and reports modeled `median_us`, `p95_us`, `achieved_tflops`, and `effective_bandwidth_gbps` *(not measured on physical GPU timers)*.
- **`collect_hardware_counters()`** (`hardware_counters.cpp`): Produces a modeled `HardwareCounterSnapshot` tagged `"CUPTI"` (NVIDIA) or `"ROCProfiler"` (AMD) with estimated `tensor_core_util_pct`, `hbm_bw_util_pct`, `l2_hit_rate_pct`, `achieved_occupancy_pct`, and `smem_bank_conflicts_per_req` derived from `AnalyticalRooflineModel` *(not real CUPTI/ROCProfiler hardware counter readings)*.
- **`TuningDatabase`** (`tuning_database.cpp`): Persists tuned schedules in a portable TSV format keyed by:
  ```text
  <device_name>|<arch_name>|<M>x<N>x<K>|<dtype>|<epilogue>|w<world_size>
  ```
  Verified for full save/reload roundtrip fidelity in `tests/backends/test_hip_codegen.cpp`.

---

## 4. CPU FP64 Reference & Numerical Verification (`autotuning/validation/`)

- **`compute_reference_gemm()`** (`reference_runner.cpp`): Computes exact `double`-precision accumulation $`D_{ij} = \text{Epilogue}\bigl(\alpha \sum_k A_{ik} B_{kj} + \beta C_{ij}\bigr)`$ supporting `None`, `Bias`, `BiasReLU`, `BiasGELU`, and `ResidualAdd`.
- **`check_numerical_accuracy()`** (`numerical_checker.cpp`): Checks every element for `std::isfinite` (rejecting NaN/Inf immediately), computes `max_abs_error`, `max_rel_error`, and `cosine_similarity`, and applies dtype-calibrated default tolerances when `atol`/`rtol` are omitted:

| `ScalarType` | Default `atol` | Default `rtol` | Pass Condition |
| :--- | ---: | ---: | :--- |
| `kFP32` | `1e-4` | `1e-4` | `|a - e| <= atol + rtol * |e|` for all elements + finite |
| `kFP16` | `1e-2` | `1e-2` | Same |
| `kBF16` | `2e-2` | `2e-2` | Same |
| `kFP8E4M3` / `kFP8E5M2` | `5e-2` | `5e-2` | Same |
