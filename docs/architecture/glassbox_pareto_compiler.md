# Glass-Box Pareto Compiler Architecture Specification

> **Hardware Verification Notice**: This specification defines the provenance and Pareto-selection architecture. Currently, all performance numbers in the repository are **`ESTIMATED_MODEL`** analytical projections (including the illustrative Decision Card example in Section 6.2); physical GPU measurement (`MEASURED_HW`) and real-hardware execution of the 7-target kernel library have **not yet been verified**.

## 1. Purpose & Design Philosophy
Most GPU compilers and autotuners behave as **black boxes** optimizing a single scalar metric (latency) while hiding numerical approximations, non-deterministic reduction orders, and model assumptions.

**ATLAS Glass-Box** turns GEMM compilation into an **auditable, multi-objective decision pipeline**:
1. **Transparent Optimization Audit**: Records every automatic optimization applied across IR, compiler, and backend passes, including before/after metrics and rationale.
2. **Explicit Verification Classification**: Separates mathematically proven static transformations from optimizations that require numerical accuracy checks or real hardware counter validation.
3. **Honest Benchmark Provenance**: Strictly tags every performance figure as either `ESTIMATED_MODEL` (Roofline/analytical) or `MEASURED_HW` (device timer / CUPTI / ROCProfiler).
4. **User-Controlled Pareto Trade-Off Selection**: Reduces thousands of feasible schedules into a concise **Pareto Frontier (3–5 non-dominated candidates)** selectable either interactively by engineers or automatically via declarative `SelectionPolicy` constraints in CI/production.

---

## 2. Three-Tier Verification & Provenance Model

Every optimization entry and performance metric carries explicit trust metadata:

| Tier / Tag | Meaning | Examples in ATLAS | User Action Required |
| :--- | :--- | :--- | :--- |
| `PROVEN_STATIC` | Legality/benefit statically verified by compiler analysis | Parallel M/N loop tiling, XOR swizzling (`bank_conflict_analysis`: 8-way → 1-way), SMEM/LDS/TMEM capacity checks, 128-bit alignment vectorization | None (safe by construction) |
| `NEEDS_NUMERICAL_VERIFY` | Valid transformation that alters floating-point rounding, precision, or reduction order | Split-K / Stream-K non-deterministic partial sums, FP8 E4M3/E5M2 quantization, A100/CDNA1/CDNA2 FP8→FP16 upcast, `tanhf` GELU approximation, in-place buffer reuse | Run `reference_runner` + `numerical_checker` against `(atol, rtol)` |
| `NEEDS_HW_BENCHMARK` | Performance depends on microarchitectural runtime behavior not fully visible at IR level | Analytical Roofline TFLOPS, Flux collective overlap ratio, assumed L2/LLC/8-XCD hit rate, post-PTXAS/LLVM register spill absence | Measure via `profiler_runner` + `ncu` / `rocprofv3` to promote to `MEASURED_HW` |

### Performance Provenance Tag (`MetricSource`)
- `ESTIMATED_MODEL`: Computed by `AnalyticalRooflineModel` or `LearnedCostModel`.
- `MEASURED_HW`: Collected on physical GPU via CUDA/HIP events + CUPTI / ROCProfiler counters.
- `CACHED_HW`: Loaded from `TuningDatabase` with matching `(device_uuid, driver_version, arch, shape, dtype)`.

---

## 3. High-Level Pipeline Architecture

```mermaid
flowchart TD
    A["Python DSL (@atlas.kernel) + GemmSpec"] --> B["Middle-End PassManager + AuditHook"]
    B --> C["VerificationTracker (Tag PROVEN_STATIC / NEEDS_NUMERICAL_VERIFY)"]
    C --> D["Candidate Generation (SearchSpace + KernelLibrary)"]
    D --> E["Multi-Objective Evaluator (Roofline / HW Profiler / Numerical Checker)"]
    E --> F["ParetoFrontierExtractor (Non-Dominated Sort -> 3~5 Archetypes)"]
    F --> G{"Selection Mode"}
    G -->|"Interactive / Audit"| H["Decision Card (CLI Table / JSON Receipt / HTML Report)"]
    G -->|"CI / Production"| I["PolicyEvaluator (SelectionPolicy Constraints)"]
    H --> J["Selected GEMM Kernel + CompilationReceipt"]
    I --> J
```

---

## 4. Core C++17 Data Schemas (Zero Mandatory External Dependencies)

Proposed module location: `transparency/` (linked cleanly between `atlas_autotuning` and `atlas_bridge`, preserving an acyclic CMake DAG).

### 4.1 Audit & Verification Types (`transparency/audit_log.h`)
```cpp
namespace atlas::transparency {

enum class VerificationTier : uint8_t {
    kProvenStatic = 0,
    kNeedsNumericalVerify = 1,
    kNeedsHwBenchmark = 2,
};

enum class VerificationStatus : uint8_t {
    kVerified = 0,
    kUnverified = 1,
    kFailed = 2,
};

enum class MetricSource : uint8_t {
    kEstimatedModel = 0,
    kMeasuredHw = 1,
    kCachedHw = 2,
};

// Records one automatic compiler optimization decision with before/after evidence.
struct OptimizationAuditEntry {
    std::string pass_name;
    std::string summary;
    std::string before_metric;
    std::string after_metric;
    VerificationTier tier = VerificationTier::kProvenStatic;
    VerificationStatus status = VerificationStatus::kVerified;
    std::string risk_note;
};

// Actionable item telling the user exactly what still requires numerical or hardware validation.
struct VerificationChecklistItem {
    std::string id;
    std::string category; // "numerical", "determinism", "hw_counter", "register_spill"
    VerificationTier tier;
    VerificationStatus status;
    std::string recommendation;
};

} // namespace atlas::transparency
```

### 4.2 Multi-Objective Candidate & Pareto Selection (`transparency/pareto_selector.h`)
```cpp
namespace atlas::transparency {

// Complete transparent trade-off profile for one feasible GEMM kernel candidate.
struct CandidateTradeoffProfile {
    std::string candidate_id;
    std::string archetype_tag; // "Fastest", "Deterministic-Safe", "Low-Workspace", "Max-Accuracy", "Best-ScaleOut"
    std::string kernel_name;
    std::string target_device;
    std::string arch_name;
    std::string scheduler_name;
    std::string sharding_name;
    uint32_t block_m = 0, block_n = 0, block_k = 0, stages = 0, split_k = 1;

    // Performance & provenance.
    double total_us = 0.0;
    double compute_us = 0.0;
    double memory_us = 0.0;
    double comm_us = 0.0;
    double achieved_tflops = 0.0;
    MetricSource perf_source = MetricSource::kEstimatedModel;

    // Resource & compile trade-offs.
    size_t shared_mem_bytes = 0;
    size_t tmem_bytes = 0;
    size_t workspace_bytes = 0;
    double compile_time_ms = 0.0;

    // Numerical & determinism trade-offs.
    bool bitwise_deterministic = true;
    double max_rel_error = 0.0;
    double cosine_similarity = 1.0;
    VerificationStatus numerical_status = VerificationStatus::kUnverified;
    VerificationStatus hw_status = VerificationStatus::kUnverified;

    std::vector<OptimizationAuditEntry> audit_entries;
    std::vector<VerificationChecklistItem> pending_checks;
};

// Declarative policy enabling automated selection in CI/production without manual prompts.
struct SelectionPolicy {
    std::string primary_objective = "fastest"; // "fastest", "low_workspace", "max_accuracy", "balanced"
    bool require_deterministic = false;
    bool require_numerical_verified = false;
    bool require_hw_measured = false;
    double max_allowed_rel_error = 1e-2;
    size_t max_workspace_bytes = 64ull * 1024ull * 1024ull;
    double max_compile_time_ms = 5000.0;
};

} // namespace atlas::transparency
```

---

## 5. Pareto Frontier Algorithm & Candidate Pruning

To avoid **decision fatigue**, ATLAS never dumps all 16,896 candidates to the user:
1. **Feasibility Filter**: Prunes candidates violating hardware SMEM/LDS/TMEM/register limits and records pruning counts with explicit reasons (e.g., *"Pruned 18 configs: exceeded 64 KB LDS on CDNA1/2/3"*).
2. **4D Non-Dominated Sorting**: A candidate $``A``$` dominates `$``B``$` iff `$``A``$ is at least as good on all objectives and strictly better on at least one:
   - Minimize `total_us` (latency)
   - Minimize `workspace_bytes` (extra HBM memory)
   - Minimize `numerical_risk_rank` (`0 = deterministic FP32/FP16`, `1 = non-deterministic Stream-K/Split-K`, `2 = quantized FP8 / fast-math`)
   - Minimize `compile_time_ms` (pre-built library vs JIT autotune)
3. **Archetype Labeling**: From the Pareto frontier, ATLAS selects up to **5 canonical representatives**:
   - **`Fastest`**: Minimum `total_us` (e.g., B200 `tcgen05` + Stream-K + Flux `fused_gemm_rs`).
   - **`Deterministic-Safe`**: Fastest candidate with `bitwise_deterministic == true` (Data-Parallel / Persistent without K-split atomics).
   - **`Low-Workspace`**: Fastest candidate with `workspace_bytes == 0`.
   - **`Max-Accuracy`**: Lowest `max_rel_error` (e.g., exact `erff` GELU, no FP8 downcasting).
   - **`Fast-Compile`**: Fastest pre-instantiated match from `generated/` `KernelLibrary`.

---

## 6. User-Facing Experience (Python DSL & CLI Decision Card)

### 6.1 Python DSL Interface
```python
policy = atlas.SelectionPolicy(
    primary_objective="fastest",
    require_deterministic=True,
    max_allowed_rel_error=1e-2,
    max_workspace_bytes=16 * 1024 * 1024,
)

# Inspect full transparent Pareto frontier and audit report.
report = gemm_bias_gelu.analyze(A, B, bias, target="b200", world_size=8)
print(report.summary_table())          # 3-5 Pareto candidates with provenance tags
print(report.optimization_audit())     # Pass-by-pass proven vs unverified log
print(report.verification_checklist()) # Exact items requiring numerical or HW check

# Choose interactively by candidate ID or automatically via Policy.
artifact = report.select(candidate_id="pareto_1_deterministic")
# or: artifact = report.select_by_policy(policy)
```

### 6.2 Example Transparent Decision Card Output (Illustrative `ESTIMATED_MODEL` Example)
*Note: The TFLOPS and latency figures below are illustrative analytical model outputs (`Source: MODEL`), not measured on physical B200 hardware.*
```text
ATLAS Glass-Box Decision Card | Target: NVIDIA_B200_SXM (sm_100a) | GEMM 4096x4096x4096 FP16 + BiasGELU
========================================================================================================
ID   Archetype            Tile/Sched            TFLOPS  Lat(us)  Workspace  Determ  NumCheck    Source
--------------------------------------------------------------------------------------------------------
[1]  Fastest              128x256x64 Stream-K   2085.5     65.9    4.7 MB   NO      UNVERIFIED  MODEL
[2]  Deterministic-Safe   128x256x64 Persist    1980.2     69.4    0.0 MB   YES     PASS(2e-4)  MODEL
[3]  Fast-Compile (Lib)   128x128x64 Persist    1912.4     71.9    0.0 MB   YES     PASS(2e-4)  MODEL

Automatic Optimizations Applied:
  [PROVEN_STATIC]          swizzling           : Bank conflicts 8-way -> 1-way (Swizzle<3,3,3>)
  [PROVEN_STATIC]          storage_rewrite     : Shared memory packed to 229,376 B (fits 232,448 B)
  [PROVEN_STATIC]          tmem_allocation     : Offloaded 128 KB FP32 accumulators to Blackwell TMEM
  [NEEDS_NUMERICAL_VERIFY] epilogue_fusion     : Fast-math tanhf GELU fused into store epilogue
  [NEEDS_NUMERICAL_VERIFY] stream_k_scheduler  : Non-deterministic K-slice fixup (Candidate [1] only)
  [NEEDS_HW_BENCHMARK]     roofline_model      : TFLOPS estimated analytically; run --verify-hw for NCU
```

---

## 7. Compilation Receipt (JSON Schema v1)
Every compilation can emit a deterministic `compilation_receipt.json` artifact for auditability and regression tracking:
- `schema_version`: `"1.0"`
- `target`: `{device, arch, vendor, compute_units, hbm_bw_gbps, interconnect_gbps}`
- `problem`: `{m, n, k, dtype, layout, epilogue, sharding, world_size}`
- `selected_candidate_id` and `selection_policy`
- `pareto_candidates[]`: full `CandidateTradeoffProfile` array
- `pruning_summary`: `{total_considered, pruned_smem, pruned_regs, pruned_tmem, feasible}`
- `verification_summary`: `{proven_static_count, needs_numerical_count, needs_hw_count, all_policy_gates_passed}`

---

## 8. CMake Dependency Architecture (Clean DAG)
```text
atlas_ir
  └── atlas_compiler
        └── atlas_backends
              └── atlas_autotuning (+ atlas_runtime)
                    └── atlas_transparency (+ atlas_kernel_library)
                          └── atlas_bridge / atlas_pybind_bridge
```
- **Zero circular dependencies**: `atlas_transparency` sits cleanly above `atlas_autotuning` and `atlas_kernel_library`.
- **Zero hot-path overhead**: `AuditLog` is opt-in via `CompileContext::audit_enabled`; cached kernel dispatches skip report generation.

---

## 9. Phased Implementation Roadmap
1. **Phase 1 — Audit & Verification Hooks**: Add `transparency/audit_log.{h,cpp}` and instrument `PassManager`, `swizzling`, `storage_rewrite`, `tile_scheduler`, and vendor lowering passes to emit `OptimizationAuditEntry` records.
2. **Phase 2 — Multi-Objective Evaluator & Pareto Extractor**: Implement `transparency/pareto_selector.{h,cpp}` combining `AnalyticalRooflineModel`, `KernelLibrary`, `compute_reference_gemm`, and `check_numerical_accuracy` into 4D non-dominated sorting + `SelectionPolicy`.
3. **Phase 3 — Receipt Emitter & Python DSL**: Expose `atlas_analyze_gemm_pareto_json` through `pybind_bridge.cpp`, add `report.summary_table()` / `report.select()` / `report.select_by_policy()` in `frontend/dsl/`, and generate JSON/HTML Decision Cards.
4. **Phase 4 — Hardware Ground-Truth Loop**: Connect `profiler_runner` + `collect_ncu.sh` / `collect_rocprof.sh` outputs back into `TuningDatabase` to automatically promote candidates from `ESTIMATED_MODEL` to `MEASURED_HW` and surface model-vs-hardware delta alerts.
