# ADR 003: Glass-Box Audit Trail and User-Driven Pareto Selection

## Status
Proposed (Design Specification)

## Context
Traditional GPU compilers select a single kernel by minimizing predicted or measured latency alone. In production GEMM workloads across A100/H100/H200/B200 and CDNA1/2/3, users regularly face competing priorities:
- Bitwise determinism vs. Stream-K / Split-K wave-efficiency gains.
- FP8 throughput vs. FP16/BF16 numerical safety margins.
- Zero extra workspace memory vs. reduction fixup buffers.
- Analytical Roofline predictions vs. physical hardware measurements.

## Decision
1. Introduce a dedicated `transparency/` layer (`atlas_transparency`) above `atlas_autotuning` and `atlas_kernel_library`.
2. Require every automatic pass to classify its transformation under one of three explicit tiers: `PROVEN_STATIC`, `NEEDS_NUMERICAL_VERIFY`, or `NEEDS_HW_BENCHMARK`.
3. Tag every benchmark metric with an explicit `MetricSource` (`ESTIMATED_MODEL`, `MEASURED_HW`, `CACHED_HW`) so analytical projections are never confused with physical GPU telemetry.
4. Expose a 3–5 candidate Pareto Frontier for human trade-off inspection alongside a deterministic `SelectionPolicy` API for automated CI/production execution.

## Consequences
- **Positive**: Eliminates silent numerical regressions, clarifies performance cliffs, and differentiates ATLAS from black-box compilers.
- **Positive**: Zero impact on steady-state dispatch latency because audit receipts are only materialized on cache miss or explicit `analyze()` / `--explain` calls.
- **Trade-off**: Compiler passes must emit concise structured audit entries when `audit_enabled` is true.
