# ATLAS-GlassBox Documentation Index

ATLAS is a self-contained C++17 / Python heterogeneous GPU GEMM compiler, multi-GPU scale-out runtime, autotuner, and generated multi-target kernel registry targeting **7 datacenter GPUs** across NVIDIA and AMD. The core compiler and IR libraries minimize mandatory third-party dependencies. GPU execution requires the corresponding vendor toolchain and runtime (ROCm/HIP or CUDA). Attention operators are intentionally excluded while maintaining full dialect, pass, and backend extensibility.

> **Hardware Verification & Provenance Notice**
> - **Datacenter Targets (`ESTIMATED_MODEL` / `OFFLINE_COMPILE`)**: All performance metrics documented for the 7 datacenter GPUs (`a100`, `h100`, `h200`, `b200`, `cdna1`, `cdna2`, `cdna3`) are analytical model estimates — **not** measured on physical datacenter GPUs (NVIDIA datacenter targets are assembly-verified offline via `nvcc 13.2 -cubin`; see [ADR 005](./design_decisions/005_nvidia_ptx_isa_compliance.md)).
> - **Rollback to `pre-sm120` Baseline for Nsight Compute (`ncu`) Verification**: To pursue hardware performance counter profiling in an **`ncu`-verifiable GPU environment**, the active codebase has been rolled back to the `pre-sm120` 7-datacenter-target baseline (`ac8a861`, restored in `ae0c25f`). The prior local workstation `rtx5070ti` (`sm_120`) implementation is no longer in the active source tree, while its historical physical silicon validation records remain archived in [ADR 006](./design_decisions/006_sm120_tma_mmasyn_workstation_validation.md) and [sample_verification_report_sm120.md](./experiments/sample_verification_report_sm120.md).
> - **Generated Kernel Registry (7 Datacenter Targets / 16,896 Configurations)**: A generated kernel registry containing 16,896 target-specific kernel configurations (`generated/`). This count does not imply that every configuration has been compiled or validated on physical hardware.

---

## 1. Repository & CMake Dependency DAG

All C++ libraries form a strict directed acyclic graph (defined in `CMakeLists.txt`):

```mermaid
flowchart LR
    IR["atlas_ir (ir/)"] --> COMP["atlas_compiler (compiler/)"]
    IR --> RT["atlas_runtime (runtime/)"]
    COMP --> BACK["atlas_backends (backends/)"]
    BACK --> AUTO["atlas_autotuning (autotuning/)"]
    RT --> AUTO
    AUTO --> BR["atlas_bridge / atlas_pybind_bridge (frontend/parser/)"]
    KLIB["atlas_kernel_library (generated/)"] --> BR
    BR --> PY["Python DSL & Benchmarks (frontend/dsl/, benchmarks/)"]
```

| CMake Target | Directory | Core Responsibility |
| :--- | :--- | :--- |
| `atlas_ir` | `ir/` | SSA IR core (`IRNode`, `Value`, `Op`, `Region`, `IRContext`, `IRBuilder`, `IRVisitor`, `print_region`), `tensor`, `affine` + CuTe `layout_algebra.h`, `gpu`, `nvidia`, `amd` dialects |
| `atlas_compiler` | `compiler/` | 12-pass GEMM middle-end (`analysis/`, `transformation/`, `optimization/`, `scheduling/` + `tile_scheduler.h`, `bufferization/`, `codegen/`) |
| `atlas_backends` | `backends/` | 7-target hardware specs (`sm_arch.h`, `gfx_arch.h`), `BackendRegistry`, NVIDIA (`nvgpu` + CUDA/PTX + NVRTC) and AMD (`amdgpu` + HIP/ROCDL + HIPRTC) lowering/codegen, disk `jit_cache` |
| `atlas_runtime` | `runtime/` | `DeviceAPI` (CUDA/HIP), 256B-aligned `CachingAllocator`, `TensorBuffer`, streams/events/graph capture, `ATLAS_BIN_V1`/ELF `BinaryLoader`, NCCL/RCCL & Flux scale-out collectives, P2P IPC |
| `atlas_autotuning` | `autotuning/` | 7-target `SearchSpace`, `AnalyticalRooflineModel`, `LearnedCostModel`, pruned Grid Search, Evolutionary Search, `TuningDatabase`, FP64 CPU `reference_runner` & `numerical_checker` |
| `atlas_kernel_library` | `generated/` | `constexpr` C++ registry indexing **16,896** statically generated GEMM kernels (**1,177,300 LOC**) across all 7 targets (`tools/kernel_library_generator.py`; *real-hardware execution not yet verified*) |
| `atlas_bridge` | `frontend/parser/` | Shared library (`libatlas_bridge.so`) exposing `atlas_compile_gemm_json` C ABI consumed by Python `frontend/dsl/kernel.py` via `ctypes` |

---

## 2. Supported GPU Targets (7 Datacenter Architectures — Theoretical Reference Specs)

*Note: SMs/CUs, HBM bandwidth, and Peak TFLOPS below are theoretical vendor hardware ceilings (max boost dense FP32-acc) used by the analytical cost model, not measured on-device ATLAS throughput. The 7 datacenter targets remain `OFFLINE_COMPILE` / `ESTIMATED_MODEL`.*

| Key | Device | Arch | Vendor | SMs/CUs | HBM BW | FP16 / BF16 / FP8 Peak (TFLOPS) | Primary Compute / Transfer ISA |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| `a100` | `NVIDIA_A100_SXM4` | `sm_80` | NVIDIA | 108 | 2039 GB/s | 312.0 / 312.0 / upcast | `cp.async` + `ldmatrix` + `mma.sync.m16n8k16` |
| `h100` | `NVIDIA_H100_SXM5` | `sm_90a` | NVIDIA | 132 | 3350 GB/s | 989.5 / 989.5 / 1979.0 | TMA 2x1 Multicast + `wgmma.mma_async` + WarpSpec |
| `h200` | `NVIDIA_H200_SXM` | `sm_90a` | NVIDIA | 132 | 4800 GB/s | 989.5 / 989.5 / 1979.0 | Deeper 4–5 stage TMA + `wgmma.mma_async` |
| `b200` | `NVIDIA_B200_SXM` | `sm_100a` | NVIDIA | 148 | 8000 GB/s | 2250.0 / 2250.0 / 4500.0 | 2-CTA `tcgen05.mma` + 256 KB/SM TMEM + TMA |
| `cdna1` | `AMD_MI100_CDNA1` | `gfx908` | AMD | 120 | 1228 GB/s | 184.6 / 92.3 / upcast | VGPR-staged LDS + `mfma` (`k=4` BF16) + `v_accvgpr_read_b32` |
| `cdna2` | `AMD_MI250X_CDNA2` | `gfx90a` | AMD | 110/GCD | 1638 GB/s | 191.5 / 191.5 / upcast | Direct Global-to-LDS + unified VGPR/AGPR + `mfma` |
| `cdna3` | `AMD_MI300X_CDNA3` | `gfx942` | AMD | 304 (8 XCD) | 5300 GB/s | 1307.0 / 1307.0 / 2614.0 | Direct LDS + 8-XCD Swizzle + native FP8 `16x16x32` MFMA |

*Archived Workstation Note: Experimental `rtx5070ti` (`sm_120`) codegen was rolled back to this `pre-sm120` 7-target baseline in favor of an `ncu`-verifiable profiling environment; archived validation records remain in [ADR 006](./design_decisions/006_sm120_tma_mmasyn_workstation_validation.md) and [sample_verification_report_sm120.md](./experiments/sample_verification_report_sm120.md).*

---

## 3. Documentation Reading Guide

### Architecture (`docs/architecture/`)
- [ir_lowering_pipeline.md](./architecture/ir_lowering_pipeline.md) — Core IR classes, 4-dialect lowering chain, all 12 middle-end passes, and real lowered B200 IR walkthrough.
- [memory_hierarchy.md](./architecture/memory_hierarchy.md) — `AddressSpace` model, `memory_footprint.cpp` equations, liveness-based SMEM/LDS offset packing, XOR bank-conflict elimination, and Blackwell TMEM.
- [multi_gpu_runtime.md](./architecture/multi_gpu_runtime.md) — Caching memory pool, binary loader, NCCL/RCCL communicators, P2P IPC, and all 7 distributed sharding + Flux overlap strategies.
- [backend_and_kernel_library.md](./architecture/backend_and_kernel_library.md) — NVIDIA/AMD codegen backends, PTX/ROCDL intrinsic mapping, EVT epilogue trees, Stream-K tile scheduler, `generated/` 16,896-kernel library, and Python-to-C++ bridge.
- [glassbox_pareto_compiler.md](./architecture/glassbox_pareto_compiler.md) — Glass-Box transparent audit trail, 3-tier verification model, and 4D Pareto Frontier user selection architecture.

### Research Notes (`docs/research_notes/`)
- [polyhedral_affine.md](./research_notes/polyhedral_affine.md) — `AffineExpr`/`AffineMap` simplification, CuTe `TensorLayout` algebra, 128-bit 32-bank conflict proof, and dependence legality analysis.
- [cost_model_formulation.md](./research_notes/cost_model_formulation.md) — Complete mathematical derivation of `AnalyticalRooflineModel`, `LearnedCostModel` Ridge solver, and model-vs-hardware gap audit.

### Design Decisions (`docs/design_decisions/`)
- [001_dialect_separation.md](./design_decisions/001_dialect_separation.md) — Why `ir/nvidia` and `ir/amd` stay isolated below `ir/gpu`.
- [002_bufferization_design.md](./design_decisions/002_bufferization_design.md) — Value-semantic Tensor → MemRef lowering, in-place reuse, and shared-memory interval aliasing.
- [003_glassbox_pareto_selection.md](./design_decisions/003_glassbox_pareto_selection.md) — Glass-Box audit log and Pareto policy selection design decision.
- [004_dependency_and_pipeline_wiring_fixes.md](./design_decisions/004_dependency_and_pipeline_wiring_fixes.md) — Independent dependency audit findings and fixes (breaking `compiler <-> backends` cycle, autotuner/IR-to-codegen schedule propagation, `Schedule` API forwarding, `BackendRegistry` & `KernelLibrary` dispatch).
- [005_nvidia_ptx_isa_compliance.md](./design_decisions/005_nvidia_ptx_isa_compliance.md) — Local `nvcc 13.2 -cubin` PTX ISA audit and fixes for Hopper `wgmma.mma_async` (`sm_90a`) and Blackwell `tcgen05` (`sm_100a`).
- [006_sm120_tma_mmasyn_workstation_validation.md](./design_decisions/006_sm120_tma_mmasyn_workstation_validation.md) — *(Archived — rolled back to `pre-sm120` in `ae0c25f` for `ncu`-verifiable profiling)* GeForce Blackwell (`sm_120`, RTX 5070 Ti) local workstation experiment (`ab785e6`): 1-CTA TMA (`SWIZZLE_64B`) + `ldmatrix` + warp `mma.sync` codegen, open-source usage scope, physical silicon FP64 numerical verification (`MEASURED_HW`), and occupancy-calibrated roofline residuals.

### Experiments & Analytical Projections (`docs/experiments/`)
- [gemm_roofline_analysis.md](./experiments/gemm_roofline_analysis.md) — Analytical roofline ridge points, **Analytical Model — Not Hardware Measurements** 7-target FP16/BF16/FP8 1-GPU vs 8-GPU scale-out projections, and NCU/rocprof profiling scripts for future hardware validation.
- [autotuning_convergence.md](./experiments/autotuning_convergence.md) — Grid Search pruning vs Evolutionary Search, analytical-model-backed profiler/counter stubs, `TuningDatabase` schema, and FP64 CPU reference numerical accuracy tolerances.
- [mi300x_hardware_validation_plan.md](./experiments/mi300x_hardware_validation_plan.md) — 5-hour reproducible hardware validation plan for **AMD Instinct MI300X (`gfx942` / CDNA3)** covering ROCm setup, HIP compilation/execution, numerical validation, `rocprofv3` hardware counters, and repeated-run reporting.
- [sample_verification_report_sm120.md](./experiments/sample_verification_report_sm120.md) — *(Archived snapshot — captured on experimental `sm_120` code prior to rollback to `pre-sm120`)* Sample one-command verification report generated by `./scripts/cloud_verify.sh` on local `RTX 5070 Ti` (`sm_120`) + `CUDA 13.2` (`HOST_VERIFIED`, `OFFLINE_COMPILE`, `MEASURED_HW` cuBLAS/ATLAS baseline, and `ESTIMATED_MODEL` roofline reference).
