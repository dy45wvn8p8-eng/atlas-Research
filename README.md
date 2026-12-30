# ATLAS-GlassBox

Self-contained **C++17 / Python** heterogeneous GPU GEMM compiler, multi-GPU scale-out runtime, autotuner, and generated multi-target kernel registry targeting **7 datacenter GPUs** across NVIDIA and AMD. The core compiler and IR libraries minimize mandatory third-party dependencies. GPU execution requires the corresponding vendor toolchain and runtime (ROCm/HIP or CUDA).

> **Hardware Verification Status (Important)**
> - **Datacenter Targets — Analytical Model (`ESTIMATED_MODEL`) & Offline Compile (`OFFLINE_COMPILE`)**: Performance figures for the 7 datacenter GPUs (`a100`, `h100`, `h200`, `b200`, `cdna1`, `cdna2`, `cdna3`) are **unverified analytical model estimates**; NVIDIA datacenter targets have been assembly-verified offline via `nvcc 13.2 -cubin` ([ADR 005](docs/design_decisions/005_nvidia_ptx_isa_compliance.md)), **not** executed on physical datacenter GPUs.
> - **Rollback to `pre-sm120` Baseline for Nsight Compute (`ncu`) Verification**: To pursue hardware performance counter profiling in an **`ncu`-verifiable GPU environment**, the active codebase has been rolled back to the `pre-sm120` 7-datacenter-target baseline (`ac8a861`). The prior local workstation `rtx5070ti` (`sm_120`) implementation has been removed from the active source tree, while its historical physical silicon validation documents remain preserved for reference in [ADR 006](docs/design_decisions/006_sm120_tma_mmasyn_workstation_validation.md) and [sample_verification_report_sm120.md](docs/experiments/sample_verification_report_sm120.md).
> - **Generated Kernel Registry Unverified on Real Hardware**: A generated kernel registry containing 16,896 target-specific kernel configurations (`generated/`). This count does not imply that every configuration has been compiled or validated on physical hardware.
> - **Currently Verified Scope**: Host-side C++17 / Python build, IR lowering & middle-end pass unit tests, static bank-conflict and memory-footprint analyses, host-side kernel registry indexing, CPU FP64 numerical reference checking, and offline code generation (`nvcc -cubin`).

---

## Supported GPU Targets (Analytical Model Reference Specs)

*Note: Peak TFLOPS values below are theoretical vendor hardware ceilings used as inputs to the analytical roofline model, not measured ATLAS kernel throughput.*

| Target | Device | Arch | Vendor | Peak FP16 / BF16 / FP8 (TFLOPS) | Primary Compute / Transfer ISA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `a100` | NVIDIA A100 SXM4 | `sm_80` | NVIDIA | 312.0 / 312.0 / upcast | `cp.async` + `ldmatrix` + `mma.sync.m16n8k16` |
| `h100` | NVIDIA H100 SXM5 | `sm_90a` | NVIDIA | 989.5 / 989.5 / 1979.0 | TMA Multicast + `wgmma.mma_async` + WarpSpec |
| `h200` | NVIDIA H200 SXM | `sm_90a` | NVIDIA | 989.5 / 989.5 / 1979.0 | Deep-stage TMA + `wgmma.mma_async` |
| `b200` | NVIDIA B200 SXM | `sm_100a` | NVIDIA | 2250.0 / 2250.0 / 4500.0 | 2-CTA `tcgen05.mma` + 256 KB/SM TMEM + TMA |
| `cdna1` | AMD MI100 | `gfx908` | AMD | 184.6 / 92.3 / upcast | VGPR-staged LDS + `mfma` (`k=4` BF16) + `v_accvgpr_read_b32` |
| `cdna2` | AMD MI250X | `gfx90a` | AMD | 191.5 / 191.5 / upcast | Direct Global-to-LDS + unified VGPR/AGPR + `mfma` |
| `cdna3` | AMD MI300X | `gfx942` | AMD | 1307.0 / 1307.0 / 2614.0 | Direct LDS + 8-XCD Swizzle + native FP8 `16x16x32` MFMA |

*Archived Workstation Note: Experimental `rtx5070ti` (`sm_120`) codegen was rolled back to this `pre-sm120` 7-target baseline in favor of an `ncu`-verifiable profiling environment; archived validation notes remain in [ADR 006](docs/design_decisions/006_sm120_tma_mmasyn_workstation_validation.md) and [sample_verification_report_sm120.md](docs/experiments/sample_verification_report_sm120.md).*

---

## Architecture Overview

All C++ libraries form a strict acyclic dependency DAG (`ir -> compiler -> backends -> autotuning -> bridge`):

- **`ir/`** (`atlas_ir`): SSA IR core, `tensor`, `affine` (CuTe/Triton-adapted `TensorLayout`, `SwizzleDescriptor`, `TritonSwizzleSpec`, `Gf2LinearMap`), `gpu`, `nvidia`, and `amd` dialects.
- **`compiler/`** (`atlas_compiler`): 12-pass GEMM middle-end (dependence, memory footprint, bank-conflict analysis, tiling, fusion, vectorization, shared-memory promotion, row-safe XOR swizzling, software pipelining, bufferization).
- **`backends/`** (`atlas_backends`): 7-target hardware specs, unified `select_mma_atom` catalog (`backends/common/mma_atom.h`), NVIDIA (`nvgpu`/CUDA/PTX/NVRTC) and AMD (`amdgpu`/HIP/ROCDL/HIPRTC) lowering and codegen.
- **`runtime/`** (`atlas_runtime`): Device API, 256B-aligned caching allocator, streams/events/graph capture, binary loader, NCCL/RCCL & P2P IPC collectives.
- **`autotuning/`** (`atlas_autotuning`): Roofline & learned cost models, grid & evolutionary search, tuning DB, FP64 reference numerical checker.
- **`generated/`** (`atlas_kernel_library`): A generated kernel registry containing 16,896 target-specific kernel configurations across all 7 targets. This count does not imply that every configuration has been compiled or validated on physical hardware.
- **`frontend/`** (`atlas_bridge` + Python DSL): C ABI bridge (`libatlas_bridge.so`) and Python `@atlas.kernel` DSL.

---

## Quick Start

### Prerequisites
- CMake >= 3.20
- C++17 compiler (GCC / Clang) and Ninja or Make
- Python >= 3.9 with `numpy` (for Python DSL and E2E tests)

### Build & Run C++ Unit Tests
```bash
cmake -S . -B build -G Ninja -DCMAKE_CXX_FLAGS="-Wall -Wextra"
cmake --build build
ctest --test-dir build --output-on-failure
```

### Run Python End-to-End Tests
```bash
python3 -c "import tests.integration.test_e2e_gemm as g; g.test_gemm_all_seven_targets(); g.test_attention_is_explicitly_excluded(); g.test_learned_cost_model_and_benchmark_matrix()"
```
*(Or with `pytest`: `pytest tests/integration/`)*

### One-Command GPU Cloud Build & Verification Report
```bash
./scripts/cloud_verify.sh
```
Builds the C++17 stack, runs `ctest` and Python E2E suites (`HOST_VERIFIED`), compiles emitted kernels and representative `generated/` shards via `nvcc`/`hipcc` (`OFFLINE_COMPILE`), runs live GPU baseline benchmarks and arch-matched smoke launches when a physical GPU is attached (`MEASURED_HW`), compares results against analytical roofline projections (`ESTIMATED_MODEL`), and saves a self-contained Markdown report to `build/reports/` (ready to copy into `docs/experiments/`). Run `./scripts/cloud_verify.sh --help` for options (`--targets`, `--shapes`, `--profile`, `--no-shard-compile`).

---

## Documentation

Full architecture guides, design decisions, research notes, and analytical roofline reports (`ESTIMATED_MODEL`) are indexed in [docs/README.md](docs/README.md).

---

## Research Roadmap

ATLAS-GlassBox is an ongoing research project focused on transparent, extensible, and multi-objective GPU compilation. The following directions describe an evolving research agenda, not fixed release milestones.

- **Physical GPU Validation** — Validate analytical models, generated kernels, and compiler optimizations through measurements on physical NVIDIA and AMD GPUs.
- **Glass-Box Optimization** — Develop optimization auditing, verification classification, benchmark provenance, and user-controllable Pareto-based candidate selection.
- **External Kernel Interoperability** — Explore integrating external kernel ecosystems such as NVIDIA CUTLASS 3.x and Triton CuTe into ATLAS's unified analysis, verification, and multi-objective evaluation framework.
- **Extensible Compiler Ecosystem** — Evolve the IR, compiler passes, backend interfaces, and runtime to accommodate new GPU architectures, kernel implementations, and optimization techniques.

This roadmap is intentionally open-ended. ATLAS-GlassBox is not organized around a predefined completion point, but around continuous exploration, experimentation, and refinement.

---

## AI-Assisted Development Disclosure

AI tools were used as supporting tools in selected parts of the ATLAS-GlassBox research and development process. Their role is described below to make the development workflow transparent.

### Areas of AI Assistance

- **Documentation and Technical Writing**: Assisted with organizing and refining the README and documentation, translating technical material from Korean into English, and improving clarity, readability, and consistency.
- **Codebase Analysis**: Assisted in analyzing the project codebase, understanding relationships between modules, and identifying potential issues or areas that warranted further review.
- **Theoretical and Design Review**: Used as a research aid to examine the technical reasoning behind maintainer-proposed designs, including compiler concepts, GPU architecture considerations, and optimization approaches. These discussions supported design review; they do not constitute formal proofs or experimental validation.
- **Build-System Configuration**: Assisted in generating and organizing CMake configuration, including build targets, project structure, and dependency relationships.

### Human Review and Verification

The project maintainer remains responsible for project direction, design decisions, and the review of AI-assisted outputs. AI-generated suggestions are treated as assistance rather than authoritative results. Code correctness, theoretical claims, and hardware behavior require appropriate independent review and testing.

In particular, AI-assisted theoretical review must not be interpreted as formal proof, and code generation or successful host-side builds must not be interpreted as evidence of execution or performance on physical GPUs. ATLAS distinguishes analytical estimates, CPU-based tests, and actual NVIDIA/AMD hardware measurements.


---

## Open-Source References & Attribution

ATLAS-GlassBox is an independent C++17 / Python implementation. The core compiler and IR libraries minimize mandatory third-party dependencies, while GPU execution requires the corresponding vendor toolchain and runtime (ROCm/HIP or CUDA). Its IR, layout/swizzle algebra, MMA atom modeling, and multi-GPU overlap designs draw inspiration from and adapt concepts from the following open-source projects:

| Project | License | Referenced Components / Concepts | Adapted In |
| :--- | :--- | :--- | :--- |
| **[NVIDIA CUTLASS 3.x (CuTe)](https://github.com/NVIDIA/cutlass)** | BSD-3-Clause | `Swizzle<B, M, S>` (`include/cute/swizzle.hpp`), `coalesce` / `complement` / `composition` / `logical_divide` / `cosize` (`include/cute/layout.hpp`, [02_layout_algebra.md](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/02_layout_algebra.md)), GMMA `SW32/SW64/SW128` atoms (`mma_traits_sm90_gmma.hpp`), SM100 single-thread async `ThrID = Layout<_1>` ([mma_traits_sm100.hpp](https://github.com/NVIDIA/cutlass/blob/main/include/cute/atom/mma_traits_sm100.hpp)), Epilogue Visitor Trees (EVT) | `ir/affine/layout_algebra.h`, `backends/common/mma_atom.h`, `ir/tensor/epilogue_tree.h` |
| **[OpenAI Triton](https://github.com/triton-lang/triton)** | MIT | `SwizzledSharedEncodingAttr` (`vec`, `perPhase`, `maxPhase`, `order`), `NVMMASharedEncodingAttr` (`swizzlingByteWidth ∈ {0, 32, 64, 128}`), `NvidiaMmaEncodingAttr` / `AMDMfmaEncodingAttr` ([TritonGPUAttrDefs.td](https://github.com/triton-lang/triton/blob/main/include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td)), and $\mathbb{F}_2$ XOR-linear basis layout verification (`include/triton/Tools/LinearLayout.h`) | `ir/affine/layout_algebra.h`, `compiler/optimization/swizzling.cpp`, `backends/common/mma_atom.h` |
| **[LLVM / MLIR](https://github.com/llvm/llvm-project)** | Apache-2.0 w/ LLVM Exception | Progressive multi-dialect lowering (`tensor` → `affine` → `gpu` → `nvgpu`/`amdgpu`) and value-semantic Tensor-to-MemRef bufferization | `ir/`, `compiler/bufferization/`, `docs/design_decisions/` |
| **[ByteDance Flux](https://github.com/bytedance/flux)** | Apache-2.0 | Fused GEMM + collective communication (Reduce-Scatter / All-Gather) overlap patterns | `runtime/distributed/`, `docs/architecture/multi_gpu_runtime.md` |

> **Note**: No upstream source code is copied verbatim; all mathematical formulations and hardware models are re-implemented as runtime C++17 IR/pass abstractions tailored to ATLAS-GlassBox. See [docs/research_notes/polyhedral_affine.md](docs/research_notes/polyhedral_affine.md) for detailed derivations and comparisons.
