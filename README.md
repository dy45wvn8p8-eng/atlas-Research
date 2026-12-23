# ATLAS-GlassBox

Self-contained **C++17 / Python** heterogeneous GPU GEMM compiler, multi-GPU scale-out runtime, autotuner, and materialized multi-target kernel library targeting **7 datacenter GPUs** across NVIDIA and AMD with zero mandatory external dependencies.

---

## Supported GPU Targets

| Target | Device | Arch | Vendor | Peak FP16 / BF16 / FP8 (TFLOPS) | Primary Compute / Transfer ISA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `a100` | NVIDIA A100 SXM4 | `sm_80` | NVIDIA | 312.0 / 312.0 / upcast | `cp.async` + `ldmatrix` + `mma.sync.m16n8k16` |
| `h100` | NVIDIA H100 SXM5 | `sm_90a` | NVIDIA | 989.5 / 989.5 / 1979.0 | TMA Multicast + `wgmma.mma_async` + WarpSpec |
| `h200` | NVIDIA H200 SXM | `sm_90a` | NVIDIA | 989.5 / 989.5 / 1979.0 | Deep-stage TMA + `wgmma.mma_async` |
| `b200` | NVIDIA B200 SXM | `sm_100a` | NVIDIA | 2250.0 / 2250.0 / 4500.0 | 2-CTA `tcgen05.mma` + 256 KB/SM TMEM + TMA |
| `cdna1` | AMD MI100 | `gfx908` | AMD | 184.6 / 92.3 / upcast | VGPR-staged LDS + `mfma` (`k=4` BF16) + `v_accvgpr_read_b32` |
| `cdna2` | AMD MI250X | `gfx90a` | AMD | 191.5 / 191.5 / upcast | Direct Global-to-LDS + unified VGPR/AGPR + `mfma` |
| `cdna3` | AMD MI300X | `gfx942` | AMD | 1307.0 / 1307.0 / 2614.0 | Direct LDS + 8-XCD Swizzle + native FP8 `16x16x32` MFMA |

---

## Architecture Overview

All C++ libraries form a strict acyclic dependency DAG (`ir -> compiler -> backends -> autotuning -> bridge`):

- **`ir/`** (`atlas_ir`): SSA IR core, `tensor`, `affine` (CuTe/Triton-adapted `TensorLayout`, `SwizzleDescriptor`, `TritonSwizzleSpec`, `Gf2LinearMap`), `gpu`, `nvidia`, and `amd` dialects.
- **`compiler/`** (`atlas_compiler`): 12-pass GEMM middle-end (dependence, memory footprint, bank-conflict analysis, tiling, fusion, vectorization, shared-memory promotion, row-safe XOR swizzling, software pipelining, bufferization).
- **`backends/`** (`atlas_backends`): 7-target hardware specs, unified `select_mma_atom` catalog (`backends/common/mma_atom.h`), NVIDIA (`nvgpu`/CUDA/PTX/NVRTC) and AMD (`amdgpu`/HIP/ROCDL/HIPRTC) lowering and codegen.
- **`runtime/`** (`atlas_runtime`): Device API, 256B-aligned caching allocator, streams/events/graph capture, binary loader, NCCL/RCCL & P2P IPC collectives.
- **`autotuning/`** (`atlas_autotuning`): Roofline & learned cost models, grid & evolutionary search, tuning DB, FP64 reference numerical checker.
- **`generated/`** (`atlas_kernel_library`): Materialized 16,896-kernel GEMM registry across all 7 GPUs.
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

---

## Documentation

Full architecture guides, design decisions, research notes, and benchmark reports are indexed in [docs/README.md](docs/README.md).

---

## Upstream Design References & Attribution

Layout, swizzle, and MMA atom abstractions in `ir/affine/layout_algebra.h` and `backends/common/mma_atom.h` are runtime C++17 adaptations inspired by:
- **NVIDIA CUTLASS 3.x (CuTe)** (BSD-3-Clause) — `Swizzle<B, M, S>`, `coalesce`/`complement`/`composition`/`logical_divide`/`cosize`, GMMA `SW32/SW64/SW128` atoms, and SM100 `ThrID = Layout<_1>` single-thread async issue semantics.
- **OpenAI Triton** (MIT) — `SwizzledSharedEncodingAttr` (`vec`, `perPhase`, `maxPhase`, `order`), `NVMMASharedEncodingAttr` (`swizzlingByteWidth`), and `LinearLayout` ($\mathbb{F}_2$ XOR-linear basis verification).
