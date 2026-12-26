# ADR 004: Dependency DAG & End-to-End Pipeline Wiring Fixes

## Status
Accepted & Implemented

## Context
An independent code-level audit of `CMakeLists.txt`, C++ `#include` graphs, Python `import` graphs, symbol call graphs, and live `libatlas_bridge.so` compilation probes identified multiple structural dependency violations and end-to-end pipeline disconnections that were hidden by global include paths and coarse test assertions.

---

## Problems Identified & How Each Was Resolved

### 1. Hidden Circular C++ `#include` Dependency (`compiler <-> backends`)
- **Problem**: Although `CMakeLists.txt` declared a unidirectional DAG (`atlas_ir -> atlas_compiler -> atlas_backends`), five files in `compiler/` directly included headers from `backends/`:
  - `compiler/codegen/c_emitter.h`, `compiler/optimization/pass_manager.h`, `compiler/scheduling/schedule_tree.h`, `compiler/scheduling/tile_scheduler.h` included `backends/common/target_info.h`.
  - `compiler/scheduling/auto_scheduler.cpp` included the NVIDIA-specific header `backends/nvidia/target/sm_arch.h` solely for the legacy 0-arg `generate_initial_schedule()` overload.
  - Meanwhile `backends/{nvidia,amd}/codegen/` included `compiler/codegen/c_emitter.h` and `compiler/scheduling/schedule_tree.h`, creating a `compiler <-> backends` cycle masked by the top-level `include_directories(${CMAKE_CURRENT_SOURCE_DIR})`.
- **Resolution**:
  - Moved the canonical target capability descriptors (`Vendor`, `TargetArch`, `TargetInfo`, plus `canonical_target_key()`) into `ir/gpu/target_info.h` (owned by `atlas_ir`, in `namespace atlas::target` with backward-compatible aliases in `namespace atlas::backends`).
  - Converted `backends/common/target_info.h` into a thin forwarding header (`#include "ir/gpu/target_info.h"`).
  - Updated all `compiler/` and `runtime/` headers to include `ir/gpu/target_info.h` directly and removed `#include "backends/nvidia/target/sm_arch.h"` from `compiler/scheduling/auto_scheduler.cpp` (constructing the fallback default H100 `TargetInfo` inline).
  - **Result**: Zero module-level `#include` cycles across all non-test C++ libraries.

### 2. Undeclared `atlas_runtime -> atlas_ir` CMake Dependency
- **Problem**: `runtime/distributed/communicator.h` included `ir/tensor/tensor_ops.h` and `backends/common/target_info.h`, while `runtime/CMakeLists.txt` declared no `target_link_libraries(...)`.
- **Resolution**: Switched `communicator.h` to `ir/gpu/target_info.h` and explicitly added `target_link_libraries(atlas_runtime PUBLIC atlas_ir)` in `runtime/CMakeLists.txt`.

### 3. Autotuner / Lowered IR → CUDA & HIP Codegen Disconnection (7/7 Target Mismatch & SMEM Overflow Risk)
- **Problem**: In `frontend/parser/pybind_bridge.cpp`, `run_grid_search()` selected an optimal tile/stage schedule and lowered it into IR via `build_gemm_pass_pipeline()`. However, both `backends/nvidia/codegen/cuda_codegen.cpp` (`emit_cuda_source`) and `backends/amd/codegen/hip_codegen.cpp` (`emit_hip_source`) discarded the tuned IR schedule and re-called `generate_initial_gemm_schedule(spec, target)`.
  - Every one of the 7 targets emitted `kBlockM/kBlockN/kBlockK/kStages` that disagreed with both the autotuner output and the lowered `affine.for` IR loop steps (e.g., B200 tuned `(128,128,64,4)` emitted `(128,256,64,4)`; CDNA3 tuned `(64,128,16,3)` emitted `(256,128,32,2)`).
  - On H100/H200/B200, `cuda_codegen.cpp` read `dynamic_shared_bytes` from the tuned IR (e.g., `131,328 B` on B200) while emitting a larger default tile requiring `196,608 B + mbarrier`, causing a host-stub vs. kernel shared-memory allocation mismatch.
  - On AMD targets, `hip_codegen.cpp` updated the ring-buffer index with `stage ^= 1;`, which only wrapped 2 stages even when 3 pipeline stages were selected.
  - Additionally, `loop_tiling.cpp` and `kernel_signature.cpp` omitted `kFusedGemmReduceScatter` / `kSplitK` and `kFusedAllGatherGemm` when partitioning local `eff_k` / `eff_n`.
- **Resolution**:
  - Updated `compiler/transformation/loop_tiling.cpp` and `compiler/optimization/swizzling.cpp` to persist the active schedule attributes (`sched_block_m/n/k`, `sched_pipeline_stages`, `sched_swizzle_bits`, `sched_num_warps`, `sched_threads_per_block`, `sched_cluster_m/n`, `sched_split_k`, and target flags) on the IR `Region`, and aligned Flux/Split-K sharding partitions across `loop_tiling.cpp` and `kernel_signature.cpp`.
  - Added `compiler::scheduling::recover_schedule_from_region()` in `compiler/scheduling/auto_scheduler.cpp` to reconstruct the tuned/user-specified `GemmSchedule` directly from the lowered IR region (attributes + `AffineForOp` steps) and re-plan `TileSchedulerKind`.
  - Updated `cuda_codegen.cpp` and `hip_codegen.cpp` to consume `recover_schedule_from_region()`, guaranteed `smem_bytes` / `lds_bytes` always covers the emitted staged tile footprint, and changed AMD stage advancement to `stage = (stage + 1) % kStages;`.
  - **Result**: Autotuned schedule == lowered IR == emitted CUDA/HIP source across all 7 GPU targets, with consistent SMEM/LDS sizing.

### 4. Python `Schedule` Directives Silently Ignored
- **Problem**: `frontend/dsl/schedule_api.py` exposed `tile()`, `pipeline()`, `swizzle()`, and `set_split_k()`, but `JITKernel.compile()` in `frontend/dsl/kernel.py` forwarded only `sharding` and `world_size` to C++.
- **Resolution**:
  - Added an ABI-compatible C entry point `atlas_compile_gemm_with_schedule_json()` in `frontend/parser/pybind_bridge.cpp` applying explicit `ScheduleOverrides` via `compiler::scheduling::apply_split/pipeline/swizzle/split_k`.
  - Updated `frontend/dsl/kernel.py` (`compile_gemm()` and `JITKernel.compile()`) to extract `tile`, `pipeline`, `swizzle`, and `split_k` directives from `Schedule`, include them in `compiled_cache` keys, and forward them to the C++ compiler.

### 5. `BackendRegistry` Bypassed & Case-Sensitive `KernelLibrary` Target Lookup
- **Problem**:
  - `pybind_bridge.cpp` bypassed `BackendRegistry` with hardcoded `create_nvidia_backend()` / `create_amd_backend()` branches.
  - `pybind_bridge.cpp` passed the raw `target_str` into `KernelLibrary::select_best()`, causing misses (`""`) for uppercase or alias target names (e.g., `"H100"`, `"mi300x"`, `"gfx942"`).
- **Resolution**:
  - Added static-archive-safe built-in factory fallback in `BackendRegistry::create()` (`backends/common/backend_interface.h`) and switched `pybind_bridge.cpp` (and backend tests) to dispatch through `BackendRegistry::instance().create(target.vendor)`.
  - Normalized the registry lookup key in `pybind_bridge.cpp` via `backends::canonical_target_key(target.arch)`.

### 6. Unverified Test Coverage Gaps (`TuningDatabase`, `run_evolutionary_search`, `DeviceAPI`)
- **Problem**: `docs/experiments/autotuning_convergence.md` stated that `TuningDatabase` save/reload roundtrip fidelity was verified in `tests/backends/test_hip_codegen.cpp`, but the test was missing; `run_evolutionary_search()` and `create_cuda_device()`/`create_hip_device()` likewise had no test coverage.
- **Resolution**: Added regression tests in `tests/backends/test_cuda_codegen.cpp`, `tests/backends/test_hip_codegen.cpp`, `tests/runtime/test_allocator.cpp`, and `tests/integration/test_e2e_gemm.py` covering tuned-schedule-to-source consistency across all 7 targets, SMEM/LDS bounds, `Schedule` API forwarding, canonical target lookup, `BackendRegistry`, `TuningDatabase` roundtrip, `run_evolutionary_search`, and `DeviceAPI`.

---

## Intentional Boundaries Retained (Pending Physical GPU Validation)
- **Offline Host Launch Stubs & Runtime Execution**: `host_stub_generator.cpp`, `runtime/memory/`, `runtime/execution/`, and `runtime/distributed/{nccl,rccl,ipc_p2p}` remain decoupled from live device execution until physical hardware validation (e.g., [mi300x_hardware_validation_plan.md](../experiments/mi300x_hardware_validation_plan.md)).
- **Generated Kernel Registry (`generated/`)**: `KernelLibrary::select_best()` matches metadata against the 16,896 generated configurations while dynamic IR codegen produces the returned `source`; compiling and executing the static `.cu`/`.hip` shards on real GPUs remains future hardware validation work.
- **Analytical Profiler / Baseline Scripts**: `profiler_runner.cpp`, `hardware_counters.cpp`, and `benchmarks/baselines/*_runner.py` remain analytical-model estimators (`Analytical Model — Not Hardware Measurements`), not physical GPU telemetry.
