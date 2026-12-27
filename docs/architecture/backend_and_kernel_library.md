# Backends, Tile Schedulers, EVT, Kernel Library & Frontend Bridge

> **Hardware Verification Notice**: The CUDA/PTX and HIP/ROCDL codegen paths and the **16,896 materialized kernels across all 7 targets** described below have **not yet been verified for actual device execution on physical GPUs**. Host-side code generation, C++ registry compilation, and offline PTX emission checks are implemented, while physical GPU compilation/execution and on-device benchmarking remain unverified.

## 1. Extensible Backend Registry (`backends/common/`)

- **`BackendInterface`** (`backends/common/backend_interface.h`): Unified contract (`vendor()`, `lower_to_target_ir()`, `generate_source()`, `compile_to_binary()`).
- **`BackendRegistry`**: Singleton factory mapping `Vendor` → `std::function<std::unique_ptr<BackendInterface>()>`. Both `NvidiaBackend` (`cuda_codegen.cpp`) and `AmdBackend` (`hip_codegen.cpp`) self-register via static initializers at startup, allowing future backends to plug in without editing dispatch code.
- **`resolve_target_info(name)`**: Case-insensitive resolver accepting `"a100"`, `"sm_80"`, `"h100"`, `"h200"`, `"b200"`, `"sm_100a"`, `"cdna1"`, `"mi100"`, `"gfx908"`, `"cdna2"`, `"mi250x"`, `"gfx90a"`, `"cdna3"`, `"mi300x"`, `"gfx942"`.
- **Content-Addressed JIT Cache** (`backends/common/jit_cache.cpp`): Computes a 128-bit composite FNV-1a key (`arch_name + "::" + source` + length salt) and atomically writes `.tmp` → `.atlasbin` files into `$ATLAS_CACHE_DIR` (or `/tmp/atlas_jit_cache`).
- **Dynamic Runtime Compilation (`nvrtc_compiler.cpp` & `hiprtc_compiler.cpp`)**: Uses `dlopen` (`libnvrtc.so` / `libhiprtc.so`) so ATLAS compiles with zero hard CUDA/ROCm SDK link dependencies. When NVRTC/HIPRTC is absent or cross-compiling offline, wraps output into a parseable `ATLAS_BIN_V1` bundle carrying exact register and SMEM/LDS metadata.

---

## 2. Target Code Generation Matrix (`backends/nvidia/` & `backends/amd/`)

| Target | Codegen Path | Async Copy / Staging | Matrix Core Intrinsic Emitted | Special Architecture Emit |
| :--- | :--- | :--- | :--- | :--- |
| **A100 (`sm_80`)** | `emit_ampere_a100_body()` | `cp.async.cg.shared.global.L2::128B` + `commit_group` + `wait_group` | `ldmatrix.sync.aligned.m8n8.x4` + `mma.sync.aligned.m16n8k16` | FP8→FP16 staging fallback; offline `nvcc 13.2 -cubin -arch=sm_80` verified *(not executed on physical A100 hardware)* |
| **H100 (`sm_90a`)** | Hopper TMA + WGMMA | `mbarrier.init` + `arrive.expect_tx` + `cp.async.bulk.tensor.2d.multicast::cluster` | `wgmma.fence` + `wgmma.mma_async.m64n{128,256}k{16,32}` (`N/2` FP32 regs/thr) + `commit/wait_group` | Warp specialization (`setmaxnreg.dec 40` / `inc 232`), `__cluster_dims__(2,1,1)`; offline `nvcc 13.2 -cubin -arch=sm_90a` verified *(not executed on physical H100)* |
| **H200 (`sm_90a`)** | Hopper HBM3e TMA + WGMMA | 4–5 stage ring buffer tuned for 4.8 TB/s HBM3e | `wgmma.mma_async` (FP16/BF16/FP8) | Higher pipeline depth & wider N tiles than H100; offline `nvcc 13.2 -cubin -arch=sm_90a` verified *(not executed on physical H200)* |
| **B200 (`sm_100a`)** | Blackwell 2-CTA UMMA | 2nd-gen TMA + 2×1 cluster multicast | `tcgen05.alloc.cta_group::2` + `tcgen05.mma.cta_group::2.kind::{f16,f8f6f4}` (`.reg .pred`) + `tcgen05.commit` | Accumulators reside in 256 KB TMEM; `tcgen05.ld` + `wait::ld` + `dealloc` (`setmaxnreg.inc 168`); offline `nvcc 13.2 -cubin -arch=sm_100a` verified *(not executed on physical B200)* |
| **CDNA1 (`gfx908`)** | VGPR-Staged LDS HIP | Global → VGPR → XOR-swizzled LDS | `__builtin_amdgcn_mfma_f32_32x32x8f16` / **`16x16x4bf16`** | Explicit `v_accvgpr_read_b32` AGPR→VGPR epilogue transfer; FP8→FP16 fallback |
| **CDNA2 (`gfx90a`)** | Direct-LDS HIP | Direct Global-to-LDS (`__builtin_amdgcn_raw_buffer_load_lds`) | `__builtin_amdgcn_mfma_f32_32x32x8f16` / `16x16x8bf16_1k` | Unified VGPR/AGPR + `__builtin_amdgcn_sched_group_barrier` |
| **CDNA3 (`gfx942`)** | XCD-Swizzled Direct-LDS HIP | Direct Global-to-LDS | `16x16x16f16` / `16x16x16bf16_1k` / native **`16x16x32_fp8_fp8`** | 8-XCD workgroup swizzle (`xcd_id = linear_wg % 8`) for 256 MB Infinity Cache locality |

---

## 3. Epilogue Visitor Tree (`ir/tensor/epilogue_tree.h`)

Inspired by **CUTLASS 3.x EVT**, `EpilogueVisitorTree` decouples post-GEMM elementwise operations from the matrix-multiply mainloop:
- **Supported `EVTNodeKind` nodes**: `kAccFetch`, `kScaleAlphaBeta`, `kBiasBroadcast`, `kReLU`, `kGELU`, `kSiLU`, `kResidualAdd`, `kClamp`, `kQuantizeFP8`, `kStoreD`, and `kCollectiveSignal` (emits `if (tid == 0) { __threadfence_system(); }` for Flux-style peer collective overlap).
- **Dual execution**:
  - `evaluate_scalar(acc, c_val, bias_val)` evaluates the exact tree on CPU for verification.
  - `emit_device_lines()` emits register-fused CUDA/HIP statements shared identically by `cuda_codegen.cpp` and `hip_codegen.cpp`.

---

## 4. Stream-K & Persistent Tile Scheduler (`compiler/scheduling/tile_scheduler.h`)

`plan_tile_scheduler()` selects among five scheduling policies:
1. **`kSplitK`**: When `split_k > 1`, launches `grid_z = split_k` with `fixup_workspace_bytes = M * N * 4 * split_k`.
2. **`kStreamK`**: Automatically activates when Data-Parallel wave efficiency drops below **`0.82`** with `k_iters >= 8` and `total_output_tiles < 4 * ctas_per_wave`. Splits trailing-wave MAC iterations uniformly across all SMs/CUs, raising `wave_efficiency` to **`0.96`** with bounded workspace `active_ctas * block_m * block_n * 4`.
3. **`kPersistentXcdSwizzle`**: Selected on **CDNA3 (`xcd_count == 8`)** when `total_output_tiles >= 304`.
4. **`kPersistentCluster`**: Selected on **H100 / H200 / B200** when cluster multicast is active, rounding `grid_y` to multiples of `default_cluster_m`.
5. **`kDataParallel`**: Default low-overhead 2D grid (`grid_x = tiles_n`, `grid_y = tiles_m`, zero workspace).

---

## 5. Materialized Kernel Library (`tools/kernel_library_generator.py` & `generated/`)

Modeled after **NVIDIA CUTLASS `library/generated`** and **AMD Composable Kernel instances**:

| Target | Directory | Materialized Kernels | Generated LOC | Registry Shard |
| :--- | :--- | ---: | ---: | :--- |
| **A100 (`sm_80`)** | `generated/nvidia/a100_sm80/` | 1,536 | 89,188 | `registry_a100.cpp` |
| **H100 (`sm_90a`)** | `generated/nvidia/h100_sm90a/` | 3,840 | 297,732 | `registry_h100.cpp` |
| **H200 (`sm_90a`)** | `generated/nvidia/h200_sm90a/` | 3,328 | 258,052 | `registry_h200.cpp` |
| **B200 (`sm_100a`)** | `generated/nvidia/b200_sm100a/` | 3,328 | 278,020 | `registry_b200.cpp` |
| **CDNA1 (`gfx908`)** | `generated/amd/cdna1_gfx908/` | 1,536 | 82,320 | `registry_cdna1.cpp` |
| **CDNA2 (`gfx90a`)** | `generated/amd/cdna2_gfx90a/` | 1,536 | 77,712 | `registry_cdna2.cpp` |
| **CDNA3 (`gfx942`)** | `generated/amd/cdna3_gfx942/` | 1,792 | 94,276 | `registry_cdna3.cpp` |
| **Total** | `generated/` (109 files) | **16,896** | **1,177,300** | `atlas_kernel_library` |

- **Fast Host Compilation**: Each `registry_<target>.cpp` emits a flat `static constexpr GeneratedKernelEntry k_<target>_entries[]` array, allowing GCC to compile the entire 16,896-entry catalog in ~1 second.
- **Unverified Device Execution**: Only host-side generation and `atlas_kernel_library` registry compilation/indexing are currently verified. Whether all 16,896 materialized kernels across the 7 GPU targets compile cleanly with `nvcc`/`hipcc` and execute correctly on physical NVIDIA/AMD GPUs has **not yet been verified**.
- **Dispatch Scoring (`KernelLibrary::select_best`)**: Ranks matching kernels by `tile_area + k_bonus + stages * 512.0 - pad_penalty`.

---

## 6. Python DSL → C++ Bridge Flow (`frontend/`)

1. `@atlas.kernel` (`frontend/dsl/kernel.py`) wraps user Python functions in `JITKernel`.
2. `KernelASTVisitor` (`frontend/parser/ast_visitor.py`) parses Python AST via `inspect.getsource`, extracts `matmul` / `@` and fused epilogues (`bias_add`, `relu`, `gelu`, `residual_add`), and rejects attention calls.
3. `TypeInferenceEngine` (`frontend/parser/type_inference.py`) validates 2D contraction compatibility (`[M, K] @ [K, N] -> [M, N]`), matching input dtypes, and bias shape `(N,)` or `(1, N)`.
4. `compile_gemm()` calls `libatlas_bridge.so`'s `extern "C" char* atlas_compile_gemm_json(...)` (`frontend/parser/pybind_bridge.cpp`), which runs the full C++ autotuner, 12-pass compiler pipeline, vendor lowering, codegen, module loader, and `KernelLibrary::select_best()`, returning a deserialized `CompiledGemmArtifact`.
