# IR Lowering Pipeline (Code-Grounded Specification)

> **Hardware Verification Notice**: The IR lowering pipeline and emitted CUDA/HIP kernel sources are tested on the host CPU via unit and integration tests. Runtime execution of the lowered vendor kernels across the 7 GPU targets has **not yet been verified on physical GPU hardware**.

## 1. Core IR Data Model (`ir/core/`)

ATLAS uses a lightweight, MLIR-inspired multi-dialect SSA IR implemented with zero external dependencies:

| Class / File | Role in Codebase | Key Members & Invariants |
| :--- | :--- | :--- |
| `IRNode` (`ir/core/ir_node.h`) | Base node identity | Monotonic `uint64_t id_` assigned by `IRContext::next_id()` |
| `Type` (`ir/core/type.h`) | Scalar & SIMD vector types | `ScalarType` (`kFP32`, `kFP16`, `kBF16`, `kFP8E4M3`, `kFP8E5M2`, `kINT32`, `kINT8`, `kINT4`, `kIndex`), `lanes`, `bitwidth()`, `byte_size()`, `to_cuda_type()`, `to_hip_type()` |
| `Value` (`ir/core/ir_node.h`) | Typed SSA value | `type_`, `defining_op_`, `name_`, `shape_`, `strides_`, `ssa_name()` (`%name` or `%v<id>`) |
| `Op` (`ir/core/ir_node.h`) | Polymorphic dialect op | `op_name()`, `operands_`, `results_`, `nested_regions()`, `print_extra()`, extensible `std::unordered_map<std::string, AttrValue>` (`int64_t`, `double`, `bool`, `std::string`, `std::vector<int64_t>`) |
| `Region` (`ir/core/ir_node.h`) | Lexical op sequence | Owns `std::vector<std::unique_ptr<Op>> ops_` + region-level `attrs_` (e.g., `target_arch`, `dynamic_shared_bytes`) |
| `IRContext` (`ir/core/context.h`) | Arena lifetime owner | Owns all `Value` pointers; `create_tensor_value()` computes default row-major strides automatically |
| `IRBuilder` (`ir/core/builder.h`) | Insertion cursor | `create<OpT>(args...)` allocates op, assigns unique ID, links `res->set_defining_op(ptr)`, appends to active region |
| `IRVisitor` / `print_region` (`ir/core/visitor.h`, `printer.cpp`) | Traversal & serialization | `Op::accept()` anchored in `printer.cpp` for clean vtable emission; `print_region()` sorts attributes alphabetically for deterministic IR snapshots |

---

## 2. Dialect Progression (`Tensor` → `Affine` → `GPU` → `Vendor`)

```mermaid
flowchart TD
    DSL["Python DSL (@atlas.kernel)\nfrontend/parser/ast_visitor.py"] -->|"Rejects attention;\nextracts GEMM + epilogue"| TENSOR
    TENSOR["Tensor IR (ir/tensor/)\ntensor.matmul, tensor.epilogue"] -->|"Pass 1-3: Dependence,\nEpilogueFusion, Bufferization"| AFFINE
    AFFINE["Affine IR (ir/affine/)\naffine.for (bm/bn/bk), affine.load/store"] -->|"Pass 4-12: Tiling, SMEM Promotion,\nCoalescing, Vectorize, Swizzle,\nPipelining, Unroll, StorageRewrite"| GPU
    GPU["GPU IR (ir/gpu/)\ngpu.alloc, gpu.tile_copy,\ngpu.tiled_mma, gpu.barrier"] --> NV["NVIDIA Dialect (ir/nvidia/)\nlower_gpu_to_nvgpu()"]
    GPU --> AMD["AMD Dialect (ir/amd/)\nlower_gpu_to_amdgpu()"]
    NV --> CUDA["CUDA C++ + Inline PTX\n(sm_80 / sm_90a / sm_100a)"]
    AMD --> HIP["HIP C++ + ROCDL Builtins\n(gfx908 / gfx90a / gfx942)"]
```

### Attention Exclusion Guard
In `frontend/parser/ast_visitor.py`, `KernelASTVisitor::_inspect_expr()` inspects every AST `Call` node and raises `NotImplementedError` if `"attention"` appears in the callee name. The IR tensor dialect intentionally implements `MatmulOp`, `EpilogueOp`, plus extensible `ReduceOp` and `BroadcastOp` (used by Split-K reductions and bias broadcasting) without any attention primitives.

---

## 3. Middle-End 12-Pass Pipeline (`compiler/optimization/software_pipelining.cpp`)

`build_gemm_pass_pipeline()` constructs an ordered `PassManager` operating on `(ir::Region&, CompileContext&)`:

| # | Pass Name | Source File | Inputs Read | IR / `CompileContext` Mutation |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `dependence_analysis` | `compiler/analysis/dependence_analysis.cpp` | `MatmulOp`, `EpilogueOp`, `AffineForOp` | Populates `ctx.dependence` (`m_parallel`, `n_parallel`, `k_reduction_carried`, `tiling_legal`, `epilogue_fusion_legal`) |
| 2 | `epilogue_fusion` | `compiler/transformation/loop_fusion.cpp` | Adjacent `MatmulOp` + `EpilogueOp` | Absorbs `EpilogueOp::kind()` & bias operand into `MatmulOp::mutable_spec().epilogue` and erases trailing `EpilogueOp` |
| 3 | `bufferization` | `compiler/bufferization/tensor_to_memref.cpp`, `inplace_analysis.cpp` | `MatmulOp` operands & results | Inserts 256B-aligned `gpu.alloc` (`space=global`) for `buf_A`, `buf_B`, `buf_bias`, `buf_D`; tags `inplace_reuse` when `beta != 0` or `ResidualAdd` |
| 4 | `loop_tiling` | `compiler/transformation/loop_tiling.cpp` | `MatmulOp`, `ctx.schedule_tree` | Partitions `eff_m/n/k` by `sharding`/`world_size`/`split_k`; replaces `MatmulOp` with nested `affine.for` (`%bm`, `%bn`, `%bk`), accumulator `gpu.alloc` (`local` or `tmem`), `affine.load`, `gpu.tiled_mma`, `affine.store` |
| 5 | `shared_mem_promotion` | `compiler/optimization/shared_mem_promotion.cpp` | Inner `%bk` reduction loop | Inserts staged `gpu.alloc` (`smem_A`, `smem_B` in `space=shared`), `gpu.tile_copy` (`global->shared`), rewires inner `affine.load` to read from `%smem_A`/`%smem_B` (upcasting FP8→FP16 on A100/CDNA1/CDNA2) |
| 6 | `memory_coalescing` | `compiler/optimization/memory_coalescing.cpp` | `AffineLoadOp`, `AffineStoreOp` | Annotates `coalesced = true`, `coalesced_bytes = 128` for 128B cache-line aligned warp/wavefront access |
| 7 | `vectorization` | `compiler/transformation/vectorization.cpp` | `AffineLoadOp`, `AffineStoreOp` | Computes `max_128b_elems = 16 / elem_bytes` (`8` for FP16/BF16, `16` for FP8, `4` for FP32) and sets `vector_width` & `vector_bytes` |
| 8 | `swizzling` | `compiler/optimization/swizzling.cpp` | Shared `AllocOp` & `AffineLoadOp` | Replaces linear `AffineMap` with `AffineMap::make_swizzled_2d(block_k, swizzle_bits, vec_shift)`; runs `analyze_bank_conflicts()` before & after and records `ctx.bank_conflicts` |
| 9 | `software_pipelining` | `compiler/optimization/software_pipelining.cpp` | `%bk` reduction loop | Marks `pipelined = true`, `prologue_stages = stages - 1`; inserts `gpu.barrier` (`wait_producer` before `gpu.tiled_mma`, `release_stage` after) using `mbarrier` on TMA targets |
| 10 | `loop_unrolling` | `compiler/transformation/loop_unrolling.cpp` | Reduction `AffineForOp` | Clamps `unroll_k` against loop trip count and sets `unroll_factor` |
| 11 | `storage_rewrite` | `compiler/bufferization/storage_rewrite.cpp`, `analysis/liveness_analysis.cpp` | All `space=shared` `AllocOp`s | Runs `analyze_buffer_liveness()`, packs shared buffers into a 128B-aligned byte offset table reusing disjoint slots, appends `mbarrier` bytes for TMA, sets `ctx.total_dynamic_shared_bytes` |
| 12 | `memory_footprint` | `compiler/analysis/memory_footprint.cpp` | `GemmSpec`, `GemmSchedule`, `TargetInfo` | Computes `ctx.footprint` (`shared_mem_bytes`, `tmem_bytes`, `registers_per_thread`, `active_blocks_per_cu`, `occupancy_ratio`, `fits_hardware`) |

---

## 4. Vendor Lowering Stage (`backends/nvidia/` & `backends/amd/`)

### NVIDIA Lowering (`backends/nvidia/lowering/gpu_to_nvgpu.cpp`)
1. `gpu.tile_copy` lowers to:
   - `nvgpu.tma_load` (`cp.async.bulk.tensor.2d` with `multicast_mask = 0x3` when `default_cluster_m > 1`) on **H100 / H200 / B200**.
   - `nvgpu.cp_async` (16-byte `cp.async.cg.shared.global.L2::128B`) on **A100 (`sm_80`)**.
2. `gpu.tiled_mma` lowers to:
   - `nvgpu.tcgen05_mma` (`cta_group::2`, `tmem_cols=256`) on **B200 (`sm_100a`)**.
   - `nvgpu.wgmma` (`m64n{128,256}k{16,32}`) on **H100 / H200 (`sm_90a`)**.
   - `nvgpu.ptx_intrinsic "ldmatrix.sync.aligned.m8n8.x4.shared.b16"` + `nvgpu.mma_sync` (`16x8x16`, with `a100_fp8_upcast` if FP8) on **A100 (`sm_80`)**.
3. Architecture passes:
   - `run_async_copy_pass()` tags `mbarrier_tracked` and PTX mnemonics.
   - `run_warp_specialization_pass()` (when `target.supports_warp_specialization`) tags `producer_tma` vs `consumer_mma` and injects `setmaxnreg.dec` (`40`) and `setmaxnreg.inc` (`232` on Hopper, `168` on Blackwell since accumulators live in TMEM).

### AMD Lowering (`backends/amd/lowering/gpu_to_amdgpu.cpp`)
1. `gpu.tile_copy` lowers to:
   - `amdgpu.global_load_to_lds` (16B/lane direct DMA) on **CDNA2 (`gfx90a`)** and **CDNA3 (`gfx942`)**.
   - Tagged `lds_staging = "vgpr_staged_cdna1"` (Global → VGPR → LDS) on **CDNA1 (`gfx908`)**.
2. `gpu.tiled_mma` lowers to `amdgpu.mfma`:
   - **CDNA3 FP8**: `16x16x32` (`use_cdna3_fp8 = true`); **CDNA3 FP16/BF16**: `16x16x16`.
   - **CDNA2**: `32x32x8` (FP16 / FP8-upcast) or `16x16x8` (BF16).
   - **CDNA1**: `32x32x8` (FP16 / FP8-upcast) or **`16x16x4`** (BF16), plus inserts `amdgpu.rocdl_intrinsic "v_accvgpr_read_b32"` because `!target.unified_vgpr_agpr`.
3. Architecture passes:
   - `run_lds_direct_load_pass()` annotates `__builtin_amdgcn_raw_buffer_load_lds` and `vgpr_bypass = true`.
   - `run_wavefront_schedule_pass()` inserts 3 `__builtin_amdgcn_sched_group_barrier` ops (`0x020` VMEM ×1, `0x100` DS ×2, `0x008` MFMA ×4) after each `MFMAOp` and sets `xcd_swizzle = true` when `target.xcd_count > 1` (MI300X).

---

## 5. Actual Lowered IR Example (B200 `sm_100a`, 4096³ FP16 + BiasGELU)

Captured verbatim from `atlas.compile_gemm(4096, 4096, 4096, dtype="fp16", target="b200", epilogue="bias_gelu").ir`:

```mlir
// region {async_copy_mode = "tma_bulk_2d", bufferized = true, consumer_regs = 168,
//         dialect = "nvgpu", dynamic_shared_bytes = 131328, gemm_dtype = "fp16",
//         gemm_epilogue = "bias_gelu", gemm_k = 4096, gemm_m = 4096, gemm_n = 4096,
//         producer_regs = 40, target_arch = "sm_100a", target_device = "NVIDIA_B200_SXM",
//         warp_specialized = true, world_size = 1}
nvgpu.ptx_intrinsic "setmaxnreg.dec.sync.aligned.u32" (40)
nvgpu.ptx_intrinsic "setmaxnreg.inc.sync.aligned.u32" (168)
%A = gpu.alloc @buf_A space=global elem=fp16 align=256 offset=0 {bufferized = true}
%B = gpu.alloc @buf_B space=global elem=fp16 align=256 offset=0 {bufferized = true}
%D = gpu.alloc @buf_D space=global elem=fp16 align=256 offset=0 {bufferized = true, inplace_reuse = false}
affine.for %bm = 0 to 4096 step 128 [parallel] {gpu_bind = "blockIdx.y"} {
  affine.for %bn = 0 to 4096 step 128 [parallel] {gpu_bind = "blockIdx.x"} {
    %acc_frag = gpu.alloc @acc_tmem space=tmem elem=fp32 align=16 offset=0
    affine.for %bk = 0 to 4096 step 64 [reduction] [unroll=2] {pipeline_stages = 4, pipelined = true, prologue_stages = 3} {
      %smem_A = gpu.alloc @smem_A space=shared elem=fp16 align=128 offset=0 {smem_offset_bytes = 0, swizzle_bits = 3}
      %smem_B = gpu.alloc @smem_B space=shared elem=fp16 align=128 offset=65536 {smem_offset_bytes = 65536, swizzle_bits = 3}
      nvgpu.tma_load @tma_a [128x64, stage=0, swizzle=128B, multicast] {warp_role = "producer_tma"}
      nvgpu.tma_load @tma_b [128x64, stage=0, swizzle=128B, multicast] {warp_role = "producer_tma"}
      %a_frag = affine.load(%smem_A) map=(d0, d1) -> (((d0 * 64) + ((((d1 floordiv 8) ^ (d0 mod 8)) * 8) + (d1 mod 8)))) vec=8 {swizzled = true}
      %b_frag = affine.load(%smem_B) map=(d0, d1) -> (((d0 * 64) + ((((d1 floordiv 8) ^ (d0 mod 8)) * 8) + (d1 mod 8)))) vec=8 {swizzled = true}
      gpu.barrier [mbarrier stage=0] {phase = "wait_producer"}
      nvgpu.tcgen05_mma [m128n256k16 cta_group::2 tmem_cols=256 fp16] {warp_role = "consumer_mma"}
      gpu.barrier [mbarrier stage=3] {phase = "release_stage"}
    }
    affine.store(%acc_frag, %D) map=(d0, d1) -> (((d0 * 4096) + d1)) vec=8 {epilogue = "bias_gelu"}
  }
}
```
