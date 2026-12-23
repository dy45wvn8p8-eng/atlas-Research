# ADR 002: Bufferization, In-Place Reuse & Dynamic Shared Memory Offset Packing

## Status
Accepted & Implemented

## Context
High-level `tensor.matmul` and `tensor.epilogue` operate on immutable value-semantic tensors (`ir/tensor/tensor_type.h`), whereas GPU kernels operate on mutable pointers (`Global`, `Shared/LDS`, `Local`, `TensorMemory`) with strict on-chip SRAM limits (64 KB on CDNA1/2/3, 163 KB on A100, 227 KB on H100/H200/B200).

## Decision
Split bufferization into three decoupled middle-end stages wired inside `build_gemm_pass_pipeline()`:

1. **Global Tensor-to-MemRef Materialization (`compiler/bufferization/tensor_to_memref.cpp`)**:
   - Inspects `MatmulOp` operands (`A`, `B`, optional `bias`) and result (`D`) and inserts 256-byte-aligned `gpu.alloc` nodes in `AddressSpace::kGlobal` at the top of the region.
2. **In-Place Aliasing Analysis (`compiler/bufferization/inplace_analysis.cpp`)**:
   - Tags `buf_D` with `inplace_reuse = true` when `spec.beta != 0.0` or `spec.epilogue == EpilogueKind::kResidualAdd`, avoiding an unnecessary output buffer copy when accumulating directly into `C`.
3. **Liveness-Driven Shared/LDS Storage Rewrite (`compiler/analysis/liveness_analysis.cpp` + `compiler/bufferization/storage_rewrite.cpp`)**:
   - Computes program-point live intervals `[start_op, end_op]` for every `gpu.alloc`.
   - Collects all `AddressSpace::kShared` allocations, aligns each size to `max(128, alignment_bytes)`, and performs linear-scan slot placement.
   - Reuses an existing offset whenever two shared buffers are strictly disjoint (`e_op < prev.start_op || s_op > prev.end_op`) and `prev.size >= bytes`.
   - Appends 128B-aligned TMA `mbarrier` reservation (`align_up(stages * 64, 128)`) at the end of the flattened pool and writes `dynamic_shared_bytes` onto the region for host-side `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, ...)`.

## Verification
- `tests/compiler/test_bufferization.cpp` constructs two 16 KB shared buffers (`stage_a`, `epilogue_stage`) with disjoint live ranges and asserts both pack to `offset_bytes == 0` with `total == 16,384 B` (50% shared memory reduction).
- `tests/compiler/test_tiling_fusion.cpp` verifies overlapping `smem_A` and `smem_B` receive distinct 128B-aligned offsets (e.g., `0` and `65536` on B200) and fit within each target's hardware SRAM limit.
