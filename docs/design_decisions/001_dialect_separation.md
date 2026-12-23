# ADR 001: Vendor Dialect Separation (`ir/nvidia` vs. `ir/amd`) Below `ir/gpu`

## Status
Accepted & Implemented

## Context
ATLAS compiles a single declarative GEMM representation (`tensor.matmul` + `tensor.epilogue`) across 7 fundamentally distinct GPU microarchitectures:
- NVIDIA Ampere A100 (`sm_80`), Hopper H100/H200 (`sm_90a`), Blackwell B200 (`sm_100a`)
- AMD CDNA1 MI100 (`gfx908`), CDNA2 MI250X (`gfx90a`), CDNA3 MI300X (`gfx942`)

## Decision
Keep `ir/gpu` strictly vendor-neutral (`AllocOp`, `BlockIdxOp`, `ThreadIdxOp`, `WarpIdxOp`, `BarrierOp`, `TileCopyOp`, `TiledMmaOp`) and split hardware-specific lowering into two isolated dialects:
- **`ir/nvidia/`** (`nvgpu_ops.h`, `ptx_intrinsics.h`): `MMASyncOp`, `WGMMAOp`, `TCGen05MMAOp`, `CpAsyncOp`, `TMALoadOp`, `PTXIntrinsicOp`
- **`ir/amd/`** (`amdgpu_ops.h`, `rocdl_intrinsics.h`): `MFMAOp`, `WMMAOp` (extensibility hook), `GlobalLoadToLDSOp`, `ROCDLIntrinsicOp`

Dispatch lowering and codegen polymorphically via `BackendInterface` + `BackendRegistry` (`backends/common/backend_interface.h`).

## Concrete Code-Level Evidence for Separation
Trying to unify vendor intrinsics inside `ir/gpu` would create severe leaky abstractions:
1. **Asynchronous Data Movement**: A100 uses `cp.async` + `ldmatrix`; H100/H200/B200 use single-thread `CUtensorMap` TMA with `mbarrier` phase parity and 2×1 cluster multicast; CDNA1 uses 2-step Global→VGPR→LDS staging; CDNA2/CDNA3 use `__builtin_amdgcn_raw_buffer_load_lds`.
2. **Accumulator Storage & Register Files**: Hopper uses dynamic `setmaxnreg.dec`/`inc` register redistribution across producer/consumer warpgroups; Blackwell moves FP32 accumulators out of registers into dedicated 256 KB/SM `AddressSpace::kTensorMemory` (`tcgen05.alloc`/`tcgen05.ld`); CDNA1 has split 256 VGPR + 256 AGPR requiring `v_accvgpr_read_b32`; CDNA2/3 have a unified 512 VGPR+AGPR file.
3. **Instruction Scheduling**: AMD CDNA requires explicit compiler scheduling barriers (`__builtin_amdgcn_sched_group_barrier` masks `0x020`/`0x100`/`0x008`) to interleave VMEM/DS/MFMA on 64-lane wavefronts, plus 8-XCD tile swizzling on MI300X (`gfx942`) — concepts that have no equivalent in PTX.

## Consequences
- **Positive**: Middle-end passes (`compiler/`) stay 100% vendor-agnostic and reusable across all 7 GPUs.
- **Positive**: Adding future targets (e.g., NVIDIA Rubin, AMD CDNA4 `gfx950`) only requires adding a `TargetArch` entry and backend lowering rule without touching existing dialects.
- **Trade-off**: NVIDIA and AMD maintain separate `cuda_codegen.cpp` and `hip_codegen.cpp` emitters, mitigated by sharing `CEmitter`, `build_gemm_kernel_signature()`, `generate_host_stub()`, and `EpilogueVisitorTree::emit_device_lines()`.
