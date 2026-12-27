# ADR 005: Hopper `wgmma` and Blackwell `tcgen05` PTX ISA Compliance Fixes

## Status
Accepted & Implemented (Offline `nvcc 13.2 -cubin` / `ptxas` Verified; Physical Datacenter GPU Execution Pending)

## Context
During local pre-cloud verification using **CUDA Toolkit 13.2 (`nvcc 13.2`, `ptxas`)**, compiling emitted NVIDIA kernels with `nvcc -cubin` across all four NVIDIA targets (`sm_80`, `sm_90a`, `sm_100a`) succeeded for Ampere A100 (`sm_80`), but failed during `ptxas` assembly on Hopper (`h100`/`h200`, `sm_90a`) and Blackwell (`b200`, `sm_100a`) in both dynamic codegen (`backends/nvidia/codegen/`) and the generated kernel shards (`tools/kernel_library_generator.py` → `generated/nvidia/`).

---

## Problems Identified & Exact Fixes

### 1. Hopper `wgmma.mma_async` Accumulator Vector Length Mismatch (`sm_90a`)
- **Error Observed**:
  `ptxas error : Argument vector size mismatch for instruction 'wgmma.mma_async with floating point types'`
- **Root Cause**:
  `backends/nvidia/codegen/mma_emitter.cpp`, `cuda_codegen.cpp`, and `tools/kernel_library_generator.py` emitted `wgmma.mma_async.sync.aligned.m64n128k16` / `m64n256k16` with only 4 FP32 accumulator registers (`float acc[4]`, `{%0,%1,%2,%3}`). Per the PTX ISA, a 128-thread warpgroup `m64nNkK` FP32-accumulate instruction requires `(64 * N) / 128 = N / 2` FP32 registers per thread (`64` registers for `N=128`, `128` registers for `N=256`).
- **Resolution**:
  - Dynamically compute `acc_regs = N / 2` in `mma_emitter.cpp`, `cuda_codegen.cpp`, and `tools/kernel_library_generator.py`.
  - Declare `float acc[acc_regs] = {0.0f};` and emit all `acc_regs` `"+f"(acc[i])` operands in the `wgmma.mma_async` inline PTX template.

### 2. Hopper `wgmma.mma_async` FP8 Immediate Operand Count (`sm_90a`)
- **Error Observed**:
  `ptxas error : Arguments mismatch for instruction 'wgmma.mma_async'` on `fp8_e4m3` and `fp8_e5m2`.
- **Root Cause**:
  FP16/BF16 SS-mode `wgmma.mma_async` takes 5 trailing immediates (`scale-d, imm-scale-a, imm-scale-b, trans-a, trans-b`), whereas FP8 (`e4m3`/`e5m2`) WGMMA omits `trans-a`/`trans-b` and accepts only 3 trailing immediates (`scale-d, imm-scale-a, imm-scale-b`).
- **Resolution**:
  Emit `, 1, 1, 1;` for FP8 (`e4m3`/`e5m2`) and `, 1, 1, 1, 0, 0;` for FP16/BF16 in both `mma_emitter.cpp` and `tools/kernel_library_generator.py`.

### 3. Blackwell `tcgen05.mma` Predicate Operand & TMEM Lifecycle (`sm_100a`)
- **Error Observed**:
  `ptxas error : Arguments mismatch for instruction 'tcgen05.mma'` on `fp16`, `bf16`, `fp8_e4m3`, and `fp8_e5m2`.
- **Root Cause**:
  - In PTX ISA 8.7+, the 5th operand (`enable-input-d`) of `tcgen05.mma.cta_group::2.kind::{f16,f8f6f4}` must be a **predicate register (`.reg .pred`)**, not a 32-bit GPR (`"r"(scale_d)`).
  - Additionally, `cuda_codegen.cpp` and `kernel_library_generator.py` passed `&mbar_empty[0]` / `&mbar_full[0]` as the `tcgen05.alloc` destination (overwriting an mbarrier slot), left `tmem_acc_addr = 0`, and omitted `tcgen05.wait::ld.sync.aligned` and `tcgen05.dealloc`.
- **Resolution**:
  - Wrapped `tcgen05.mma` in a scoped PTX predicate block:
    `{ .reg .pred p; setp.ne.u32 p, %4, 0; tcgen05.mma.cta_group::2.<kind> [%0], %1, %2, %3, p; }`
  - Added dedicated `__shared__ uint32_t tmem_base;` for `tcgen05.alloc`, loaded `tmem_acc_addr = tmem_base`, and emitted `tcgen05.wait::ld.sync.aligned;` followed by `tcgen05.dealloc.cta_group::2.sync.aligned.b32` after `tcgen05.ld`.
  - Regenerated `generated/` via `tools/kernel_library_generator.py` (preserving 16,896 kernel entries; total generated LOC updated to 1,177,300).

---

## Local Verification Results (`nvcc 13.2 -cubin`)

> **Verification Scope Notice**: The checks below verify offline CUDA C++ → PTX → SASS CUBIN assembly via `nvcc 13.2 -cubin` (`ptxas`) on a local workstation. They do **not** verify runtime execution, memory-addressing correctness, or numerical accuracy on physical A100/H100/H200/B200 GPUs.

| Target | Arch | Dynamic Codegen (`atlas.compile_gemm`, `fp16`/`bf16`/`fp8_e4m3`/`fp8_e5m2`) | Generated Shards (`generated/nvidia/`, representative dtype shards) |
| :--- | :--- | :--- | :--- |
| **A100** | `sm_80` | **4 / 4 PASS** (CUBIN 8,608–8,864 B) | **3 / 3 PASS** (CUBIN 7,072–7,328 B) |
| **H100** | `sm_90a` | **4 / 4 PASS** (CUBIN 11,784–11,912 B) | **4 / 4 PASS** (CUBIN 12,424–12,552 B) |
| **H200** | `sm_90a` | **4 / 4 PASS** (CUBIN 11,784–11,912 B) | **4 / 4 PASS** (CUBIN 12,040–12,168 B) |
| **B200** | `sm_100a` | **4 / 4 PASS** (CUBIN 20,216–20,344 B) | **4 / 4 PASS** (CUBIN 21,840–21,968 B) |

All host C++ unit tests (`ctest` 10/10) and Python integration tests (3/3) continue to pass with `-Wall -Wextra`.
