# Memory Hierarchy Abstraction (Code-Grounded Specification)

> **Hardware Verification Notice**: Hardware budgets in Section 2 are theoretical vendor datasheet specifications, and the footprint/occupancy equations in Section 3 are static analytical estimates (`ESTIMATED_MODEL`) not yet validated against physical GPU `ptxas`/LLVM register counts or hardware occupancy counters.

## 1. Address Space Enumeration (`ir/gpu/address_space.h`)

ATLAS explicitly models five physical GPU address spaces:

| Enum Value | IR Name | Physical Backing | Alignment | Typical Usage in GEMM |
| :--- | :--- | :--- | ---: | :--- |
| `AddressSpace::kGlobal` | `global` | HBM2 / HBM2e / HBM3 / HBM3e | 256 B | Input `A`, `B`, `C`, `bias`, output `D`, Stream-K/Split-K fixup workspace |
| `AddressSpace::kShared` | `shared` | NVIDIA Shared Memory / AMD LDS | 128 B | Multi-stage double/ring-buffered `smem_A`, `smem_B`, TMA `mbarrier` array |
| `AddressSpace::kLocal` | `local` | NVIDIA RF / AMD VGPR + AGPR | 16 B | Warp/wavefront matrix fragments and FP32 accumulators (A100, H100, H200, CDNA1/2/3) |
| `AddressSpace::kConstant` | `constant` | Constant cache / `__grid_constant__` | 64 B | TMA `CUtensorMap` descriptors and scalar kernel parameters |
| `AddressSpace::kTensorMemory` | `tmem` | Blackwell per-SM Tensor Memory (256 KB/SM) | 16 B | B200 `tcgen05.mma` FP32 accumulator tiles (`acc_tmem`), offloading register pressure |

---

## 2. Architecture-Specific Memory Budgets (`sm_arch.h` & `gfx_arch.h`)

| Target | Usable SMEM/LDS per Block | TMEM per SM | Register File per CU/SM | L2 / LLC Cache | HBM Capacity & BW |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **A100 (`sm_80`)** | 166,912 B (163 KB) | 0 | 65,536 × 32b (255/thr) | 40 MB L2 | 80 GB HBM2e @ 2,039 GB/s |
| **H100 (`sm_90a`)** | 232,448 B (227 KB) | 0 | 65,536 × 32b (255/thr) | 50 MB L2 | 80 GB HBM3 @ 3,350 GB/s |
| **H200 (`sm_90a`)** | 232,448 B (227 KB) | 0 | 65,536 × 32b (255/thr) | 50 MB L2 | 141 GB HBM3e @ 4,800 GB/s |
| **B200 (`sm_100a`)** | 232,448 B (227 KB) | **262,144 B (256 KB)** | 65,536 × 32b (255/thr) | 126 MB L2 | 192 GB HBM3e @ 8,000 GB/s |
| **CDNA1 (`gfx908`)** | 65,536 B (64 KB) | 0 | **Split** 256 VGPR + 256 AGPR | 8 MB L2 | 32 GB HBM2 @ 1,228 GB/s |
| **CDNA2 (`gfx90a`)** | 65,536 B (64 KB) | 0 | Unified 512 (VGPR+AGPR) | 8 MB L2/GCD | 64 GB HBM2e @ 1,638 GB/s |
| **CDNA3 (`gfx942`)** | 65,536 B (64 KB) | 0 | Unified 512 (VGPR+AGPR) | 32 MB L2 + **256 MB LLC** | 192 GB HBM3 @ 5,300 GB/s |

---

## 3. Static Memory Footprint & Occupancy Model (`compiler/analysis/memory_footprint.cpp`)

`estimate_memory_footprint(spec, sched, target)` computes exact hardware feasibility before lowering or autotuning evaluates a candidate:

1. **Staged Element Width (FP8 Upcast Guard)**:
   - On targets with `supports_native_fp8 == false` (**A100, CDNA1, CDNA2**), 1-byte FP8 inputs are staged as 2-byte FP16 in SMEM/LDS:
     ```math
     \text{staged\_bytes} = \begin{cases} 2 & \text{if } \neg \text{native\_fp8} \land \text{elem\_bytes} = 1 \\ \text{elem\_bytes} & \text{otherwise} \end{cases}
     ```
2. **128-Byte Aligned Stage & Ring Buffer Footprint**:
   ```math
   \text{stage\_bytes} = \left\lceil \frac{(B_M B_K + B_N B_K) \cdot \text{staged\_bytes}}{128} \right\rceil \times 128
   ```
   ```math
   \text{shared\_mem\_bytes} = \text{stage\_bytes} \times \text{stages} + (\text{use\_tma} ? 64 \cdot \text{stages} : 0)
   ```
3. **Blackwell TMEM vs Register Accumulators**:
   - When `sched.use_tmem && target.tensor_memory_bytes_per_sm > 0` (**B200**):
     - `tmem_bytes = block_m * block_n * 4` (FP32 accumulators stored in TMEM)
     - `registers_per_thread = 128` (register file freed from accumulator tile)
   - Otherwise:
     - Consumer threads exclude the 128-thread TMA producer warpgroup when `warp_specialized` is active.
     - `registers_per_thread = (block_m * block_n) / consumer_threads + 48`.
4. **Hardware Feasibility & Occupancy**:
   - `fits_hardware` requires all four bounds simultaneously:
     `shared_mem_bytes <= max_shared_mem_per_block`, `tmem_bytes <= tensor_memory_bytes_per_sm`, `registers_per_thread <= max_registers_per_thread`, `threads_per_block <= max_threads_per_block`.
   - Active blocks per SM/CU:
     ```math
     \text{active\_blocks} = \min\!\left(\left\lfloor\frac{\text{SMEM}_{\max}}{\text{SMEM}}\right\rfloor,\ \left\lfloor\frac{\text{Regs}_{\text{CU}}}{\text{regs/thr} \cdot \text{threads}}\right\rfloor,\ \left\lfloor\frac{2 \cdot \text{max\_threads}}{\text{threads}}\right\rfloor\right)
     ```

---

## 4. Liveness Analysis & Shared Memory Offset Packing (`liveness_analysis.cpp` + `storage_rewrite.cpp`)

1. **`analyze_buffer_liveness()`** assigns a monotonically increasing program counter (`cursor`) across all nested ops and records `[start_op, end_op, size_bytes, is_shared]` for every `gpu.alloc` SSA value.
2. **`run_storage_rewrite()`** flattens all `AddressSpace::kShared` buffers into one dynamic shared memory byte array (`extern __shared__ __align__(128) uint8_t smem_raw[]`):
   - Each buffer size is rounded up to at least 128-byte alignment (`align_up(bytes, max(128, alignment_bytes))`).
   - If a previously placed buffer has a strictly disjoint live range — `(e_op < prev.start_op) || (s_op > prev.end_op)` — and `prev.size >= bytes`, the new buffer **aliases `prev.offset`** instead of growing `high_water_mark` (verified in `tests/compiler/test_bufferization.cpp`).
   - On TMA targets (`use_tma == true`), aligned `mbarrier` slots (`align_up(stages * 64, 128)`) are appended at the tail of the dynamic SMEM pool.

---

## 5. Data Movement Paths Across All 7 Targets

| Target Generation | Global → Shared/LDS | Shared/LDS → Compute | Accumulator Storage | Bank Conflict Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **A100 (`sm_80`)** | `cp.async.cg.shared.global.L2::128B` (3–4 stages) | `ldmatrix.sync.aligned.m8n8.x4` | Warp registers (`mma.sync`) | 3-bit XOR swizzle (`Swizzle<3,3,3>`) |
| **H100 / H200 (`sm_90a`)** | Producer WG `cp.async.bulk.tensor.2d` + 2×1 cluster multicast + `mbarrier` | Direct SMEM descriptor (`wgmma` SS mode) | Consumer WG registers (`setmaxnreg.inc 232`) | 128B TMA hardware swizzle |
| **B200 (`sm_100a`)** | Producer WG 2nd-gen TMA + 2×1 cluster multicast | Direct SMEM descriptor (`tcgen05.mma`) | **256 KB/SM TMEM** (`tcgen05.alloc` → `tcgen05.ld`) | 128B TMA hardware swizzle |
| **CDNA1 (`gfx908`)** | **2-step Global → VGPR → LDS** (double buffered) | `ds_read_b128` → VGPR | Split **AGPR** (`v_accvgpr_read_b32` in epilogue) | 3-bit XOR LDS swizzle |
| **CDNA2 (`gfx90a`)** | Direct Global-to-LDS (`__builtin_amdgcn_raw_buffer_load_lds`) | `ds_read_b128` → VGPR | Unified VGPR/AGPR | 3-bit XOR LDS swizzle |
| **CDNA3 (`gfx942`)** | Direct Global-to-LDS + **8-XCD tile swizzle** for 256 MB LLC | `ds_read_b128` → VGPR | Unified VGPR/AGPR | 3-bit XOR LDS swizzle |
