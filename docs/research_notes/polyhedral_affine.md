# Polyhedral Affine Analysis, CuTe Layout Algebra & Bank-Conflict Proofs

## 1. Affine Expression Tree & Simplification (`ir/affine/affine_expr.h`)

`AffineExpr` represents immutable integer index expressions over loop dimensions (`d0, d1, ...`) and symbolic runtime parameters (`s0, s1, ...`) with 8 node kinds:
- Leaf nodes: `kDim`, `kSymbol`, `kConstant`
- Binary nodes: `kAdd`, `kMul`, `kFloorDiv`, `kMod`, and `kXor` (bitwise XOR extension for hardware SMEM/LDS swizzling)

### Exact Floor-Division and Modulo Semantics
Unlike C++ truncating `/` and `%`, `AffineExpr::evaluate()` implements mathematical Euclidean floor division and non-negative modulo:
- `floordiv(num, denom)` adjusts `q - 1` whenever `num % denom != 0` and `(num < 0) != (denom < 0)`.
- `mod(num, denom)` adjusts `r + |denom|` whenever `r < 0`.

### Algebraic Simplification Rules (`AffineExpr::simplify()`)
Applied eagerly upon construction of `add`, `mul`, `floor_div`, `mod`, `bit_xor`:
- Constant folding: `const(a) op const(b) → const(a op b)`
- Additive identity: `0 + x → x`, `x + 0 → x`
- Multiplicative identity & annihilator: `1 * x → x`, `0 * x → 0`
- Unit divisor: `x floordiv 1 → x`
- XOR identity: `0 ^ x → x`, `x ^ 0 → x`

---

## 2. CuTe- & Triton-Adapted Layout & Swizzle Algebra (`ir/affine/layout_algebra.h`)

To bridge polyhedral `AffineMap`s with NVIDIA CUTLASS 3.x CuTe tensor core tiling and Triton GPU shared-memory encodings inside a runtime C++17 compiler IR, `layout_algebra.h` models `(Shape, Stride, SwizzleDescriptor)` with strict layering (no dependency on `backends/`; MMA atom selection lives in `backends/common/mma_atom.h`):

### Upstream Attribution
- **NVIDIA CUTLASS 3.x (CuTe, BSD-3-Clause)**: `include/cute/swizzle.hpp` (`Swizzle<BBits, MBase, SShift>`, `yyy_msk`/`zzz_msk`, `abs(SShift) >= BBits`, signed shifts), `include/cute/layout.hpp` & `media/docs/cpp/cute/02_layout_algebra.md` (`coalesce`, `complement`, `composition`, `logical_divide`, `cosize`), `include/cute/atom/mma_traits_sm90_gmma.hpp` (`Swizzle<{0,1,2,3}, 4, 3>` byte atoms), and `include/cute/atom/mma_traits_sm100.hpp` (`ThrID = Layout<_1>` single-thread async issue).
- **OpenAI Triton (MIT)**: `include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td` (`SwizzledSharedEncodingAttr` `vec`/`perPhase`/`maxPhase`/`order`, `NVMMASharedEncodingAttr` `swizzlingByteWidth ∈ {0, 32, 64, 128}`) and `include/triton/Tools/LinearLayout.h` ($`\mathbb{F}_2`$ XOR-linear basis map).

### Core Operations & Invariants
- **Bitwise Swizzle (`SwizzleDescriptor`)**: Defaults to identity `Swizzle<0,0,0>`, supports signed `shift` (right-shift for `S >= 0`, left-shift for `S < 0`), and enforces `abs(S) >= B` plus `M + |S| + B <= 63` (self-inverse involution, no shift UB):
  ```math
  \text{Swizzle}_{B,M,S}(x) = x \oplus \operatorname{shiftr}\!\left(x \mathbin{\&} \bigl((2^B - 1) \ll (M + \max(0, S))\bigr),\; S\right)
  ```
- **Triton ↔ CuTe ↔ NVMMAShared Bridge (`TritonSwizzleSpec`, `NvmmaSwizzleMode`)**: Maps `swizzlingByteWidth ∈ {0, 32, 64, 128}` to byte-level `Swizzle<{0,1,2,3}, 4, 3>` and derives `perPhase > 1` on narrow rows (e.g., 32B CDNA1 BF16 `block_k=16` → `perPhase=4, maxPhase=2, Swizzle<1,3,3>`; 64B A100/CDNA2/CDNA3 FP16 `block_k=32` → `perPhase=2, maxPhase=4, Swizzle<2,3,3>`) so swizzled columns never spill across row boundaries.
- **GF(2) Audit Map (`Gf2LinearMap`)**: Represents $`L(x) = \bigoplus_{i: x_i=1} \text{bases}[i]`$ with XOR Gaussian elimination (`rank_gf2`, `is_bijective`, `is_involution`).
- **Strict CuTe Coalescing (`coalesce()` vs `coalesce_row_major()` vs `is_contiguous()`)**: `coalesce()` strictly preserves CuTe's colexicographic 1D mapping (`L.crd2idx_1d(i)`), fusing `(s0, d0)` and `(s1, d1)` only when `d1 == s0 * d0` (so row-major `(128, 64):(64, 1)` stays rank 2; use `coalesce_row_major()` for lexicographic merging or `is_contiguous()` for span checks).
- **Layout Algebra (`complement`, `composition`, `logical_divide`, `zipped_divide`)**: Implements $`\text{logical\_divide}(L, T) = L \circ (T, \text{complement}(T, |L|))`$, mode-specific tiling rejecting non-divisible extents unless `allow_padding = true`, swizzle-aware `cosize()` (exact prefix max via `max_swizzled_offset()` for `S >= 0`), and `to_affine_map()` lowering consumed directly by `SwizzlingPass`.

---

## 3. Exact 32-Bank Conflict Proof (`ir/affine/affine_map.h` & `compiler/analysis/bank_conflict_analysis.cpp`)

Both NVIDIA Shared Memory and AMD LDS organize on-chip SRAM into **32 banks × 4 bytes/bank** (128 bytes per full bank cycle).

### Simulation Model in `analyze_bank_conflicts()`
For a 128-bit vector load (`ldmatrix.sync.aligned` on NVIDIA or `ds_read_b128` on AMD):
- Each thread reads `words_per_thread = 16 / 4 = 4` consecutive 32-bit bank words.
- One conflict-free hardware phase services `phase_threads = 32 / 4 = 8` threads (`t = 0..7`), issuing $`8 \times 4 = 32`$ words simultaneously.
- Each thread reads row `t` at column `0` (`dims = {t, 0}`), mapping words `base_word + w` (`w = 0..3`) to `bank = word % 32`.
- Conflict way-count equals $`\max_{b \in [0,31]} |\{\text{distinct words hitting bank } b\}|`$.

### Proof: Linear vs. XOR-Swizzled FP16 Tile (`leading_dim = 64`, `elem_bytes = 2`)
1. **Linear Row-Major (`AffineMap::make_row_major_2d(64)`)**:
   - `idx(t, 0) = 64 * t` → `base_byte = 128 * t` → `base_word = 32 * t`.
   - For every `t ∈ [0..7]`, `(32 * t + w) % 32 = w ∈ {0, 1, 2, 3}`.
   - All 8 threads collide on banks `0..3` → **`baseline_conflict_ways = 8`** (8-way bank conflict!).
2. **XOR-Swizzled (`AffineMap::make_swizzled_2d(64, swizzle_bits=3, vec_shift=3)`)**:
   - Formula: `idx(d0, d1) = d0 * 64 + (((d1 floordiv 8) ^ (d0 mod 8)) * 8 + (d1 mod 8))`.
   - At `dims = {t, 0}`: `idx(t, 0) = 64 * t + 8 * (t mod 8)` → `base_word = 32 * t + 4 * t`.
   - Thread `t` occupies banks `{4t, 4t+1, 4t+2, 4t+3} mod 32`:
     - `t=0 → {0..3}`, `t=1 → {4..7}`, ..., `t=7 → {28..31}`.
   - All 32 banks receive exactly 1 unique word → **`swizzled_conflict_ways = 1` (`conflict_free = true`)**.
   - Verified automatically by `SwizzlingPass` and asserted in `tests/compiler/test_dependence.cpp`.

---

## 4. Loop Dependence Legality (`compiler/analysis/dependence_analysis.cpp`)

`analyze_loop_dependences()` inspects `MatmulOp`, `EpilogueOp`, and nested `AffineForOp` loops to verify:
- **Parallelism**: Outer `M` and `N` tile loops carry zero loop-carried RAW/WAR/WAW dependences (`m_parallel = true`, `n_parallel = true`), proving legality of arbitrary grid/block/cluster/XCD swizzling.
- **Reduction Dependence**: Inner `K` loop carries an associative FP32 accumulation dependence (`k_reduction_carried = true`); tiling `K` into `block_k` preserves legality, while parallelizing `K` across CTAs (Split-K / Stream-K) introduces floating-point re-association flagged for numerical verification.
- **Epilogue Fusion**: Valid (`epilogue_fusion_legal = true`) iff a point-wise `EpilogueOp` directly consumes the preceding `MatmulOp` output on the identical `(M, N)` domain without cross-tile spatial reductions.
