# Performance Cost Model Formulation (Code-Grounded Derivation)

> **Hardware Verification Notice**: All outputs from `AnalyticalRooflineModel` and `LearnedCostModel` in this repository are **unverified analytical estimates (`ESTIMATED_MODEL`)** that have **not yet been calibrated or validated against physical GPU hardware measurements (`MEASURED_HW`)**.

## 1. Analytical Roofline + Pipeline + Scale-Out Model (`autotuning/modeling/analytical_roofline.cpp`)

`AnalyticalRooflineModel::evaluate_gemm(spec, cfg, target)` evaluates any candidate GEMM configuration in ~1 microsecond on host CPU and produces a full `CostBreakdown`:

### Step 1 — Hardware Feasibility Gate
Calls `estimate_memory_footprint(spec, cfg.to_schedule(spec, target), target)`. If SMEM/LDS, TMEM, register, or thread limits are exceeded, returns `feasible = false` (`total_us = 1e18`), enabling deterministic search-space pruning.

### Step 2 — Distributed Sharding & Tile Scheduler Wave Efficiency
1. Calls `plan_distributed_gemm(spec, target)` to obtain per-rank `(local_m, local_n, local_k)`, `estimated_comm_us`, and Flux `comm_overlap_ratio`.
2. Calls `plan_tile_scheduler(...)` (`compiler/scheduling/tile_scheduler.h`) to compute `wave_eff` (accounting for Stream-K's `0.96` trailing-wave balance or Persistent XCD swizzling) and `fixup_workspace_bytes`.

### Step 3 — Effective HBM Traffic Model
Accounts for block-level tile reuse in SMEM/LDS, cluster multicast / MI300X 8-XCD reuse, and L2/Infinity Cache residency:
```math
\text{reuse}_A = \max\!\left(1, \frac{B_N}{16}\right), \qquad \text{reuse}_B = \max\!\left(1, \frac{B_M}{16}\right)
```
```math
g_{\text{mcast}} = \begin{cases} 0.85 & \text{if } \text{cluster}_M > 1 \lor \text{xcd\_swizzle} \\ 1.00 & \text{otherwise} \end{cases}, \qquad g_{\text{L2}} = \begin{cases} 0.82 & \text{if } \text{LLC} > 0\text{ (CDNA3)} \\ 0.80 & \text{if } \text{L2} \ge 100\text{ MB (B200)} \\ 0.90 & \text{otherwise} \end{cases}
```
```math
\text{HBM\_bytes} = \left[m k b_{\text{in}}\!\left(1 + \frac{1}{\text{reuse}_A}\right) + k n b_{\text{in}}\!\left(1 + \frac{1}{\text{reuse}_B}\right)\right] g_{\text{mcast}} g_{\text{L2}} + m n b_{\text{out}} \cdot \text{split\_k}
```

### Step 4 — Architecture Compute Efficiency
Starting from `arch_eff = 0.84` on `peak_tflops = target.peak_tflops_for_dtype(in_bytes, is_bf16)`:
- `+0.05` if `warp_specialized && target.supports_warp_specialization` (H100/H200/B200)
- `+0.04` if `use_tmem && target.supports_tcgen05` (B200 TMEM offload)
- `+0.03` if `use_lds_direct_load && target.supports_direct_global_to_lds` (CDNA2/CDNA3)
- `-0.04` on CDNA1 (`gfx908`, VGPR-staged LDS + split AGPR readback overhead)
- `×0.72` penalty if `swizzle_bits == 0` (unmitigated SMEM/LDS bank conflicts)
- `×0.80` penalty if `!target.supports_native_fp8 && in_bytes == 1` (A100/CDNA1/CDNA2 FP8→FP16 software upcast)
- Clamped by `min(0.95, arch_eff) * max(0.25, wave_eff)`.

### Step 5 — Multi-Stage Pipeline Overlap & Collective Combination
```math
T_{\text{compute}} = \frac{2 m n k}{\text{eff\_tflops} \cdot 10^6}, \qquad T_{\text{memory}} = \frac{\text{HBM\_bytes}}{BW_{\text{HBM}} \cdot 10^3}
```
```math
\rho_{\text{pipe}} = \min(0.92,\ 0.45 + 0.14 \cdot \text{stages})
```
```math
T_{\text{kernel}} = \max(T_{\text{compute}}, T_{\text{memory}}) + (1 - \rho_{\text{pipe}}) \cdot \min(T_{\text{compute}}, T_{\text{memory}}) + T_{\text{fixup}}
```
- For serialized collectives (`row_parallel`, `column_parallel`, `summa_2d`): $`T_{\text{total}} = T_{\text{kernel}} + T_{\text{comm}}`$.
- For Flux-overlapped collectives (`fused_ag_gemm` $`\rho_c = 0.72`$`, `fused_gemm_rs` `$`\rho_c = 0.75`$):
  ```math
  T_{\text{total}} = \max(T_{\text{kernel}}, T_{\text{comm}}) + (1 - \rho_c) \cdot \min(T_{\text{kernel}}, T_{\text{comm}})
  ```

---

## 2. Learned Cost Predictor (`autotuning/modeling/learned_model.py`)

`LearnedCostModel` provides a zero-dependency pure-Python L2 Ridge Regressor solving normal equations $`(X^\top X + \lambda I) w = X^\top y`$ via pivoted Gaussian elimination over a 10-element feature vector (`extract_features()`):
1. $`\log_2(\text{local\_flops})`$
2. $`\log_2(B_M \cdot B_N)`$
3. $`\log_2(B_K)`$
4. $`\text{stages} / 6.0`$
5. $`\text{split\_k} / 4.0`$
6. `warp_specialized` indicator
7. `use_tmem` indicator
8. `xcd_swizzle` indicator
9. Ideal compute term $`\text{flops} / (\text{peak\_tflops} \cdot 10^6)`$
10. Ideal HBM term $`(MK + KN + MN) / (BW_{\text{HBM}} \cdot 10^3)`$

---

## 3. Model Assumptions vs. Physical Hardware Reality (Glass-Box Audit)

Under the Glass-Box philosophy (`docs/architecture/glassbox_pareto_compiler.md`), all outputs of `AnalyticalRooflineModel` are explicitly tagged **`ESTIMATED_MODEL`**. **No physical GPU hardware validation (`MEASURED_HW`) has been performed yet**, and the following runtime phenomena require future on-device measurement:
1. **Post-PTXAS / LLVM Register Spilling**: Static `registers_per_thread` approximates live accumulator count; actual backend instruction scheduling may spill to local memory.
2. **Clock Throttling & Power Caps**: Sustained Tensor Core FP8/FP16 execution can drop SMs below boost clock under TDP limits.
3. **Interconnect Congestion & Topology**: NVLink/xGMI ring latency assumes balanced intra-node links without PCIe hop degradation.
4. **Tail Matrix Alignment**: Non-multiple-of-128 `(M, N, K)` shapes incur partial-tile predication overhead beyond pure wave quantization.
