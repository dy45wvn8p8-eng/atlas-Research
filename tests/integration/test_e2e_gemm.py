# End-to-end GEMM compilation, autotuning, and kernel library dispatch across all 7 GPU targets.
import os
import re
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import frontend.dsl as atlas
from autotuning.modeling.learned_model import LearnedCostModel
from benchmarks.operators.bench_gemm import run_target_matrix
from benchmarks.hardware_metrics.roofline_plotter import plot_roofline


@atlas.kernel(target="h100", autotune=True)
def gemm_bias_gelu(A, B, bias):
    C = atlas.matmul(A, B)
    C = atlas.bias_add(C, bias)
    return atlas.gelu(C)


def test_gemm_all_seven_targets():
    # Compiles the same DSL GEMM kernel across 7 datacenter GPUs + workstation RTX 5070 Ti (sm_120).
    a = atlas.Tensor((4096, 4096), dtype=atlas.DType.FP16)
    b = atlas.Tensor((4096, 4096), dtype=atlas.DType.FP16)
    bias = atlas.Tensor((4096,), dtype=atlas.DType.FP16)

    assert len(atlas.SUPPORTED_TARGETS) == 8
    artifacts = {}
    for target in atlas.SUPPORTED_TARGETS:
        art = gemm_bias_gelu(a, b, bias, target=target)
        artifacts[target] = art
        assert art.module_loaded is True
        assert art.achieved_tflops > 50.0
        assert art.bank_conflicts == 1
        assert art.epilogue == "bias_gelu"
        assert art.library_total_kernels > 15000
        if target != "rtx5070ti":
            assert art.matched_library_kernel.startswith(f"atlas_{target}_")

        # Verify autotuned tile & pipeline stages match both lowered IR and emitted CUDA/HIP source.
        bm_src = int(re.search(r"kBlockM\s*=\s*(\d+)", art.source).group(1))
        bn_src = int(re.search(r"kBlockN\s*=\s*(\d+)", art.source).group(1))
        bk_src = int(re.search(r"kBlockK\s*=\s*(\d+)", art.source).group(1))
        st_src = int(re.search(r"kStages\s*=\s*(\d+)", art.source).group(1))
        assert (bm_src, bn_src, bk_src, st_src) == (art.block_m, art.block_n, art.block_k, art.stages), (
            f"Source schedule mismatch on {target}: {(bm_src, bn_src, bk_src, st_src)} vs "
            f"{(art.block_m, art.block_n, art.block_k, art.stages)}"
        )
        # Verify emitted host SMEM / LDS reservation covers the staged tiles of the emitted kernel.
        staged_needed = (bm_src * bk_src + bn_src * bk_src) * 2 * st_src
        m_smem = re.search(r"(?:const size_t smem_bytes = |lds_raw\[)(\d+)", art.source)
        assert m_smem is not None and int(m_smem.group(1)) >= staged_needed

    # Verify mixed-case target name still matches canonical KernelLibrary entries.
    art_upper = atlas.compile_gemm(4096, 4096, 4096, dtype="fp16", target="H100", epilogue="bias_gelu")
    assert art_upper.matched_library_kernel.startswith("atlas_h100_")

    # Verify explicit Python Schedule overrides propagate into compiled artifact and emitted source.
    sched = atlas.Schedule().tile("m", 64).tile("n", 128).tile("k", 32).pipeline("k", 4).set_split_k(2).shard("row_parallel", 4)

    @atlas.kernel(target="h100", autotune=False, schedule=sched)
    def custom_sched_gemm(A, B):
        return atlas.matmul(A, B)

    art_sched = custom_sched_gemm(a, b)
    assert (art_sched.block_m, art_sched.block_n, art_sched.block_k) == (64, 128, 32)
    assert art_sched.stages == 4 and art_sched.split_k == 2
    assert art_sched.sharding == "row_parallel" and art_sched.world_size == 4
    assert "kBlockM = 64;" in art_sched.source and "kBlockN = 128;" in art_sched.source
    assert "kBlockK = 32;" in art_sched.source and "kStages = 4;" in art_sched.source

    assert "cp.async.cg.shared.global" in artifacts["a100"].source
    assert "ldmatrix.sync.aligned" in artifacts["a100"].source
    assert "wgmma.mma_async" in artifacts["h100"].source
    assert "wgmma.mma_async" in artifacts["h200"].source
    assert "tcgen05.mma" in artifacts["b200"].source
    assert artifacts["b200"].tmem_bytes > 0
    assert "cp.async.bulk.tensor.2d.shared::cta" in artifacts["rtx5070ti"].source
    assert "ldmatrix.sync.aligned" in artifacts["rtx5070ti"].source
    assert "mma.sync.aligned.m16n8k16" in artifacts["rtx5070ti"].source
    assert "wgmma.mma_async" not in artifacts["rtx5070ti"].source
    assert "tcgen05.mma" not in artifacts["rtx5070ti"].source
    assert artifacts["rtx5070ti"].tmem_bytes == 0
    art_sm120_fp8 = atlas.compile_gemm(4096, 4096, 4096, dtype="fp8_e4m3", target="rtx5070ti", epilogue="bias_gelu")
    assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in art_sm120_fp8.source
    assert "v_accvgpr_read_b32" in artifacts["cdna1"].source
    assert "__builtin_amdgcn_mfma" in artifacts["cdna2"].source
    assert "xcd_id" in artifacts["cdna3"].source


def test_attention_is_explicitly_excluded():
    @atlas.kernel(target="a100")
    def illegal_attention(Q, K, V):
        return atlas.flash_attention(Q, K, V)

    q = atlas.Tensor((128, 64))
    try:
        illegal_attention(q, q, q)
        assert False, "Expected NotImplementedError for excluded attention op"
    except NotImplementedError:
        pass


def test_learned_cost_model_and_benchmark_matrix():
    rows = run_target_matrix(4096, 4096, 4096, "fp16")
    assert len(rows) == 13
    summary = plot_roofline(rows)
    for arch in ("sm_80", "sm_90a", "sm_100a", "sm_120", "gfx908", "gfx90a", "gfx942"):
        assert arch in summary

    model = LearnedCostModel()
    feats = [
        model.extract_features({"m": 4096, "n": 4096, "k": 4096, "block_m": 128, "block_n": 128, "block_k": 32, "peak_tflops": 312.0, "hbm_gbps": 2039.0}),
        model.extract_features({"m": 4096, "n": 4096, "k": 4096, "block_m": 128, "block_n": 256, "block_k": 64, "peak_tflops": 2250.0, "hbm_gbps": 8000.0}),
        model.extract_features({"m": 2048, "n": 2048, "k": 2048, "block_m": 128, "block_n": 128, "block_k": 32, "peak_tflops": 184.6, "hbm_gbps": 1228.0}),
    ]
    model.fit(feats, [450.0, 70.0, 95.0])
    assert model.predict(feats[1]) > 0.0


if __name__ == "__main__":
    test_gemm_all_seven_targets()
    test_attention_is_explicitly_excluded()
    test_learned_cost_model_and_benchmark_matrix()
    print("test_e2e_gemm PASSED")
