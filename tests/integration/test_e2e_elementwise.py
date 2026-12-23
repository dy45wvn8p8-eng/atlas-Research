# End-to-end validation of fused GEMM epilogue variants and static shape inference.
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import frontend.dsl as atlas


@atlas.kernel(target="cdna3")
def gemm_bias_relu(A, B, bias):
    out = A @ B
    out = atlas.bias_add(out, bias)
    return atlas.relu(out)


@atlas.kernel(target="b200")
def gemm_residual(A, B, res):
    out = atlas.matmul(A, B)
    return atlas.residual_add(out, res)


def test_epilogue_fusion_and_shape_checks():
    a = atlas.Tensor((2048, 4096), dtype=atlas.DType.BF16)
    b = atlas.Tensor((4096, 2048), dtype=atlas.DType.BF16)
    bias = atlas.Tensor((2048,), dtype=atlas.DType.BF16)
    res = atlas.Tensor((2048, 2048), dtype=atlas.DType.BF16)

    art_relu = gemm_bias_relu(a, b, bias)
    assert art_relu.epilogue == "bias_relu" and "fmaxf" in art_relu.source

    art_res = gemm_residual(a, b, res)
    assert art_res.epilogue == "residual_add" and "tcgen05.mma" in art_res.source

    # Verify static shape mismatch is caught prior to C++ backend invocation.
    bad_b = atlas.Tensor((1024, 2048), dtype=atlas.DType.BF16)
    try:
        gemm_bias_relu(a, bad_b, bias)
        assert False, "Expected ValueError for mismatched GEMM contraction axis"
    except ValueError:
        pass


if __name__ == "__main__":
    test_epilogue_fusion_and_shape_checks()
    print("test_e2e_elementwise PASSED")
