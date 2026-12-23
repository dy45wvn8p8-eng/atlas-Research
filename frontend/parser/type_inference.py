# Performs static shape, layout, and element dtype validation for GEMM kernels.
from dataclasses import dataclass
from typing import Dict, Tuple
from frontend.dsl.tensor import DType, Tensor


@dataclass
class InferredGemmGeometry:
    m: int
    n: int
    k: int
    input_dtype: DType
    output_dtype: DType


class TypeInferenceEngine:
    # Infers output GEMM shape and validates contraction compatibility across operands.
    def infer_matmul(self, lhs: Tensor, rhs: Tensor) -> Tensor:
        if len(lhs.shape.dims) != 2 or len(rhs.shape.dims) != 2:
            raise ValueError(f"Expected 2D tensors for GEMM, got {lhs.shape.dims} and {rhs.shape.dims}")
        m, k_lhs = lhs.shape.dims
        k_rhs, n = rhs.shape.dims
        if k_lhs != k_rhs:
            raise ValueError(f"Inner GEMM dimension mismatch: {k_lhs} vs {k_rhs}")
        if lhs.dtype != rhs.dtype:
            raise ValueError(f"Mixed input dtypes unsupported without cast: {lhs.dtype} vs {rhs.dtype}")
        out_dtype = DType.FP16 if lhs.dtype in (DType.FP8_E4M3, DType.FP8_E5M2) else lhs.dtype
        return Tensor((m, n), dtype=out_dtype)

    # Validates full kernel argument bindings including optional bias or residual tensors.
    def infer_kernel_geometry(self, arg_tensors: Dict[str, Tensor], lhs_name: str,
                              rhs_name: str, bias_name: str = "") -> InferredGemmGeometry:
        if lhs_name not in arg_tensors or rhs_name not in arg_tensors:
            raise KeyError(f"Missing GEMM operands '{lhs_name}' or '{rhs_name}'")
        lhs = arg_tensors[lhs_name]
        rhs = arg_tensors[rhs_name]
        out = self.infer_matmul(lhs, rhs)
        m, n = out.shape.dims
        k = lhs.shape.dims[1]
        if bias_name and bias_name in arg_tensors:
            bias_dims = arg_tensors[bias_name].shape.dims
            if bias_dims not in ((n,), (1, n)):
                raise ValueError(f"Bias shape {bias_dims} incompatible with output columns N={n}")
        return InferredGemmGeometry(m=m, n=n, k=k, input_dtype=lhs.dtype, output_dtype=out.dtype)
