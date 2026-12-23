# Built-in GEMM, fused epilogue, and extensible tensor primitives (attention excluded).
from typing import Tuple
from frontend.dsl.tensor import DType, Tensor


# Performs symbolic matrix multiplication C = A @ B.
def matmul(lhs: Tensor, rhs: Tensor) -> Tensor:
    if len(lhs.shape.dims) != 2 or len(rhs.shape.dims) != 2:
        raise ValueError("matmul expects 2D tensors")
    m, k1 = lhs.shape.dims
    k2, n = rhs.shape.dims
    if k1 != k2:
        raise ValueError(f"Incompatible contraction dims: {k1} != {k2}")
    out_dtype = DType.FP16 if lhs.dtype in (DType.FP8_E4M3, DType.FP8_E5M2) else lhs.dtype
    return Tensor((m, n), dtype=out_dtype)


# Adds a 1D column bias vector eligible for fusion into the GEMM output store.
def bias_add(x: Tensor, bias: Tensor) -> Tensor:
    return Tensor(x.shape.dims, dtype=x.dtype)


# Applies fused elementwise ReLU activation to a GEMM tile output.
def relu(x: Tensor) -> Tensor:
    return Tensor(x.shape.dims, dtype=x.dtype)


# Applies fused elementwise GELU activation to a GEMM tile output.
def gelu(x: Tensor) -> Tensor:
    return Tensor(x.shape.dims, dtype=x.dtype)


# Adds a residual tensor in-place during the GEMM epilogue store.
def residual_add(x: Tensor, residual: Tensor) -> Tensor:
    return Tensor(x.shape.dims, dtype=x.dtype)


# Extensible reduction and broadcast hooks retained for Split-K and future operators.
def reduce_sum(x: Tensor, axis: int = -1) -> Tensor:
    dims = list(x.shape.dims)
    dims.pop(axis)
    return Tensor(tuple(dims) if dims else (1,), dtype=x.dtype)


def reduce_max(x: Tensor, axis: int = -1) -> Tensor:
    dims = list(x.shape.dims)
    dims.pop(axis)
    return Tensor(tuple(dims) if dims else (1,), dtype=x.dtype)


def broadcast(x: Tensor, shape: Tuple[int, ...]) -> Tensor:
    return Tensor(shape, dtype=x.dtype)
