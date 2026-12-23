# Defines symbolic Tensor types, shapes, strides, layouts, and scalar dtypes.
from enum import Enum
from typing import Tuple


class DType(Enum):
    # Supported Tensor Core and Matrix Core element types.
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"
    FP8 = "fp8_e4m3"
    INT4 = "int4"


class Layout(Enum):
    ROW_MAJOR = "row_major"
    COL_MAJOR = "col_major"


class Shape:
    def __init__(self, dims: Tuple[int, ...]):
        self.dims = tuple(dims)

    def __repr__(self) -> str:
        return f"Shape({self.dims})"


class Tensor:
    # Value-semantic tensor descriptor used for DSL tracing and static GEMM shape checks.
    def __init__(self, shape: Tuple[int, ...], dtype: DType = DType.FP16,
                 strides: Tuple[int, ...] = (), layout: Layout = Layout.ROW_MAJOR):
        self.shape = Shape(shape)
        self.dtype = dtype
        self.layout = layout
        self.strides = strides if strides else self._compute_strides(self.shape.dims, layout)

    @staticmethod
    def _compute_strides(dims: Tuple[int, ...], layout: Layout) -> Tuple[int, ...]:
        if not dims:
            return ()
        if layout == Layout.ROW_MAJOR:
            out = [1] * len(dims)
            for i in range(len(dims) - 2, -1, -1):
                out[i] = out[i + 1] * dims[i + 1]
            return tuple(out)
        out = [1] * len(dims)
        for i in range(1, len(dims)):
            out[i] = out[i - 1] * dims[i - 1]
        return tuple(out)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        from frontend.dsl.ops import matmul
        return matmul(self, other)
