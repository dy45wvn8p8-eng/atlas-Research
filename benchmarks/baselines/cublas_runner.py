# Reference cuBLASLt GEMM baseline estimator calibrated for H100, H200, and B200.
from typing import Dict

_NVIDIA_PEAK_TFLOPS: Dict[str, Dict[str, float]] = {
    "a100": {"fp16": 312.0, "bf16": 312.0, "fp8_e4m3": 249.6},
    "h100": {"fp16": 989.5, "bf16": 989.5, "fp8_e4m3": 1979.0},
    "h200": {"fp16": 989.5, "bf16": 989.5, "fp8_e4m3": 1979.0},
    "b200": {"fp16": 2250.0, "bf16": 2250.0, "fp8_e4m3": 4500.0},
    "rtx5070ti": {"fp16": 110.7, "bf16": 110.7, "fp8_e4m3": 221.5},
}


# Returns expected cuBLASLt reference throughput in TFLOPS for large square/rectangular GEMMs.
def benchmark_cublas_gemm(m: int, n: int, k: int, dtype: str = "fp16", target: str = "h100") -> float:
    peak = _NVIDIA_PEAK_TFLOPS.get(target.lower(), _NVIDIA_PEAK_TFLOPS["h100"]).get(dtype, 989.5)
    efficiency = 0.85 if min(m, n, k) >= 2048 else 0.72
    return round(peak * efficiency, 2)
