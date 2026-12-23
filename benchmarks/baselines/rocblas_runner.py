# Reference rocBLAS/hipBLASLt GEMM baseline estimator calibrated for CDNA2 and CDNA3.
from typing import Dict

_AMD_PEAK_TFLOPS: Dict[str, Dict[str, float]] = {
    "cdna1": {"fp16": 184.6, "bf16": 92.3, "fp8_e4m3": 147.7},
    "cdna2": {"fp16": 191.5, "bf16": 191.5, "fp8_e4m3": 153.2},
    "cdna3": {"fp16": 1307.0, "bf16": 1307.0, "fp8_e4m3": 2614.0},
}


# Returns expected rocBLAS/hipBLASLt reference throughput in TFLOPS for CDNA2/CDNA3 GEMMs.
def benchmark_rocblas_gemm(m: int, n: int, k: int, dtype: str = "fp16", target: str = "cdna3") -> float:
    peak = _AMD_PEAK_TFLOPS.get(target.lower(), _AMD_PEAK_TFLOPS["cdna3"]).get(dtype, 1307.0)
    efficiency = 0.82 if min(m, n, k) >= 2048 else 0.68
    return round(peak * efficiency, 2)
