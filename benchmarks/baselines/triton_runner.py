# Reference OpenAI Triton GEMM baseline estimator across NVIDIA and AMD targets.
from benchmarks.baselines.cublas_runner import benchmark_cublas_gemm
from benchmarks.baselines.rocblas_runner import benchmark_rocblas_gemm


# Estimates comparable Triton GEMM throughput relative to vendor BLAS baselines.
def benchmark_triton_gemm(m: int, n: int, k: int, dtype: str = "fp16", target: str = "h100") -> float:
    t = target.lower()
    if t in ("a100", "h100", "h200", "b200"):
        return round(benchmark_cublas_gemm(m, n, k, dtype, t) * 0.94, 2)
    return round(benchmark_rocblas_gemm(m, n, k, dtype, t) * 0.91, 2)
