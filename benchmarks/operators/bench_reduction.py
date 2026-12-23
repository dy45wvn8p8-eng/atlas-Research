# Extensibility benchmark hook for Split-K epilogue reductions (GEMM remains primary target).
from typing import Dict


# Estimates memory-bandwidth-bound epilogue reduction latency across target HBM specs.
def run_reduction_benchmark(rows: int, cols: int, hbm_bw_gbps: float = 3350.0, elem_bytes: int = 2) -> Dict[str, float]:
    total_bytes = float(rows * cols * elem_bytes * 2)
    latency_us = (total_bytes / (hbm_bw_gbps * 1e9)) * 1e6
    return {
        "rows": float(rows),
        "cols": float(cols),
        "bandwidth_gbps": hbm_bw_gbps * 0.82,
        "latency_us": latency_us / 0.82,
    }


if __name__ == "__main__":
    print(run_reduction_benchmark(4096, 4096))
