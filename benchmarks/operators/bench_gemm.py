# Benchmarks FP16, BF16, and FP8 GEMM kernels across H100, H200, B200, CDNA2, and CDNA3.
import os
import sys
from typing import Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from frontend.dsl import SUPPORTED_TARGETS, compile_gemm


# Compiles, autotunes, and evaluates a GEMM kernel for a single target and scale-out world size.
def run_gemm_benchmark(m: int, n: int, k: int, dtype: str = "fp16",
                       target: str = "h100", epilogue: str = "bias_gelu",
                       sharding: str = "replicated", world_size: int = 1) -> Dict[str, object]:
    artifact = compile_gemm(
        m=m, n=n, k=k, dtype=dtype, target=target,
        epilogue=epilogue, sharding=sharding, world_size=world_size, autotune=True,
    )
    return {
        "target": target,
        "device": artifact.device,
        "arch": artifact.arch,
        "shape": f"{m}x{n}x{k}",
        "dtype": dtype,
        "world_size": world_size,
        "sharding": sharding,
        "tile": f"{artifact.block_m}x{artifact.block_n}x{artifact.block_k}",
        "stages": artifact.stages,
        "tflops": round(artifact.achieved_tflops, 2),
        "total_us": round(artifact.total_us, 2),
        "comm_us": round(artifact.comm_us, 2),
        "tc_util_pct": round(artifact.tensor_core_util_pct, 1),
        "bank_conflicts": artifact.bank_conflicts,
    }


# Sweeps all 7 target architectures and Flux-overlapped 8-GPU scale-out for GEMM comparison.
def run_target_matrix(m: int = 4096, n: int = 4096, k: int = 4096, dtype: str = "fp16") -> List[Dict[str, object]]:
    results = []
    for target in SUPPORTED_TARGETS:
        results.append(run_gemm_benchmark(m, n, k, dtype=dtype, target=target))
    for target in ("a100", "h100", "h200", "b200", "cdna3"):
        results.append(run_gemm_benchmark(m, n, k, dtype=dtype, target=target,
                                          sharding="fused_gemm_rs", world_size=8))
    return results


if __name__ == "__main__":
    rows = run_target_matrix(4096, 4096, 4096, "fp16")
    for r in rows:
        print(f"{r['target']:>5} ({r['arch']:>7}) w={r['world_size']} | "
              f"tile={r['tile']:>11} s={r['stages']} | "
              f"{r['tflops']:>8.1f} TFLOPS | {r['total_us']:>7.1f} us (comm {r['comm_us']:>5.1f} us)")
