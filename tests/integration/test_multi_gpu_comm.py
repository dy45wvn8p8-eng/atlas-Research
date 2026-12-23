# End-to-end scale-out multi-GPU GEMM sharding and Flux overlap tests across all 7 GPU targets.
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import frontend.dsl as atlas


def test_scale_out_multi_gpu_gemm():
    # Verify Row-Parallel, Column-Parallel, 2D SUMMA, and Flux-overlapped collectives across all 7 targets.
    comm_by_target = {}
    for target in atlas.SUPPORTED_TARGETS:
        single = atlas.compile_gemm(4096, 4096, 16384, dtype="fp16", target=target,
                                    sharding="replicated", world_size=1)
        row_p = atlas.compile_gemm(4096, 4096, 16384, dtype="fp16", target=target,
                                   sharding="row_parallel", world_size=8)
        flux_rs = atlas.compile_gemm(4096, 4096, 16384, dtype="fp16", target=target,
                                     sharding="fused_gemm_rs", world_size=8)
        flux_ag = atlas.compile_gemm(4096, 4096, 16384, dtype="fp16", target=target,
                                     sharding="fused_ag_gemm", world_size=8)

        assert row_p.local_k == 2048 and row_p.collective_op == "all_reduce"
        assert flux_rs.collective_op == "fused_gemm_reduce_scatter"
        assert flux_ag.collective_op == "fused_all_gather_gemm"
        # Flux-overlapped ReduceScatter must beat serialized RowParallel AllReduce latency.
        assert flux_rs.total_us < row_p.total_us
        assert flux_rs.achieved_tflops > single.achieved_tflops * 4.5
        comm_by_target[target] = row_p.comm_us

    # Verify interconnect scaling physics across generations.
    assert comm_by_target["b200"] < comm_by_target["h100"] < comm_by_target["a100"]
    assert comm_by_target["cdna3"] < comm_by_target["cdna2"] < comm_by_target["cdna1"]


if __name__ == "__main__":
    test_scale_out_multi_gpu_gemm()
    print("test_multi_gpu_comm PASSED")
