#!/usr/bin/env bash
# Profiles ATLAS NVIDIA GEMM kernels on H100/H200/B200 with Nsight Compute Tensor Core metrics.
set -euo pipefail

OUTPUT_DIR="${1:-./ncu_reports}"
shift || true
mkdir -p "${OUTPUT_DIR}"

ncu --set full \
    --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    -o "${OUTPUT_DIR}/atlas_gemm_profile" \
    "$@"
