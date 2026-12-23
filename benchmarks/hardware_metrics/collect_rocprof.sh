#!/usr/bin/env bash
# Profiles ATLAS AMD GEMM kernels on CDNA2 (MI250X) and CDNA3 (MI300X) with rocprofv3.
set -euo pipefail

OUTPUT_DIR="${1:-./rocprof_reports}"
shift || true
mkdir -p "${OUTPUT_DIR}"

rocprofv3 --pmc SQ_INSTS_MFMA,SQ_LDS_BANK_CONFLICT,TCC_HIT,TCC_MISS,FETCH_SIZE,WRITE_SIZE \
    -d "${OUTPUT_DIR}" \
    -- "$@"
