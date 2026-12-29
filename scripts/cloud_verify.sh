#!/usr/bin/env bash
# One-command GPU cloud build, verification, and Markdown report generator for ATLAS-GlassBox.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

BUILD_DIR="build"
REPORT_DIR="build/reports"
TARGETS="auto"
SHAPES="1024x1024x1024,4096x4096x4096"
DTYPES="fp16,bf16,fp8_e4m3,fp8_e5m2"
SKIP_BUILD=0
SKIP_GPU_EXEC=0
SKIP_SHARDS=0
ENABLE_PROFILE=0
CLEAN_BUILD=0

ORIG_ARGS=("$@")

usage() {
    cat <<'EOF'
Usage: ./scripts/cloud_verify.sh [options]

Builds ATLAS-GlassBox, runs C++ unit tests (ctest) and Python E2E integration suites,
verifies offline CUDA/HIP kernel compilation (nvcc/hipcc), runs live physical GPU
baseline measurements when a GPU is attached, compares against analytical roofline
projections, and writes a single Markdown report to build/reports/.

Options:
  --build-dir DIR       CMake build directory (default: build)
  --report-dir DIR      Markdown report output directory (default: build/reports)
  --targets LIST        Target list for offline compile: auto, all, or comma list
                        (e.g. a100,h100,h200,b200,rtx5070ti,cdna1,cdna2,cdna3) [default: auto]
  --shapes LIST         Comma-separated MxNxK GEMM shapes for hardware/model comparison
                        [default: 1024x1024x1024,4096x4096x4096]
  --dtypes LIST         Comma-separated dtypes for offline compile
                        [default: fp16,bf16,fp8_e4m3,fp8_e5m2]
  --skip-build          Skip CMake configure/build (reuse existing build dir)
  --clean               Remove build directory before configuring
  --skip-gpu-exec       Skip physical GPU benchmark & smoke launch
  --no-shard-compile    Skip compiling representative generated/ kernel shards
  --profile             Attempt ncu / rocprofv3 counter capture on physical GPU
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)       BUILD_DIR="$2"; shift 2 ;;
        --report-dir)      REPORT_DIR="$2"; shift 2 ;;
        --targets)         TARGETS="$2"; shift 2 ;;
        --shapes)          SHAPES="$2"; shift 2 ;;
        --dtypes)          DTYPES="$2"; shift 2 ;;
        --skip-build)      SKIP_BUILD=1; shift ;;
        --clean)           CLEAN_BUILD=1; shift ;;
        --skip-gpu-exec)   SKIP_GPU_EXEC=1; shift ;;
        --no-shard-compile) SKIP_SHARDS=1; shift ;;
        --profile)         ENABLE_PROFILE=1; shift ;;
        -h|--help)         usage; exit 0 ;;
        *)                 echo "Unknown option: $1" >&2; usage; exit 2 ;;
    esac
done

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/atlas_verify_meta.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

BUILD_LOG="${TMP_DIR}/build.log"
CTEST_LOG="${TMP_DIR}/ctest.log"
META_JSON="${TMP_DIR}/host_meta.json"

now_s() {
    python3 -c 'import time; print(f"{time.perf_counter():.6f}")'
}

elapsed_s() {
    python3 -c "print(f'{float($2) - float($1):.3f}')"
}

OVERALL_RC=0
BUILD_STATUS="SKIPPED"
BUILD_ELAPSED="0.0"
BUILD_WARNINGS="0"
BUILD_ERR_FILE="${TMP_DIR}/build_err.txt"
: > "${BUILD_ERR_FILE}"

# 1. CMake Configure & Build
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
    if [[ "${CLEAN_BUILD}" -eq 1 ]]; then
        rm -rf "${BUILD_DIR}"
    fi
    GEN_ARGS=()
    if command -v ninja >/dev/null 2>&1; then
        GEN_ARGS=(-G Ninja)
    fi

    echo "[1/4] Configuring and building ATLAS-GlassBox in '${BUILD_DIR}' ..."
    T0="$(now_s)"
    cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" "${GEN_ARGS[@]}" -DCMAKE_CXX_FLAGS="-Wall -Wextra" >"${BUILD_LOG}" 2>&1
    CFG_RC=$?
    if [[ "${CFG_RC}" -eq 0 ]]; then
        cmake --build "${BUILD_DIR}" >>"${BUILD_LOG}" 2>&1
        BLD_RC=$?
    else
        BLD_RC="${CFG_RC}"
    fi
    T1="$(now_s)"
    BUILD_ELAPSED="$(elapsed_s "${T0}" "${T1}")"
    BUILD_WARNINGS="$(grep -ci 'warning:' "${BUILD_LOG}" || true)"

    if [[ "${BLD_RC}" -eq 0 ]]; then
        BUILD_STATUS="PASS"
        echo "      Build PASS (${BUILD_ELAPSED}s, ${BUILD_WARNINGS} warnings)"
    else
        BUILD_STATUS="FAIL"
        OVERALL_RC=1
        tail -n 40 "${BUILD_LOG}" > "${BUILD_ERR_FILE}"
        echo "      Build FAIL (${BUILD_ELAPSED}s) — see report for diagnostics"
    fi
else
    echo "[1/4] Skipping build (--skip-build)"
fi

# 2. C++ Unit Tests (ctest)
CTEST_STATUS="SKIPPED"
CTEST_ELAPSED="0.0"
if [[ "${BUILD_STATUS}" != "FAIL" && -d "${BUILD_DIR}" ]]; then
    echo "[2/4] Running C++ unit tests (ctest) ..."
    T0="$(now_s)"
    ctest --test-dir "${BUILD_DIR}" --output-on-failure >"${CTEST_LOG}" 2>&1
    CT_RC=$?
    T1="$(now_s)"
    CTEST_ELAPSED="$(elapsed_s "${T0}" "${T1}")"
    if [[ "${CT_RC}" -eq 0 ]]; then
        CTEST_STATUS="PASS"
        echo "      ctest PASS (${CTEST_ELAPSED}s)"
    else
        CTEST_STATUS="FAIL"
        OVERALL_RC=1
        echo "      ctest FAIL (${CTEST_ELAPSED}s)"
    fi
else
    : > "${CTEST_LOG}"
    echo "[2/4] Skipping ctest (build failed or missing)"
fi

# 3. Python E2E Integration Tests
PY_RESULTS_FILE="${TMP_DIR}/py_tests.tsv"
: > "${PY_RESULTS_FILE}"

if [[ "${BUILD_STATUS}" != "FAIL" ]]; then
    echo "[3/4] Running Python integration suites ..."
    export ATLAS_BRIDGE_LIB="${REPO_ROOT}/${BUILD_DIR}/frontend/parser/libatlas_bridge.so"
    for suite in \
        "tests/integration/test_e2e_gemm.py" \
        "tests/integration/test_e2e_elementwise.py" \
        "tests/integration/test_multi_gpu_comm.py"; do
        SUITE_LOG="${TMP_DIR}/$(basename "${suite}").log"
        T0="$(now_s)"
        python3 "${suite}" >"${SUITE_LOG}" 2>&1
        S_RC=$?
        T1="$(now_s)"
        S_ELAPSED="$(elapsed_s "${T0}" "${T1}")"
        if [[ "${S_RC}" -eq 0 ]]; then
            S_STAT="PASS"
            S_NOTE="$(tail -n 1 "${SUITE_LOG}" | tr '\t\r\n' '   ')"
            echo "      ${suite}: PASS (${S_ELAPSED}s)"
        else
            S_STAT="FAIL"
            OVERALL_RC=1
            S_NOTE="$(tail -n 3 "${SUITE_LOG}" | tr '\t\r\n' '   ' | cut -c1-140)"
            echo "      ${suite}: FAIL (${S_ELAPSED}s)"
        fi
        printf "%s\t%s\t%s\t%s\n" "${suite}" "${S_STAT}" "${S_ELAPSED}" "${S_NOTE}" >> "${PY_RESULTS_FILE}"
    done
else
    echo "[3/4] Skipping Python integration suites (build failed)"
fi

# Assemble host metadata JSON for the report generator.
python3 - "${META_JSON}" "${BUILD_STATUS}" "${BUILD_ELAPSED}" "${BUILD_WARNINGS}" "${BUILD_ERR_FILE}" \
          "${CTEST_STATUS}" "${CTEST_ELAPSED}" "${CTEST_LOG}" "${PY_RESULTS_FILE}" <<'PYEOF'
import json, re, sys
from pathlib import Path

meta_path, b_stat, b_el, b_warn, b_err_p, ct_stat, ct_el, ct_log_p, py_tsv_p = sys.argv[1:10]

ct_tests = []
ct_text = Path(ct_log_p).read_text(encoding="utf-8", errors="replace") if Path(ct_log_p).exists() else ""
for m in re.finditer(r"Test\s+#\d+:\s+(\S+)\s+\.+\s+(Passed|\*+Failed|\*+Timeout|\S+)\s+([0-9.]+)\s+sec", ct_text):
    raw_st = m.group(2)
    norm_st = "PASS" if raw_st == "Passed" else "FAIL"
    ct_tests.append({"name": m.group(1), "status": norm_st, "elapsed_s": float(m.group(3))})

py_tests = []
if Path(py_tsv_p).exists():
    for line in Path(py_tsv_p).read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        while len(parts) < 4:
            parts.append("")
        py_tests.append({
            "name": parts[0],
            "status": parts[1],
            "elapsed_s": float(parts[2] or 0.0),
            "note": parts[3].strip(),
        })

meta = {
    "build": {
        "status": b_stat,
        "elapsed_s": float(b_el),
        "warnings": int(b_warn),
        "error_excerpt": Path(b_err_p).read_text(encoding="utf-8", errors="replace").strip(),
    },
    "ctest": {
        "status": ct_stat,
        "elapsed_s": float(ct_el),
        "tests": ct_tests,
    },
    "python_tests": py_tests,
}
Path(meta_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")
PYEOF

# 4. Generate unified Markdown verification report
echo "[4/4] Running offline compile / GPU checks and generating Markdown report ..."
REPRO_CMD="./scripts/cloud_verify.sh"
if [[ ${#ORIG_ARGS[@]} -gt 0 ]]; then
    REPRO_CMD="./scripts/cloud_verify.sh ${ORIG_ARGS[*]}"
fi

REPORT_ARGS=(
    --build-dir "${BUILD_DIR}"
    --report-dir "${REPORT_DIR}"
    --host-meta "${META_JSON}"
    --targets "${TARGETS}"
    --shapes "${SHAPES}"
    --dtypes "${DTYPES}"
    --repro-cmd "${REPRO_CMD}"
)
if [[ "${SKIP_SHARDS}" -eq 1 ]]; then
    REPORT_ARGS+=(--skip-shard-compile)
fi
if [[ "${SKIP_GPU_EXEC}" -eq 1 ]]; then
    REPORT_ARGS+=(--skip-gpu-exec)
fi
if [[ "${ENABLE_PROFILE}" -eq 1 ]]; then
    REPORT_ARGS+=(--profile)
fi

python3 "${REPO_ROOT}/tools/cloud_verification_report.py" "${REPORT_ARGS[@]}"
REP_RC=$?
if [[ "${REP_RC}" -ne 0 ]]; then
    OVERALL_RC="${REP_RC}"
fi

exit "${OVERALL_RC}"
