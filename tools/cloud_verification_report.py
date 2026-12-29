#!/usr/bin/env python3
"""ATLAS-GlassBox GPU Cloud Verification Runner & Markdown Report Generator.

Collects environment/hardware telemetry, consumes CMake/ctest/Python E2E results,
runs offline toolchain kernel compilation (nvcc / hipcc) with resource extraction,
optionally executes physical GPU hardware benchmarks & smoke launches (cuBLAS /
rocBLAS / ATLAS kernels), computes analytical roofline projections, and emits a
single self-contained Markdown report under build/reports/ with explicit
provenance labels (HOST_VERIFIED, OFFLINE_COMPILE, MEASURED_HW, ESTIMATED_MODEL).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


NVIDIA_TARGETS: Dict[str, Dict[str, str]] = {
    "a100": {"arch": "sm_80", "dir": "a100_sm80", "device": "NVIDIA A100 SXM4"},
    "h100": {"arch": "sm_90a", "dir": "h100_sm90a", "device": "NVIDIA H100 SXM5"},
    "h200": {"arch": "sm_90a", "dir": "h200_sm90a", "device": "NVIDIA H200 SXM"},
    "b200": {"arch": "sm_100a", "dir": "b200_sm100a", "device": "NVIDIA B200 SXM"},
    "rtx5070ti": {"arch": "sm_120", "dir": "", "device": "NVIDIA GeForce RTX 5070 Ti"},
}

AMD_TARGETS: Dict[str, Dict[str, str]] = {
    "cdna1": {"arch": "gfx908", "dir": "cdna1_gfx908", "device": "AMD Instinct MI100"},
    "cdna2": {"arch": "gfx90a", "dir": "cdna2_gfx90a", "device": "AMD Instinct MI250X"},
    "cdna3": {"arch": "gfx942", "dir": "cdna3_gfx942", "device": "AMD Instinct MI300X"},
}

ALL_TARGETS: Tuple[str, ...] = (
    "a100", "h100", "h200", "b200", "rtx5070ti", "cdna1", "cdna2", "cdna3",
)


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float


def run_cmd(cmd: Sequence[str], *, cwd: Optional[Path] = None,
            env: Optional[Dict[str, str]] = None, timeout: int = 180) -> CmdResult:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
        return CmdResult(proc.returncode, proc.stdout, proc.stderr, time.perf_counter() - t0)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return CmdResult(124, out, f"{err}\nTIMEOUT after {timeout}s".strip(), time.perf_counter() - t0)
    except FileNotFoundError as exc:
        return CmdResult(127, "", str(exc), time.perf_counter() - t0)


def first_line(text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s:
            return s
    return ""


def parse_shape(spec: str) -> Tuple[int, int, int]:
    parts = [p.strip() for p in re.split(r"[xX,]", spec) if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"Invalid GEMM shape '{spec}' (expected MxNxK, e.g. 4096x4096x4096)")
    return int(parts[0]), int(parts[1]), int(parts[2])


def detect_git_info() -> Dict[str, str]:
    info = {"commit": "unknown", "branch": "unknown", "dirty": "unknown"}
    r_sha = run_cmd(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, timeout=10)
    if r_sha.returncode == 0:
        info["commit"] = first_line(r_sha.stdout)
    r_br = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, timeout=10)
    if r_br.returncode == 0:
        info["branch"] = first_line(r_br.stdout)
    r_st = run_cmd(["git", "status", "--porcelain"], cwd=REPO_ROOT, timeout=10)
    if r_st.returncode == 0:
        info["dirty"] = "dirty" if r_st.stdout.strip() else "clean"
    return info


def detect_cpu_and_ram() -> Dict[str, str]:
    cpu_model = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    ram_gb = "unknown"
    try:
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    ram_gb = f"{kb / (1024 * 1024):.1f} GiB"
                    break
    except OSError:
        pass
    return {
        "cpu_model": cpu_model,
        "cpu_cores": str(os.cpu_count() or "unknown"),
        "ram_total": ram_gb,
    }


def tool_version(binary: str, args: Sequence[str] = ("--version",)) -> Optional[str]:
    path = shutil.which(binary)
    if not path:
        return None
    res = run_cmd([path, *args], timeout=15)
    if res.returncode != 0:
        return None
    combined = (res.stdout + "\n" + res.stderr).strip()
    if binary == "nvcc":
        m = re.search(r"release\s+([0-9.]+),\s*(V[0-9.]+)", combined)
        if m:
            return f"CUDA {m.group(1)} ({m.group(2)})"
    return first_line(combined) or path


def format_cuda_version(raw: str) -> str:
    try:
        v = int(raw)
        if v >= 1000:
            return f"{v // 1000}.{(v % 1000) // 10}"
    except ValueError:
        pass
    return raw


def map_nvidia_gpu_to_atlas_target(name: str, compute_cap: str) -> Optional[str]:
    up = name.upper()
    cc = compute_cap.strip()
    if "B200" in up or cc.startswith("10.0"):
        return "b200"
    if "5070 TI" in up or "RTX_5070_TI" in up:
        return "rtx5070ti"
    if "H200" in up:
        return "h200"
    if "H100" in up or cc.startswith("9.0"):
        return "h100"
    if "A100" in up or cc.startswith("8.0"):
        return "a100"
    return None


def map_amd_gpu_to_atlas_target(name: str, gfx_arch: str) -> Optional[str]:
    low = gfx_arch.lower()
    up = name.upper()
    if "gfx942" in low or "MI300" in up:
        return "cdna3"
    if "gfx90a" in low or "MI250" in up or "MI210" in up:
        return "cdna2"
    if "gfx908" in low or "MI100" in up:
        return "cdna1"
    return None


def detect_gpus() -> List[Dict[str, Any]]:
    gpus: List[Dict[str, Any]] = []
    # NVIDIA via nvidia-smi
    if shutil.which("nvidia-smi"):
        res = run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=index,name,compute_cap,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            timeout=15,
        )
        if res.returncode == 0 and res.stdout.strip():
            for line in res.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    idx, name, cc, mem, driver = parts[:5]
                    cc_nodot = cc.replace(".", "")
                    sm_arch = f"sm_{cc_nodot}" if cc_nodot.isdigit() else cc
                    gpus.append({
                        "vendor": "NVIDIA",
                        "index": idx,
                        "name": name,
                        "arch": sm_arch,
                        "compute_cap": cc,
                        "memory": mem,
                        "driver": driver,
                        "atlas_target": map_nvidia_gpu_to_atlas_target(name, cc),
                    })

    # AMD via rocminfo / rocm-smi
    if shutil.which("rocminfo"):
        res = run_cmd(["rocminfo"], timeout=20)
        if res.returncode == 0:
            blocks = re.split(r"\*{5,}\s*Agent\s+\d+\s*\*{5,}", res.stdout)
            gpu_idx = 0
            for blk in blocks[1:]:
                if "Device Type:" not in blk or "GPU" not in blk:
                    continue
                m_type = re.search(r"Device Type:\s*(\S+)", blk)
                if not m_type or m_type.group(1) != "GPU":
                    continue
                m_name = re.search(r"Marketing Name:\s*(.+)", blk)
                m_arch = re.search(r"Name:\s*(gfx[0-9a-zA-Z]+)", blk)
                m_cu = re.search(r"Compute Unit:\s*(\d+)", blk)
                name = m_name.group(1).strip() if m_name else "AMD GPU"
                gfx = m_arch.group(1).strip() if m_arch else "unknown"
                cus = m_cu.group(1).strip() if m_cu else "?"
                gpus.append({
                    "vendor": "AMD",
                    "index": str(gpu_idx),
                    "name": f"{name} ({cus} CUs)" if cus != "?" else name,
                    "arch": gfx,
                    "compute_cap": gfx,
                    "memory": "see rocm-smi",
                    "driver": tool_version("hipcc") or "ROCm",
                    "atlas_target": map_amd_gpu_to_atlas_target(name, gfx),
                })
                gpu_idx += 1
    elif shutil.which("rocm-smi"):
        res = run_cmd(["rocm-smi", "--showproductname"], timeout=15)
        if res.returncode == 0 and "GPU[" in res.stdout:
            for idx, line in enumerate(res.stdout.splitlines()):
                if "Card Series" in line or "Card model" in line:
                    name = line.split(":")[-1].strip()
                    gpus.append({
                        "vendor": "AMD",
                        "index": str(idx),
                        "name": name,
                        "arch": "unknown",
                        "compute_cap": "unknown",
                        "memory": "see rocm-smi",
                        "driver": tool_version("hipcc") or "ROCm",
                        "atlas_target": map_amd_gpu_to_atlas_target(name, ""),
                    })
    return gpus


def collect_environment() -> Dict[str, Any]:
    cpu = detect_cpu_and_ram()
    numpy_ver = "not installed"
    try:
        import numpy as np  # type: ignore
        numpy_ver = getattr(np, "__version__", "installed")
    except Exception:
        pass
    tools = {
        "cmake": tool_version("cmake"),
        "ninja": tool_version("ninja"),
        "cxx": tool_version("c++") or tool_version("g++") or tool_version("clang++"),
        "python3": f"Python {platform.python_version()} (numpy: {numpy_ver})",
        "nvcc": tool_version("nvcc"),
        "ncu": tool_version("ncu"),
        "hipcc": tool_version("hipcc"),
        "rocprofv3": tool_version("rocprofv3"),
    }
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "timestamp_local": dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "git": detect_git_info(),
        "cpu": cpu,
        "tools": tools,
        "gpus": detect_gpus(),
    }


def parse_ptxas_resources(stderr_text: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "registers": None,
        "smem_bytes": None,
        "spill_stores_bytes": 0,
        "spill_loads_bytes": 0,
        "stack_frame_bytes": 0,
    }
    regs = [int(m) for m in re.findall(r"Used\s+(\d+)\s+registers", stderr_text)]
    if regs:
        info["registers"] = max(regs)
    smems = [int(m) for m in re.findall(r"(\d+)\s+bytes\s+smem", stderr_text)]
    if smems:
        info["smem_bytes"] = max(smems)
    stacks = [int(m) for m in re.findall(r"(\d+)\s+bytes\s+stack\s+frame", stderr_text)]
    if stacks:
        info["stack_frame_bytes"] = max(stacks)
    sp_st = [int(m) for m in re.findall(r"(\d+)\s+bytes\s+spill\s+stores", stderr_text)]
    if sp_st:
        info["spill_stores_bytes"] = max(sp_st)
    sp_ld = [int(m) for m in re.findall(r"(\d+)\s+bytes\s+spill\s+loads", stderr_text)]
    if sp_ld:
        info["spill_loads_bytes"] = max(sp_ld)
    return info


def parse_hip_resources(stderr_text: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "vgprs": None,
        "agprs": None,
        "sgprs": None,
        "lds_bytes": None,
        "scratch_bytes": 0,
    }
    for key, pat in (
        ("vgprs", r"VGPRs:\s*(\d+)"),
        ("agprs", r"AGPRs:\s*(\d+)"),
        ("sgprs", r"SGPRs:\s*(\d+)"),
        ("lds_bytes", r"LDS\s+Byte\s+Size:\s*(\d+)"),
        ("scratch_bytes", r"Scratch\s+Size\s*\(Bytes\):\s*(\d+)"),
    ):
        vals = [int(m) for m in re.findall(pat, stderr_text, flags=re.IGNORECASE)]
        if vals:
            info[key] = max(vals)
    return info


def summarize_error(text: str, max_len: int = 160) -> str:
    for line in text.splitlines():
        s = line.strip()
        if any(tok in s.lower() for tok in ("error", "fatal", "failed", "mismatch", "undefined", "timeout")):
            return (s[: max_len - 3] + "...") if len(s) > max_len else s
    s = first_line(text)
    return (s[: max_len - 3] + "...") if len(s) > max_len else s


def pick_representative_shards(vendor_subdir: str, target_dir: str, ext: str,
                               dtypes: Sequence[str]) -> List[Tuple[str, Path]]:
    if not target_dir:
        return []
    base = REPO_ROOT / "generated" / vendor_subdir / target_dir
    if not base.is_dir():
        return []
    all_files = sorted(base.glob(f"*{ext}"))
    chosen: List[Tuple[str, Path]] = []
    for dt_name in dtypes:
        matches = [p for p in all_files if f"_{dt_name}_nn_" in p.name]
        if not matches:
            matches = [p for p in all_files if f"_{dt_name}_" in p.name]
        if matches:
            chosen.append((dt_name, matches[0]))
    return chosen


def run_offline_compile_checks(
    targets: Sequence[str],
    dtypes: Sequence[str],
    *,
    include_shards: bool,
    atlas_mod: Any,
    work_dir: Path,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {
        "nvcc_available": bool(shutil.which("nvcc")),
        "hipcc_available": bool(shutil.which("hipcc")),
        "dynamic": [],
        "shards": [],
    }
    nvcc_bin = shutil.which("nvcc")
    hipcc_bin = shutil.which("hipcc")

    # Build compile jobs first (preserving deterministic report order), then run in parallel.
    dyn_jobs: List[Tuple[int, Dict[str, Any]]] = []
    shard_jobs: List[Tuple[int, Dict[str, Any]]] = []
    dyn_out: List[Optional[Dict[str, Any]]] = []
    shard_out: List[Optional[Dict[str, Any]]] = []

    for target in targets:
        if target in NVIDIA_TARGETS:
            arch = NVIDIA_TARGETS[target]["arch"]
            if not nvcc_bin:
                dyn_out.append({
                    "target": target, "arch": arch, "dtype": "all",
                    "status": "SKIPPED", "reason": "nvcc not found",
                })
                continue
            for dt_name in dtypes:
                cu_path = work_dir / f"dyn_{target}_{dt_name}.cu"
                cubin_path = work_dir / f"dyn_{target}_{dt_name}.cubin"
                try:
                    art = atlas_mod.compile_gemm(
                        4096, 4096, 4096, dtype=dt_name, target=target,
                        epilogue="bias_gelu", autotune=True,
                    )
                    cu_path.write_text(art.source, encoding="utf-8")
                except Exception as exc:
                    dyn_out.append({
                        "target": target, "arch": arch, "dtype": dt_name,
                        "status": "FAIL", "reason": f"codegen error: {exc}",
                    })
                    continue
                idx = len(dyn_out)
                dyn_out.append(None)
                dyn_jobs.append((idx, {
                    "kind": "nvcc",
                    "target": target, "arch": arch, "vendor": "NVIDIA", "dtype": dt_name,
                    "cmd": [nvcc_bin, "-cubin", f"-arch={arch}", "-Xptxas=-v", str(cu_path), "-o", str(cubin_path)],
                    "out_path": cubin_path, "timeout": 120,
                }))

            if include_shards:
                for dt_name, shard_path in pick_representative_shards(
                    "nvidia", NVIDIA_TARGETS[target]["dir"], ".cu", dtypes
                ):
                    cubin_path = work_dir / f"shard_{target}_{dt_name}.cubin"
                    idx = len(shard_out)
                    shard_out.append(None)
                    shard_jobs.append((idx, {
                        "kind": "nvcc",
                        "target": target, "arch": arch, "vendor": "NVIDIA", "dtype": dt_name,
                        "file": shard_path.name,
                        "cmd": [nvcc_bin, "-cubin", f"-arch={arch}", "-Xptxas=-v", str(shard_path), "-o", str(cubin_path)],
                        "out_path": cubin_path, "timeout": 180,
                    }))

        elif target in AMD_TARGETS:
            arch = AMD_TARGETS[target]["arch"]
            if not hipcc_bin:
                dyn_out.append({
                    "target": target, "arch": arch, "dtype": "all",
                    "status": "SKIPPED", "reason": "hipcc not found",
                })
                continue
            for dt_name in dtypes:
                hip_path = work_dir / f"dyn_{target}_{dt_name}.hip"
                obj_path = work_dir / f"dyn_{target}_{dt_name}.o"
                try:
                    art = atlas_mod.compile_gemm(
                        4096, 4096, 4096, dtype=dt_name, target=target,
                        epilogue="bias_gelu", autotune=True,
                    )
                    hip_path.write_text(art.source, encoding="utf-8")
                except Exception as exc:
                    dyn_out.append({
                        "target": target, "arch": arch, "dtype": dt_name,
                        "status": "FAIL", "reason": f"codegen error: {exc}",
                    })
                    continue
                idx = len(dyn_out)
                dyn_out.append(None)
                dyn_jobs.append((idx, {
                    "kind": "hipcc",
                    "target": target, "arch": arch, "vendor": "AMD", "dtype": dt_name,
                    "cmd": [hipcc_bin, f"--offload-arch={arch}", "-O3", "-c",
                            "-Rpass-analysis=kernel-resource-usage", str(hip_path), "-o", str(obj_path)],
                    "out_path": obj_path, "timeout": 180,
                }))

            if include_shards:
                for dt_name, shard_path in pick_representative_shards(
                    "amd", AMD_TARGETS[target]["dir"], ".hip", dtypes
                ):
                    obj_path = work_dir / f"shard_{target}_{dt_name}.o"
                    idx = len(shard_out)
                    shard_out.append(None)
                    shard_jobs.append((idx, {
                        "kind": "hipcc",
                        "target": target, "arch": arch, "vendor": "AMD", "dtype": dt_name,
                        "file": shard_path.name,
                        "cmd": [hipcc_bin, f"--offload-arch={arch}", "-O3", "-c",
                                "-Rpass-analysis=kernel-resource-usage", str(shard_path), "-o", str(obj_path)],
                        "out_path": obj_path, "timeout": 240,
                    }))

    def _exec_compile(job: Dict[str, Any]) -> Dict[str, Any]:
        res = run_cmd(job["cmd"], timeout=job["timeout"])
        out_path: Path = job["out_path"]
        combined = res.stderr + "\n" + res.stdout
        resources = parse_ptxas_resources(combined) if job["kind"] == "nvcc" else parse_hip_resources(combined)
        size_b = out_path.stat().st_size if (res.returncode == 0 and out_path.exists()) else 0
        row: Dict[str, Any] = {
            "target": job["target"],
            "arch": job["arch"],
            "vendor": job["vendor"],
            "dtype": job["dtype"],
            "status": "PASS" if res.returncode == 0 else "FAIL",
            "binary_bytes": size_b,
            "elapsed_s": round(res.elapsed_s, 2),
            "resources": resources,
            "reason": "" if res.returncode == 0 else summarize_error(res.stderr or res.stdout),
        }
        if "file" in job:
            row["file"] = job["file"]
        return row

    max_workers = max(1, min(4, os.cpu_count() or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        dyn_futs = {pool.submit(_exec_compile, job): idx for idx, job in dyn_jobs}
        shard_futs = {pool.submit(_exec_compile, job): idx for idx, job in shard_jobs}
        for fut, idx in dyn_futs.items():
            dyn_out[idx] = fut.result()
        for fut, idx in shard_futs.items():
            shard_out[idx] = fut.result()

    results["dynamic"] = [r for r in dyn_out if r is not None]
    results["shards"] = [r for r in shard_out if r is not None]
    return results


CUDA_BASELINE_BENCH_SRC = r"""
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %d (%s) at line %d\n", (int)err, cudaGetErrorString(err), __LINE__); \
        return 2; \
    } \
} while (0)

#define CHECK_CUBLAS(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %d at line %d\n", (int)st, __LINE__); \
        return 3; \
    } \
} while (0)

static int run_case(cublasHandle_t handle, int M, int N, int K, const char* dtype_name, int warmup, int iters) {
    cudaDataType_t dt = (strcmp(dtype_name, "bf16") == 0) ? CUDA_R_16BF : CUDA_R_16F;
    size_t elem_sz = 2;
    void *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CHECK_CUDA(cudaMalloc(&dA, (size_t)M * K * elem_sz));
    CHECK_CUDA(cudaMalloc(&dB, (size_t)K * N * elem_sz));
    CHECK_CUDA(cudaMalloc(&dC, (size_t)M * N * elem_sz));
    CHECK_CUDA(cudaMemset(dA, 0x3c, (size_t)M * K * elem_sz));
    CHECK_CUDA(cudaMemset(dB, 0x3c, (size_t)K * N * elem_sz));
    CHECK_CUDA(cudaMemset(dC, 0x00, (size_t)M * N * elem_sz));

    float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < warmup; ++i) {
        CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                  &alpha, dB, dt, N, dA, dt, K, &beta, dC, dt, N,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev_start, ev_stop;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_stop));

    std::vector<float> times_us;
    times_us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(ev_start));
        CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K,
                                  &alpha, dB, dt, N, dA, dt, K, &beta, dC, dt, N,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CHECK_CUDA(cudaEventRecord(ev_stop));
        CHECK_CUDA(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        times_us.push_back(ms * 1000.0f);
    }

    std::sort(times_us.begin(), times_us.end());
    float median_us = times_us[times_us.size() / 2];
    float p95_us = times_us[(size_t)(times_us.size() * 95 / 100)];
    double flops = 2.0 * (double)M * (double)N * (double)K;
    double tflops = flops / (median_us * 1e-6) / 1e12;

    printf("RESULT|%s|%d|%d|%d|%.3f|%.3f|%.2f\n", dtype_name, M, N, K, median_us, p95_us, tflops);

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return 0;
}

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    int drv_ver = 0, rt_ver = 0;
    cudaDriverGetVersion(&drv_ver);
    cudaRuntimeGetVersion(&rt_ver);
    printf("DEVICE|%s|sm_%d%d|%d|%.1f|%d|%d\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), drv_ver, rt_ver);

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    for (int i = 1; i + 3 < argc; i += 4) {
        const char* dtype_name = argv[i];
        int M = atoi(argv[i + 1]);
        int N = atoi(argv[i + 2]);
        int K = atoi(argv[i + 3]);
        int rc = run_case(handle, M, N, K, dtype_name, 10, 40);
        if (rc != 0) {
            cublasDestroy(handle);
            return rc;
        }
    }
    cublasDestroy(handle);
    return 0;
}
"""


HIP_BASELINE_BENCH_SRC = r"""
#include <hip/hip_runtime.h>
#ifdef ATLAS_HAS_ROCBLAS
#include <rocblas/rocblas.h>
#endif
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_HIP(call) do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at line %d\n", (int)err, hipGetErrorString(err), __LINE__); \
        return 2; \
    } \
} while (0)

#ifdef ATLAS_HAS_ROCBLAS
static int run_case(rocblas_handle handle, int M, int N, int K, const char* dtype_name, int warmup, int iters) {
    rocblas_datatype dt = (strcmp(dtype_name, "bf16") == 0) ? rocblas_datatype_bf16_r : rocblas_datatype_f16_r;
    size_t elem_sz = 2;
    void *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CHECK_HIP(hipMalloc(&dA, (size_t)M * K * elem_sz));
    CHECK_HIP(hipMalloc(&dB, (size_t)K * N * elem_sz));
    CHECK_HIP(hipMalloc(&dC, (size_t)M * N * elem_sz));
    CHECK_HIP(hipMemset(dA, 0x3c, (size_t)M * K * elem_sz));
    CHECK_HIP(hipMemset(dB, 0x3c, (size_t)K * N * elem_sz));
    CHECK_HIP(hipMemset(dC, 0x00, (size_t)M * N * elem_sz));

    float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < warmup; ++i) {
        rocblas_status st = rocblas_gemm_ex(handle, rocblas_operation_none, rocblas_operation_none,
                                            N, M, K, &alpha, dB, dt, N, dA, dt, K, &beta,
                                            dC, dt, N, dC, dt, N, rocblas_datatype_f32_r,
                                            rocblas_gemm_algo_standard, 0, 0);
        if (st != rocblas_status_success) {
            fprintf(stderr, "rocBLAS error %d\n", (int)st);
            return 3;
        }
    }
    CHECK_HIP(hipDeviceSynchronize());

    hipEvent_t ev_start, ev_stop;
    CHECK_HIP(hipEventCreate(&ev_start));
    CHECK_HIP(hipEventCreate(&ev_stop));
    std::vector<float> times_us;
    times_us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_HIP(hipEventRecord(ev_start));
        rocblas_gemm_ex(handle, rocblas_operation_none, rocblas_operation_none,
                        N, M, K, &alpha, dB, dt, N, dA, dt, K, &beta,
                        dC, dt, N, dC, dt, N, rocblas_datatype_f32_r,
                        rocblas_gemm_algo_standard, 0, 0);
        CHECK_HIP(hipEventRecord(ev_stop));
        CHECK_HIP(hipEventSynchronize(ev_stop));
        float ms = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms, ev_start, ev_stop));
        times_us.push_back(ms * 1000.0f);
    }
    std::sort(times_us.begin(), times_us.end());
    float median_us = times_us[times_us.size() / 2];
    float p95_us = times_us[(size_t)(times_us.size() * 95 / 100)];
    double flops = 2.0 * (double)M * (double)N * (double)K;
    double tflops = flops / (median_us * 1e-6) / 1e12;
    printf("RESULT|%s|%d|%d|%d|%.3f|%.3f|%.2f\n", dtype_name, M, N, K, median_us, p95_us, tflops);

    hipEventDestroy(ev_start);
    hipEventDestroy(ev_stop);
    hipFree(dA);
    hipFree(dB);
    hipFree(dC);
    return 0;
}
#endif

int main(int argc, char** argv) {
    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    int drv_ver = 0, rt_ver = 0;
    hipDriverGetVersion(&drv_ver);
    hipRuntimeGetVersion(&rt_ver);
    printf("DEVICE|%s|%s|%d|%.1f|%d|%d\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), drv_ver, rt_ver);

#ifdef ATLAS_HAS_ROCBLAS
    rocblas_handle handle;
    if (rocblas_create_handle(&handle) != rocblas_status_success) {
        fprintf(stderr, "rocblas_create_handle failed\n");
        return 3;
    }
    for (int i = 1; i + 3 < argc; i += 4) {
        const char* dtype_name = argv[i];
        int M = atoi(argv[i + 1]);
        int N = atoi(argv[i + 2]);
        int K = atoi(argv[i + 3]);
        int rc = run_case(handle, M, N, K, dtype_name, 10, 40);
        if (rc != 0) {
            rocblas_destroy_handle(handle);
            return rc;
        }
    }
    rocblas_destroy_handle(handle);
#else
    (void)argc; (void)argv;
    printf("NOTE|rocBLAS header/library not available; device query only\n");
#endif
    return 0;
}
"""


def _run_sm120_live_validation(
    shapes: Sequence[Tuple[int, int, int]],
    atlas_mod: Any,
    work_dir: Path,
    nvcc_bin: str,
) -> Dict[str, Any]:
    """Compiles and executes unmodified ATLAS-emitted sm_120 TMA + mma.sync CUDA kernels on silicon.

    1. Numerical accuracy validation vs FP64 CPU reference on non-tile-multiple 264x256x128
       with fused BiasGELU epilogue across fp16, bf16, fp8_e4m3, fp8_e5m2.
    2. Timed GPU performance benchmark (10 warmup + 40 timed iterations via cudaEventElapsedTime)
       across all requested shapes for fp16, bf16, and fp8_e4m3.
    """
    tolerances = {"fp16": 1e-2, "bf16": 2e-2, "fp8_e4m3": 5e-2, "fp8_e5m2": 5e-2}
    tma_dt_map = {
        "fp16": "CU_TENSOR_MAP_DATA_TYPE_FLOAT16",
        "bf16": "CU_TENSOR_MAP_DATA_TYPE_BFLOAT16",
        "fp8_e4m3": "CU_TENSOR_MAP_DATA_TYPE_UINT8",
        "fp8_e5m2": "CU_TENSOR_MAP_DATA_TYPE_UINT8",
    }

    # --- Part A: Numerical validation across all 4 dtypes (264x256x128, bias_gelu) ---
    num_m, num_n, num_k = 264, 256, 128
    num_jobs: List[Tuple[str, Path, Path, str]] = []
    for dt_name in ("fp16", "bf16", "fp8_e4m3", "fp8_e5m2"):
        art = atlas_mod.compile_gemm(
            num_m, num_n, num_k, dtype=dt_name, target="rtx5070ti", epilogue="bias_gelu", autotune=True
        )
        m_fn = re.search(r"inline\s+void\s+(launch_atlas_gemm_[A-Za-z0-9_]+)\s*\(", art.source)
        launcher = m_fn.group(1) if m_fn else ""
        cu_path = work_dir / f"atlas_sm120_num_{dt_name}.cu"
        bin_path = work_dir / f"atlas_sm120_num_{dt_name}"
        harness = f"""{art.source}

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {{
    if (cuInit(0) != CUDA_SUCCESS) return 2;
    const int M = {num_m}, N = {num_n}, K = {num_k};
    std::vector<InT> hA((size_t)M * K), hB((size_t)K * N);
    std::vector<OutT> hBias((size_t)N), hD((size_t)M * N);
    std::vector<double> hAf((size_t)M * K), hBf((size_t)K * N), hBiasf((size_t)N);
    for (int i = 0; i < M * K; ++i) {{
        float v = ((i * 17 + 5) % 19 - 9) * 0.0625f;
        hA[i] = static_cast<InT>(v);
        hAf[i] = static_cast<double>(static_cast<float>(hA[i]));
    }}
    for (int i = 0; i < K * N; ++i) {{
        float v = ((i * 23 + 11) % 17 - 8) * 0.0625f;
        hB[i] = static_cast<InT>(v);
        hBf[i] = static_cast<double>(static_cast<float>(hB[i]));
    }}
    for (int i = 0; i < N; ++i) {{
        float v = ((i % 7) - 3) * 0.1f;
        hBias[i] = static_cast<OutT>(v);
        hBiasf[i] = static_cast<double>(static_cast<float>(hBias[i]));
    }}

    InT *dA = nullptr, *dB = nullptr;
    OutT *dD = nullptr, *dBias = nullptr;
    if (cudaMalloc(&dA, (size_t)M * K * sizeof(InT)) != cudaSuccess) return 3;
    if (cudaMalloc(&dB, (size_t)K * N * sizeof(InT)) != cudaSuccess) return 3;
    if (cudaMalloc(&dD, (size_t)M * N * sizeof(OutT)) != cudaSuccess) return 3;
    if (cudaMalloc(&dBias, (size_t)N * sizeof(OutT)) != cudaSuccess) return 3;
    cudaMemcpy(dA, hA.data(), (size_t)M * K * sizeof(InT), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), (size_t)K * N * sizeof(InT), cudaMemcpyHostToDevice);
    cudaMemcpy(dBias, hBias.data(), (size_t)N * sizeof(OutT), cudaMemcpyHostToDevice);

    {launcher}(nullptr, dA, dB, nullptr, dD, dBias, M, N, K, 1.0f, 0.0f);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {{ fprintf(stderr, "launch error: %s\\n", cudaGetErrorString(err)); return 4; }}
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {{ fprintf(stderr, "runtime error: %s\\n", cudaGetErrorString(err)); return 5; }}
    cudaMemcpy(hD.data(), dD, (size_t)M * N * sizeof(OutT), cudaMemcpyDeviceToHost);

    double max_abs = 0.0, max_rel = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    int non_finite = 0;
    for (int r = 0; r < M; ++r) {{
        for (int c = 0; c < N; ++c) {{
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += hAf[(size_t)r * K + k] * hBf[(size_t)k * N + c];
            ref += hBiasf[c];
            ref = 0.5 * ref * (1.0 + std::tanh(0.7978845608 * (ref + 0.044715 * ref * ref * ref)));
            double got = static_cast<double>(static_cast<float>(hD[(size_t)r * N + c]));
            if (!std::isfinite(got)) {{ ++non_finite; continue; }}
            double diff = std::abs(got - ref);
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(1e-6, std::abs(ref)));
            dot += got * ref; na += got * got; nb += ref * ref;
        }}
    }}
    double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    printf("NUM|%.6f|%.6f|%.8f|%d\\n", max_abs, max_rel, cos_sim, non_finite);
    cudaFree(dA); cudaFree(dB); cudaFree(dD); cudaFree(dBias);
    return 0;
}}
"""
        cu_path.write_text(harness, encoding="utf-8")
        num_jobs.append((dt_name, cu_path, bin_path, f"{art.block_m}x{art.block_n}x{art.block_k} s={art.stages}"))

    # --- Part B: Live GPU performance benchmark across shapes x {fp16, bf16, fp8_e4m3} ---
    perf_jobs: List[Tuple[str, Tuple[int, int, int], Path, Path, str]] = []
    for dt_name in ("fp16", "bf16", "fp8_e4m3"):
        for m, n, k in shapes:
            art = atlas_mod.compile_gemm(
                m, n, k, dtype=dt_name, target="rtx5070ti", epilogue="none", autotune=True
            )
            m_kname = re.search(r"void\s+(atlas_gemm_[A-Za-z0-9_]+)\s*\(", art.source)
            kname = m_kname.group(1) if m_kname else ""
            m_blk = re.search(r"__launch_bounds__\((\d+)", art.source)
            blk_threads = int(m_blk.group(1)) if m_blk else 256
            cu_path = work_dir / f"atlas_sm120_perf_{dt_name}_{m}x{n}x{k}.cu"
            bin_path = work_dir / f"atlas_sm120_perf_{dt_name}_{m}x{n}x{k}"
            tma_dt = tma_dt_map[dt_name]
            harness = f"""{art.source}

#include <algorithm>
#include <cstdio>
#include <vector>

int main() {{
    if (cuInit(0) != CUDA_SUCCESS) return 2;
    const int M = {m}, N = {n}, K = {k};
    InT *dA = nullptr, *dB = nullptr;
    OutT *dD = nullptr;
    if (cudaMalloc(&dA, (size_t)M * K * sizeof(InT)) != cudaSuccess) return 3;
    if (cudaMalloc(&dB, (size_t)K * N * sizeof(InT)) != cudaSuccess) return 3;
    if (cudaMalloc(&dD, (size_t)M * N * sizeof(OutT)) != cudaSuccess) return 3;
    cudaMemset(dA, 0x3c, (size_t)M * K * sizeof(InT));
    cudaMemset(dB, 0x3c, (size_t)K * N * sizeof(InT));
    cudaMemset(dD, 0x00, (size_t)M * N * sizeof(OutT));

    constexpr uint32_t kAtomCols = static_cast<uint32_t>(64 / sizeof(InT));
    CUtensorMap tma_a{{}}, tma_b{{}};
    cuuint64_t gdim_a[2] = {{(cuuint64_t)K, (cuuint64_t)M}}, gstr_a[1] = {{(cuuint64_t)K * sizeof(InT)}};
    cuuint32_t bdim_a[2] = {{kAtomCols, (cuuint32_t)kBlockM}}, estr[2] = {{1u, 1u}};
    cuTensorMapEncodeTiled(&tma_a, {tma_dt}, 2, dA, gdim_a, gstr_a, bdim_a, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    cuuint64_t gdim_b[2] = {{(cuuint64_t)N, (cuuint64_t)K}}, gstr_b[1] = {{(cuuint64_t)N * sizeof(InT)}};
    cuuint32_t bdim_b[2] = {{kAtomCols, (cuuint32_t)kBlockK}};
    cuTensorMapEncodeTiled(&tma_b, {tma_dt}, 2, dB, gdim_b, gstr_b, bdim_b, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

    const size_t smem = {art.shared_mem_bytes};
    cudaFuncSetAttribute((const void*){kname}, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    dim3 grid((N + kBlockN - 1) / kBlockN, (M + kBlockM - 1) / kBlockM, 1);
    dim3 block({blk_threads}, 1, 1);

    for (int i = 0; i < 10; ++i) {{
        {kname}<<<grid, block, smem>>>(tma_a, tma_b, nullptr, dD, M, N, K, 1.0f, 0.0f);
    }}
    if (cudaDeviceSynchronize() != cudaSuccess) return 4;

    cudaEvent_t s, e;
    cudaEventCreate(&s); cudaEventCreate(&e);
    std::vector<float> times_us;
    times_us.reserve(40);
    for (int i = 0; i < 40; ++i) {{
        cudaEventRecord(s);
        {kname}<<<grid, block, smem>>>(tma_a, tma_b, nullptr, dD, M, N, K, 1.0f, 0.0f);
        cudaEventRecord(e);
        if (cudaEventSynchronize(e) != cudaSuccess) return 5;
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, s, e);
        times_us.push_back(ms * 1000.0f);
    }}
    std::sort(times_us.begin(), times_us.end());
    float med = times_us[times_us.size() / 2];
    float p95 = times_us[(size_t)(times_us.size() * 95 / 100)];
    double tf = (2.0 * (double)M * (double)N * (double)K) / (med * 1e-6) / 1e12;
    printf("PERF|%.3f|%.3f|%.2f\\n", med, p95, tf);
    cudaEventDestroy(s); cudaEventDestroy(e);
    cudaFree(dA); cudaFree(dB); cudaFree(dD);
    return 0;
}}
"""
            cu_path.write_text(harness, encoding="utf-8")
            perf_jobs.append((dt_name, (m, n, k), cu_path, bin_path, f"{art.block_m}x{art.block_n}x{art.block_k}, s={art.stages}"))

    # Compile all harnesses in parallel, then execute sequentially on GPU for clean timing.
    compile_targets = [(cu, bp) for _, cu, bp, _ in num_jobs] + [(cu, bp) for _, _, cu, bp, _ in perf_jobs]
    compile_status: Dict[Path, CmdResult] = {}
    max_workers = max(1, min(4, os.cpu_count() or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(run_cmd, [nvcc_bin, "-O3", "-arch=sm_120", str(cu), "-o", str(bp), "-lcuda"], timeout=120): bp
            for cu, bp in compile_targets
        }
        for fut, bp in futs.items():
            compile_status[bp] = fut.result()

    numerical_rows: List[Dict[str, Any]] = []
    for dt_name, _, bp, tile_desc in num_jobs:
        c_res = compile_status[bp]
        if c_res.returncode != 0:
            numerical_rows.append({
                "dtype": dt_name, "shape": f"{num_m}x{num_n}x{num_k}", "epilogue": "bias_gelu",
                "tile": tile_desc, "status": "COMPILE_FAIL",
                "reason": summarize_error(c_res.stderr or c_res.stdout),
            })
            continue
        r_res = run_cmd([str(bp)], timeout=45)
        if r_res.returncode != 0:
            numerical_rows.append({
                "dtype": dt_name, "shape": f"{num_m}x{num_n}x{num_k}", "epilogue": "bias_gelu",
                "tile": tile_desc, "status": "RUNTIME_FAIL",
                "reason": summarize_error(r_res.stderr or r_res.stdout),
            })
            continue
        m_num = re.search(r"NUM\|([0-9.eE+-]+)\|([0-9.eE+-]+)\|([0-9.eE+-]+)\|(\d+)", r_res.stdout)
        if m_num:
            max_abs = float(m_num.group(1))
            max_rel = float(m_num.group(2))
            cos_sim = float(m_num.group(3))
            non_fin = int(m_num.group(4))
            tol = tolerances[dt_name]
            passed = (non_fin == 0 and max_abs <= tol and cos_sim >= 0.999)
            numerical_rows.append({
                "dtype": dt_name, "shape": f"{num_m}x{num_n}x{num_k}", "epilogue": "bias_gelu",
                "tile": tile_desc, "status": "PASS" if passed else "FAIL",
                "max_abs": max_abs, "max_rel": max_rel, "cosine": cos_sim,
                "non_finite": non_fin, "tol": tol,
            })
        else:
            numerical_rows.append({
                "dtype": dt_name, "shape": f"{num_m}x{num_n}x{num_k}", "epilogue": "bias_gelu",
                "tile": tile_desc, "status": "FAIL", "reason": "No numerical output captured",
            })

    perf_rows: List[Dict[str, Any]] = []
    for dt_name, (m, n, k), _, bp, tile_desc in perf_jobs:
        shape_str = f"{m}x{n}x{k}"
        c_res = compile_status[bp]
        if c_res.returncode != 0:
            perf_rows.append({
                "dtype": dt_name, "shape": shape_str, "tile": tile_desc,
                "status": "COMPILE_FAIL", "reason": summarize_error(c_res.stderr or c_res.stdout),
            })
            continue
        r_res = run_cmd([str(bp)], timeout=60)
        if r_res.returncode != 0:
            perf_rows.append({
                "dtype": dt_name, "shape": shape_str, "tile": tile_desc,
                "status": "RUNTIME_FAIL", "reason": summarize_error(r_res.stderr or r_res.stdout),
            })
            continue
        m_p = re.search(r"PERF\|([0-9.]+)\|([0-9.]+)\|([0-9.]+)", r_res.stdout)
        if m_p:
            perf_rows.append({
                "dtype": dt_name, "shape": shape_str, "tile": tile_desc,
                "status": "PASS",
                "median_us": float(m_p.group(1)),
                "p95_us": float(m_p.group(2)),
                "tflops": float(m_p.group(3)),
            })

    num_pass = sum(1 for r in numerical_rows if r["status"] == "PASS")
    perf_pass = sum(1 for r in perf_rows if r["status"] == "PASS")
    all_ok = (num_pass == len(numerical_rows) and perf_pass == len(perf_rows) and len(numerical_rows) > 0)
    return {
        "status": "PASS" if all_ok else "FAIL",
        "target": "rtx5070ti",
        "mode": "sm120_full",
        "numerical_rows": numerical_rows,
        "perf_rows": perf_rows,
        "num_pass": num_pass,
        "num_total": len(numerical_rows),
        "perf_pass": perf_pass,
        "perf_total": len(perf_rows),
    }


def run_atlas_kernel_smoke_launch(
    gpu: Dict[str, Any],
    shapes: Sequence[Tuple[int, int, int]],
    atlas_mod: Any,
    work_dir: Path,
) -> Dict[str, Any]:
    """Attempts an isolated execution & verification of ATLAS-emitted kernels on a matched physical GPU."""
    target = gpu.get("atlas_target")
    if not target:
        return {
            "status": "SKIPPED",
            "target": "unmapped",
            "reason": f"Physical GPU ({gpu['name']}, {gpu['arch']}) is not one of ATLAS's supported targets",
        }

    if gpu["vendor"] == "NVIDIA" and target == "rtx5070ti":
        nvcc_bin = shutil.which("nvcc")
        if not nvcc_bin:
            return {"status": "SKIPPED", "target": target, "reason": "nvcc not found"}
        return _run_sm120_live_validation(shapes, atlas_mod, work_dir, nvcc_bin)

    M = N = K = 256
    art = atlas_mod.compile_gemm(M, N, K, dtype="fp16", target=target, epilogue="none", autotune=True)
    m_kname = re.search(r"void\s+(atlas_gemm_[A-Za-z0-9_]+)\s*\(", art.source)
    kernel_name = m_kname.group(1) if m_kname else ""
    if not kernel_name:
        return {"status": "SKIPPED", "target": target, "reason": "Could not locate kernel symbol in emitted source"}

    if gpu["vendor"] == "NVIDIA":
        nvcc_bin = shutil.which("nvcc")
        if not nvcc_bin:
            return {"status": "SKIPPED", "target": target, "reason": "nvcc not found"}
        if target in ("h100", "h200", "b200"):
            return {
                "status": "SKIPPED",
                "target": target,
                "reason": "TMA CUtensorMap host descriptor setup is not yet wired into host_stub_generator; offline PTX/CUBIN verified",
            }
        # Ampere A100 (sm_80) takes raw device pointers.
        smoke_cu = work_dir / f"atlas_smoke_{target}.cu"
        smoke_bin = work_dir / f"atlas_smoke_{target}"
        harness = f"""
{art.source}

#include <cstdio>
#include <cmath>
#include <vector>

int main() {{
    const int M = {M}, N = {N}, K = {K};
    __half *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *dBias = nullptr;
    if (cudaMalloc(&dA, (size_t)M * K * sizeof(__half)) != cudaSuccess) return 2;
    if (cudaMalloc(&dB, (size_t)K * N * sizeof(__half)) != cudaSuccess) return 2;
    if (cudaMalloc(&dC, (size_t)M * N * sizeof(__half)) != cudaSuccess) return 2;
    if (cudaMalloc(&dD, (size_t)M * N * sizeof(__half)) != cudaSuccess) return 2;
    if (cudaMalloc(&dBias, (size_t)N * sizeof(__half)) != cudaSuccess) return 2;
    cudaMemset(dA, 0x3c, (size_t)M * K * sizeof(__half));
    cudaMemset(dB, 0x3c, (size_t)K * N * sizeof(__half));
    cudaMemset(dC, 0x00, (size_t)M * N * sizeof(__half));
    cudaMemset(dD, 0x00, (size_t)M * N * sizeof(__half));
    cudaMemset(dBias, 0x00, (size_t)N * sizeof(__half));

    size_t smem = {art.shared_mem_bytes};
    cudaFuncSetAttribute((const void*){kernel_name}, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    dim3 grid((N + kBlockN - 1) / kBlockN, (M + kBlockM - 1) / kBlockM, 1);
    dim3 block({blk_threads}, 1, 1);

    cudaEvent_t s, e;
    cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    {kernel_name}<<<grid, block, smem>>>(dA, dB, dC, dD, dBias, M, N, K, 1.0f, 0.0f);
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {{
        fprintf(stderr, "launch error: %s\\n", cudaGetErrorString(launch_err));
        return 4;
    }}
    cudaEventRecord(e);
    cudaError_t sync_err = cudaEventSynchronize(e);
    if (sync_err != cudaSuccess) {{
        fprintf(stderr, "runtime error: %s\\n", cudaGetErrorString(sync_err));
        return 5;
    }}
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, s, e);
    std::vector<__half> hD((size_t)M * N);
    cudaMemcpy(hD.data(), dD, (size_t)M * N * sizeof(__half), cudaMemcpyDeviceToHost);
    int non_finite = 0;
    for (auto v : hD) {{
        float fv = __half2float(v);
        if (!std::isfinite(fv)) ++non_finite;
    }}
    printf("SMOKE|%.3f|%d\\n", ms * 1000.0f, non_finite);
    return 0;
}}
"""
        smoke_cu.write_text(harness, encoding="utf-8")
        c_res = run_cmd([nvcc_bin, "-O3", f"-arch={NVIDIA_TARGETS[target]['arch']}", str(smoke_cu), "-o", str(smoke_bin)], timeout=120)
        if c_res.returncode != 0:
            return {"status": "COMPILE_FAIL", "target": target, "reason": summarize_error(c_res.stderr or c_res.stdout)}
        r_res = run_cmd([str(smoke_bin)], timeout=30)
        if r_res.returncode != 0:
            return {"status": "RUNTIME_FAIL", "target": target, "reason": summarize_error(r_res.stderr or r_res.stdout)}
        m = re.search(r"SMOKE\|([0-9.]+)\|(\d+)", r_res.stdout)
        if m:
            lat_us = float(m.group(1))
            non_fin = int(m.group(2))
            tflops = (2.0 * M * N * K) / (lat_us * 1e-6) / 1e12 if lat_us > 0 else 0.0
            return {
                "status": "PASS" if non_fin == 0 else "NON_FINITE",
                "target": target,
                "shape": f"{M}x{N}x{K}",
                "dtype": "fp16",
                "latency_us": round(lat_us, 2),
                "tflops": round(tflops, 2),
                "non_finite": non_fin,
            }
        return {"status": "FAIL", "target": target, "reason": "No smoke output captured"}

    if gpu["vendor"] == "AMD":
        hipcc_bin = shutil.which("hipcc")
        if not hipcc_bin:
            return {"status": "SKIPPED", "target": target, "reason": "hipcc not found"}
        smoke_hip = work_dir / f"atlas_smoke_{target}.hip"
        smoke_bin = work_dir / f"atlas_smoke_{target}"
        harness = f"""
{art.source}

#include <cstdio>
#include <cmath>
#include <vector>

int main() {{
    const int M = {M}, N = {N}, K = {K};
    __half *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *dBias = nullptr;
    if (hipMalloc(&dA, (size_t)M * K * sizeof(__half)) != hipSuccess) return 2;
    if (hipMalloc(&dB, (size_t)K * N * sizeof(__half)) != hipSuccess) return 2;
    if (hipMalloc(&dC, (size_t)M * N * sizeof(__half)) != hipSuccess) return 2;
    if (hipMalloc(&dD, (size_t)M * N * sizeof(__half)) != hipSuccess) return 2;
    if (hipMalloc(&dBias, (size_t)N * sizeof(__half)) != hipSuccess) return 2;
    hipMemset(dA, 0x3c, (size_t)M * K * sizeof(__half));
    hipMemset(dB, 0x3c, (size_t)K * N * sizeof(__half));
    hipMemset(dC, 0x00, (size_t)M * N * sizeof(__half));
    hipMemset(dD, 0x00, (size_t)M * N * sizeof(__half));
    hipMemset(dBias, 0x00, (size_t)N * sizeof(__half));

    dim3 grid((N + kBlockN - 1) / kBlockN, (M + kBlockM - 1) / kBlockM, 1);
    dim3 block({blk_threads}, 1, 1);
    hipEvent_t s, e;
    hipEventCreate(&s); hipEventCreate(&e);
    hipEventRecord(s);
    hipLaunchKernelGGL({kernel_name}, grid, block, 0, 0, dA, dB, dC, dD, dBias, M, N, K, 1.0f, 0.0f);
    hipError_t launch_err = hipGetLastError();
    if (launch_err != hipSuccess) {{
        fprintf(stderr, "launch error: %s\\n", hipGetErrorString(launch_err));
        return 4;
    }}
    hipEventRecord(e);
    hipError_t sync_err = hipEventSynchronize(e);
    if (sync_err != hipSuccess) {{
        fprintf(stderr, "runtime error: %s\\n", hipGetErrorString(sync_err));
        return 5;
    }}
    float ms = 0.0f;
    hipEventElapsedTime(&ms, s, e);
    std::vector<__half> hD((size_t)M * N);
    hipMemcpy(hD.data(), dD, (size_t)M * N * sizeof(__half), hipMemcpyDeviceToHost);
    int non_finite = 0;
    for (auto v : hD) {{
        float fv = __half2float(v);
        if (!std::isfinite(fv)) ++non_finite;
    }}
    printf("SMOKE|%.3f|%d\\n", ms * 1000.0f, non_finite);
    return 0;
}}
"""
        smoke_hip.write_text(harness, encoding="utf-8")
        c_res = run_cmd(
            [hipcc_bin, "-O3", f"--offload-arch={AMD_TARGETS[target]['arch']}", str(smoke_hip), "-o", str(smoke_bin)],
            timeout=180,
        )
        if c_res.returncode != 0:
            return {"status": "COMPILE_FAIL", "target": target, "reason": summarize_error(c_res.stderr or c_res.stdout)}
        r_res = run_cmd([str(smoke_bin)], timeout=30)
        if r_res.returncode != 0:
            return {"status": "RUNTIME_FAIL", "target": target, "reason": summarize_error(r_res.stderr or r_res.stdout)}
        m = re.search(r"SMOKE\|([0-9.]+)\|(\d+)", r_res.stdout)
        if m:
            lat_us = float(m.group(1))
            non_fin = int(m.group(2))
            tflops = (2.0 * M * N * K) / (lat_us * 1e-6) / 1e12 if lat_us > 0 else 0.0
            return {
                "status": "PASS" if non_fin == 0 else "NON_FINITE",
                "target": target,
                "shape": f"{M}x{N}x{K}",
                "dtype": "fp16",
                "latency_us": round(lat_us, 2),
                "tflops": round(tflops, 2),
                "non_finite": non_fin,
            }
        return {"status": "FAIL", "target": target, "reason": "No smoke output captured"}

    return {"status": "SKIPPED", "target": target, "reason": "Unsupported GPU vendor"}


def run_physical_gpu_benchmarks(
    gpus: List[Dict[str, Any]],
    shapes: Sequence[Tuple[int, int, int]],
    *,
    enable_profile: bool,
    atlas_mod: Any,
    work_dir: Path,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "executed": False,
        "status": "SKIPPED",
        "reason": "No physical GPU detected",
        "vendor": None,
        "device_info": None,
        "baseline_lib": None,
        "baseline_rows": [],
        "atlas_smoke": None,
        "profiler_note": None,
    }
    if not gpus:
        return out

    primary = gpus[0]
    vendor = primary["vendor"]
    out["vendor"] = vendor

    if vendor == "NVIDIA":
        nvcc_bin = shutil.which("nvcc")
        if not nvcc_bin:
            out["reason"] = "NVIDIA GPU detected, but nvcc not found in PATH"
            return out
        src_path = work_dir / "cuda_hw_probe.cu"
        bin_path = work_dir / "cuda_hw_probe"
        src_path.write_text(CUDA_BASELINE_BENCH_SRC, encoding="utf-8")
        arch_flag = f"-arch={primary['arch']}" if primary["arch"].startswith("sm_") else ""
        compile_cmd = [nvcc_bin, "-O3", str(src_path), "-o", str(bin_path), "-lcublas"]
        if arch_flag:
            compile_cmd.insert(2, arch_flag)
        c_res = run_cmd(compile_cmd, timeout=120)
        if c_res.returncode != 0:
            out["status"] = "COMPILE_FAIL"
            out["reason"] = f"cuBLAS probe compile failed: {summarize_error(c_res.stderr or c_res.stdout)}"
            return out

        run_args = [str(bin_path)]
        for dt_name in ("fp16", "bf16"):
            for m, n, k in shapes:
                run_args.extend([dt_name, str(m), str(n), str(k)])
        r_res = run_cmd(run_args, timeout=120)
        if r_res.returncode != 0:
            out["status"] = "RUNTIME_FAIL"
            out["reason"] = f"cuBLAS probe runtime failed: {summarize_error(r_res.stderr or r_res.stdout)}"
            return out

        out["executed"] = True
        out["status"] = "PASS"
        out["reason"] = ""
        out["baseline_lib"] = "cuBLAS (`cublasGemmEx`, FP32 accumulate)"
        for line in r_res.stdout.splitlines():
            if line.startswith("DEVICE|"):
                p = line.split("|")
                if len(p) >= 7:
                    out["device_info"] = {
                        "name": p[1], "arch": p[2], "sms_or_cus": int(p[3]),
                        "memory_gib": float(p[4]),
                        "driver_ver": format_cuda_version(p[5]),
                        "runtime_ver": format_cuda_version(p[6]),
                        "atlas_target": primary.get("atlas_target"),
                    }
            elif line.startswith("RESULT|"):
                p = line.split("|")
                if len(p) >= 8:
                    out["baseline_rows"].append({
                        "dtype": p[1],
                        "m": int(p[2]), "n": int(p[3]), "k": int(p[4]),
                        "shape": f"{p[2]}x{p[3]}x{p[4]}",
                        "median_us": float(p[5]),
                        "p95_us": float(p[6]),
                        "tflops": float(p[7]),
                    })

        out["atlas_smoke"] = run_atlas_kernel_smoke_launch(primary, shapes, atlas_mod, work_dir)
        if out["atlas_smoke"] and out["atlas_smoke"].get("status") in (
            "FAIL", "COMPILE_FAIL", "RUNTIME_FAIL", "NON_FINITE"
        ):
            out["status"] = "FAIL"

        if enable_profile and shutil.which("ncu"):
            m0, n0, k0 = shapes[0]
            p_res = run_cmd(
                [
                    shutil.which("ncu"),  # type: ignore[list-item]
                    "--launch-skip", "10", "--launch-count", "1",
                    "--metrics",
                    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed",
                    str(bin_path), "fp16", str(m0), str(n0), str(k0),
                ],
                timeout=120,
            )
            if p_res.returncode == 0:
                excerpt = [ln.strip() for ln in p_res.stdout.splitlines() if "%" in ln or "sm__" in ln or "dram__" in ln]
                out["profiler_note"] = "ncu PASS: " + ("; ".join(excerpt[:4]) if excerpt else "profile collected")
            else:
                out["profiler_note"] = f"ncu failed/unavailable: {summarize_error(p_res.stderr or p_res.stdout)}"
        return out

    if vendor == "AMD":
        hipcc_bin = shutil.which("hipcc")
        if not hipcc_bin:
            out["reason"] = "AMD GPU detected, but hipcc not found in PATH"
            return out
        src_path = work_dir / "hip_hw_probe.hip"
        bin_path = work_dir / "hip_hw_probe"
        src_path.write_text(HIP_BASELINE_BENCH_SRC, encoding="utf-8")

        has_rocblas = Path("/opt/rocm/include/rocblas/rocblas.h").exists()
        compile_cmd = [hipcc_bin, "-O3", str(src_path), "-o", str(bin_path)]
        if primary["arch"].startswith("gfx"):
            compile_cmd.insert(2, f"--offload-arch={primary['arch']}")
        if has_rocblas:
            compile_cmd.extend(["-DATLAS_HAS_ROCBLAS", "-lrocblas"])
        c_res = run_cmd(compile_cmd, timeout=180)
        if c_res.returncode != 0 and has_rocblas:
            # Retry device-query-only without rocblas if linking failed.
            has_rocblas = False
            compile_cmd = [hipcc_bin, "-O3", str(src_path), "-o", str(bin_path)]
            if primary["arch"].startswith("gfx"):
                compile_cmd.insert(2, f"--offload-arch={primary['arch']}")
            c_res = run_cmd(compile_cmd, timeout=180)
        if c_res.returncode != 0:
            out["status"] = "COMPILE_FAIL"
            out["reason"] = f"HIP probe compile failed: {summarize_error(c_res.stderr or c_res.stdout)}"
            return out

        run_args = [str(bin_path)]
        if has_rocblas:
            for dt_name in ("fp16", "bf16"):
                for m, n, k in shapes:
                    run_args.extend([dt_name, str(m), str(n), str(k)])
        r_res = run_cmd(run_args, timeout=120)
        if r_res.returncode != 0:
            out["status"] = "RUNTIME_FAIL"
            out["reason"] = f"HIP probe runtime failed: {summarize_error(r_res.stderr or r_res.stdout)}"
            return out

        out["executed"] = True
        out["status"] = "PASS"
        out["reason"] = "" if has_rocblas else "rocBLAS unavailable; device query completed"
        out["baseline_lib"] = "rocBLAS (`rocblas_gemm_ex`, FP32 accumulate)" if has_rocblas else "HIP device query only"
        for line in r_res.stdout.splitlines():
            if line.startswith("DEVICE|"):
                p = line.split("|")
                if len(p) >= 7:
                    out["device_info"] = {
                        "name": p[1], "arch": p[2], "sms_or_cus": int(p[3]),
                        "memory_gib": float(p[4]),
                        "driver_ver": format_cuda_version(p[5]),
                        "runtime_ver": format_cuda_version(p[6]),
                        "atlas_target": primary.get("atlas_target"),
                    }
            elif line.startswith("RESULT|"):
                p = line.split("|")
                if len(p) >= 8:
                    out["baseline_rows"].append({
                        "dtype": p[1],
                        "m": int(p[2]), "n": int(p[3]), "k": int(p[4]),
                        "shape": f"{p[2]}x{p[3]}x{p[4]}",
                        "median_us": float(p[5]),
                        "p95_us": float(p[6]),
                        "tflops": float(p[7]),
                    })

        out["atlas_smoke"] = run_atlas_kernel_smoke_launch(primary, shapes, atlas_mod, work_dir)
        if out["atlas_smoke"] and out["atlas_smoke"].get("status") in (
            "FAIL", "COMPILE_FAIL", "RUNTIME_FAIL", "NON_FINITE"
        ):
            out["status"] = "FAIL"

        if enable_profile and shutil.which("rocprofv3") and has_rocblas:
            m0, n0, k0 = shapes[0]
            prof_dir = work_dir / "rocprof_tmp"
            prof_dir.mkdir(exist_ok=True)
            p_res = run_cmd(
                [
                    shutil.which("rocprofv3"),  # type: ignore[list-item]
                    "--pmc", "SQ_INSTS_MFMA,SQ_LDS_BANK_CONFLICT,TCC_HIT,TCC_MISS,FETCH_SIZE,WRITE_SIZE",
                    "-d", str(prof_dir), "--",
                    str(bin_path), "fp16", str(m0), str(n0), str(k0),
                ],
                timeout=180,
            )
            if p_res.returncode == 0:
                csvs = list(prof_dir.rglob("*.csv"))
                out["profiler_note"] = f"rocprofv3 PASS ({len(csvs)} CSV files captured)"
            else:
                out["profiler_note"] = f"rocprofv3 failed: {summarize_error(p_res.stderr or p_res.stdout)}"
        return out

    return out


def collect_analytical_roofline(
    atlas_mod: Any,
    shapes: Sequence[Tuple[int, int, int]],
) -> Dict[str, Any]:
    single_gpu: List[Dict[str, Any]] = []
    # Reference 4096^3 across all 7 targets for direct comparison with docs/experiments/gemm_roofline_analysis.md
    for target in ALL_TARGETS:
        row: Dict[str, Any] = {"target": target}
        for dt_name in ("fp16", "bf16", "fp8_e4m3"):
            art = atlas_mod.compile_gemm(
                4096, 4096, 4096, dtype=dt_name, target=target, epilogue="bias_gelu", autotune=True
            )
            row[dt_name] = {
                "tflops": round(art.achieved_tflops, 2),
                "total_us": round(art.total_us, 2),
                "tile": f"{art.block_m}x{art.block_n}x{art.block_k}",
                "stages": art.stages,
                "smem_bytes": art.shared_mem_bytes,
                "tmem_bytes": art.tmem_bytes,
                "ai": round(art.arithmetic_intensity, 1),
                "arch": art.arch,
                "device": art.device,
                "bank_conflicts": art.bank_conflicts,
            }
        single_gpu.append(row)

    # Also evaluate exact (shape, dtype) pairs for matched-target residual comparison
    by_target_shape: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for target in ALL_TARGETS:
        for m, n, k in shapes:
            shape_str = f"{m}x{n}x{k}"
            for dt_name in ("fp16", "bf16", "fp8_e4m3"):
                art = atlas_mod.compile_gemm(
                    m, n, k, dtype=dt_name, target=target, epilogue="none", autotune=True
                )
                by_target_shape[(target, shape_str, dt_name)] = {
                    "tflops": round(art.achieved_tflops, 2),
                    "total_us": round(art.total_us, 2),
                    "tile": f"{art.block_m}x{art.block_n}x{art.block_k}",
                    "stages": art.stages,
                    "ai": round(art.arithmetic_intensity, 1),
                    "arch": art.arch,
                }

    scaleout_8gpu: List[Dict[str, Any]] = []
    for target in ALL_TARGETS:
        rp = atlas_mod.compile_gemm(
            4096, 4096, 16384, dtype="fp16", target=target, sharding="row_parallel", world_size=8, autotune=True
        )
        flux_fp16 = atlas_mod.compile_gemm(
            4096, 4096, 16384, dtype="fp16", target=target, sharding="fused_gemm_rs", world_size=8, autotune=True
        )
        flux_fp8 = atlas_mod.compile_gemm(
            4096, 4096, 16384, dtype="fp8_e4m3", target=target, sharding="fused_gemm_rs", world_size=8, autotune=True
        )
        speedup = (rp.total_us / flux_fp16.total_us) if flux_fp16.total_us > 0 else 0.0
        scaleout_8gpu.append({
            "target": target,
            "arch": rp.arch,
            "rp_tflops": round(rp.achieved_tflops, 1),
            "rp_comm_us": round(rp.comm_us, 1),
            "flux_fp16_tflops": round(flux_fp16.achieved_tflops, 1),
            "flux_fp16_us": round(flux_fp16.total_us, 1),
            "flux_speedup": round(speedup, 2),
            "flux_fp8_tflops": round(flux_fp8.achieved_tflops, 1),
        })

    return {
        "single_gpu_4096": single_gpu,
        "by_target_shape": by_target_shape,
        "scaleout_8gpu": scaleout_8gpu,
    }


def format_resources(row: Dict[str, Any]) -> str:
    res = row.get("resources") or {}
    if row.get("vendor") == "NVIDIA":
        parts = []
        if res.get("registers") is not None:
            parts.append(f"{res['registers']} regs")
        if res.get("smem_bytes") is not None:
            parts.append(f"{res['smem_bytes']} B smem")
        spill = (res.get("spill_stores_bytes") or 0) + (res.get("spill_loads_bytes") or 0)
        parts.append(f"{spill} B spill")
        return ", ".join(parts) if parts else "-"
    if row.get("vendor") == "AMD":
        parts = []
        if res.get("vgprs") is not None:
            parts.append(f"{res['vgprs']} VGPR")
        if res.get("agprs") is not None:
            parts.append(f"{res['agprs']} AGPR")
        if res.get("sgprs") is not None:
            parts.append(f"{res['sgprs']} SGPR")
        if res.get("lds_bytes") is not None:
            parts.append(f"{res['lds_bytes']} B LDS")
        if res.get("scratch_bytes"):
            parts.append(f"{res['scratch_bytes']} B scratch")
        return ", ".join(parts) if parts else "-"
    return "-"


def render_markdown_report(
    env: Dict[str, Any],
    host_meta: Dict[str, Any],
    offline: Dict[str, Any],
    hw: Dict[str, Any],
    analytical: Optional[Dict[str, Any]],
    repro_cmd: str,
) -> str:
    lines: List[str] = []
    gpus = env["gpus"]
    gpu_headline = ", ".join(f"{g['name']} (`{g['arch']}`)" for g in gpus) if gpus else "None detected (CPU-only host)"

    # Compute summary counts
    build_ok = host_meta.get("build", {}).get("status") == "PASS"
    ctest_list = host_meta.get("ctest", {}).get("tests", [])
    ctest_pass = sum(1 for t in ctest_list if t.get("status") == "PASS")
    ctest_total = len(ctest_list)
    py_list = host_meta.get("python_tests", [])
    py_pass = sum(1 for t in py_list if t.get("status") == "PASS")
    py_total = len(py_list)

    dyn_rows = [r for r in offline["dynamic"] if r["status"] in ("PASS", "FAIL")]
    dyn_pass = sum(1 for r in dyn_rows if r["status"] == "PASS")
    shard_rows = [r for r in offline["shards"] if r["status"] in ("PASS", "FAIL")]
    shard_pass = sum(1 for r in shard_rows if r["status"] == "PASS")

    lines.append("# ATLAS-GlassBox Cloud Verification & Roofline Report")
    lines.append("")
    lines.append(f"> **Generated**: {env['timestamp_local']} ({env['timestamp_utc']})  ")
    lines.append(f"> **Host**: `{env['hostname']}` — {env['os']}  ")
    lines.append(f"> **Git Revision**: `{env['git']['branch']}@{env['git']['commit']}` ({env['git']['dirty']})  ")
    lines.append(f"> **Detected GPU(s)**: {gpu_headline}")
    lines.append("")
    lines.append("> **Provenance Classification Notice (ADR 003 / Glass-Box Standard)**")
    lines.append("> Every metric in this report is explicitly tagged with its verification provenance so analytical projections are never conflated with physical GPU measurements:")
    lines.append("> - **`HOST_VERIFIED`**: Host C++17 build, `ctest` unit tests, and Python DSL integration tests.")
    lines.append("> - **`OFFLINE_COMPILE`**: Real vendor compiler (`nvcc -cubin` / `hipcc`) compilation & static resource audit (registers, SMEM/LDS, spills, binary size) without physical GPU execution.")
    lines.append("> - **`MEASURED_HW`**: Live measurements executed and timed on physical GPU silicon (device query, `cuBLAS`/`rocBLAS` GEMM events, arch-matched ATLAS kernel smoke launch, and optional hardware profiler counters).")
    lines.append("> - **`ESTIMATED_MODEL`**: Analytical roofline & multi-GPU scale-out estimates from `atlas.compile_gemm()` (`AnalyticalRooflineModel`), **not** physical hardware measurements.")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 1: Scorecard
    lines.append("## 1. Verification Scorecard")
    lines.append("")
    lines.append("| Stage | Provenance | Status | Summary |")
    lines.append("| :--- | :--- | :-: | :--- |")

    b_info = host_meta.get("build", {})
    b_stat = b_info.get("status", "SKIPPED")
    b_sum = (
        f"Elapsed `{b_info.get('elapsed_s', 0):.1f}s`, warnings `{b_info.get('warnings', 0)}`"
        if b_stat != "SKIPPED" else "Skipped (`--skip-build`)"
    )
    lines.append(f"| C++17 CMake Build | `HOST_VERIFIED` | **{b_stat}** | {b_sum} |")

    ct_stat = host_meta.get("ctest", {}).get("status", "SKIPPED")
    ct_sum = f"`{ctest_pass} / {ctest_total}` C++ unit tests passed (`{host_meta.get('ctest', {}).get('elapsed_s', 0):.2f}s`)" if ctest_total else ct_stat
    lines.append(f"| C++ Unit Tests (`ctest`) | `HOST_VERIFIED` | **{ct_stat}** | {ct_sum} |")

    py_stat = "PASS" if (py_total > 0 and py_pass == py_total) else ("FAIL" if py_total > 0 else "SKIPPED")
    py_sum = f"`{py_pass} / {py_total}` Python E2E suites passed" if py_total else "Skipped"
    lines.append(f"| Python E2E Integration | `HOST_VERIFIED` | **{py_stat}** | {py_sum} |")

    if dyn_rows:
        oc_stat = "PASS" if dyn_pass == len(dyn_rows) else "FAIL"
        oc_sum = f"Dynamic codegen `{dyn_pass} / {len(dyn_rows)}` PASS"
        if shard_rows:
            oc_sum += f", generated shards `{shard_pass} / {len(shard_rows)}` PASS"
    else:
        oc_stat = "SKIPPED"
        oc_sum = "Neither `nvcc` nor `hipcc` matched selected targets"
    lines.append(f"| Offline Kernel Compilation | `OFFLINE_COMPILE` | **{oc_stat}** | {oc_sum} |")

    if hw["executed"]:
        hw_sum = f"{hw['device_info']['name']} (`{hw['device_info']['arch']}`), {len(hw['baseline_rows'])} live baseline points"
        smoke = hw.get("atlas_smoke")
        if smoke and smoke.get("mode") == "sm120_full":
            num_lbl = "PASS" if smoke["num_pass"] == smoke["num_total"] else "FAIL"
            perf_lbl = "PASS" if smoke["perf_pass"] == smoke["perf_total"] else "FAIL"
            hw_sum += f"; ATLAS numerical `{smoke['num_pass']}/{smoke['num_total']}` {num_lbl}, perf `{smoke['perf_pass']}/{smoke['perf_total']}` {perf_lbl}"
        elif smoke:
            hw_sum += f"; ATLAS smoke: `{smoke['status']}`"
    else:
        hw_sum = hw.get("reason") or "Skipped"
    lines.append(f"| Physical GPU Benchmark & Verification | `MEASURED_HW` | **{hw['status']}** | {hw_sum} |")

    an_stat = "PASS" if analytical else "SKIPPED"
    an_sum = "8-target (7 datacenter + 1 workstation `sm_120`) single-GPU (`4096³`) & 8-GPU Flux projections computed" if analytical else "Skipped (bridge unavailable)"
    lines.append(f"| Analytical Roofline Baseline | `ESTIMATED_MODEL` | **{an_stat}** | {an_sum} |")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 2: Environment & Hardware Snapshot
    lines.append("## 2. Environment, Toolchain & Hardware Snapshot")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Host / OS | `{env['hostname']}` — {env['os']} |")
    lines.append(f"| CPU / RAM | {env['cpu']['cpu_model']} (`{env['cpu']['cpu_cores']}` logical cores) / {env['cpu']['ram_total']} |")
    lines.append(f"| Git | `{env['git']['branch']}@{env['git']['commit']}` (`{env['git']['dirty']}`) |")
    for k, label in (
        ("cmake", "CMake"),
        ("ninja", "Ninja"),
        ("cxx", "C++ Compiler"),
        ("python3", "Python"),
        ("nvcc", "CUDA Toolkit (`nvcc`)"),
        ("ncu", "Nsight Compute (`ncu`)"),
        ("hipcc", "ROCm HIP (`hipcc`)"),
        ("rocprofv3", "ROCProfiler (`rocprofv3`)"),
    ):
        val = env["tools"].get(k) or "_not installed_"
        lines.append(f"| {label} | {val} |")
    lines.append("")

    if gpus:
        lines.append("### Detected Physical GPUs (`MEASURED_HW` Inventory)")
        lines.append("")
        lines.append("| Index | Vendor | Device Name | Arch | Memory | Driver / Runtime | Matched ATLAS Target |")
        lines.append("| :-: | :--- | :--- | :--- | :--- | :--- | :--- |")
        for g in gpus:
            mapped = f"`{g['atlas_target']}`" if g.get("atlas_target") else "_unmapped (non-datacenter / custom)_"
            lines.append(
                f"| {g['index']} | {g['vendor']} | {g['name']} | `{g['arch']}` | {g['memory']} | {g['driver']} | {mapped} |"
            )
        lines.append("")
    else:
        lines.append("_No physical NVIDIA or AMD GPUs were detected on this host._")
        lines.append("")

    lines.append("---")
    lines.append("")

    # Section 3: Host Build & Test Results
    lines.append("## 3. Host Build, Unit Tests & Python Integration (`HOST_VERIFIED`)")
    lines.append("")
    if ctest_list:
        lines.append("### C++ Unit Tests (`ctest`)")
        lines.append("")
        lines.append("| # | Test Target | Status | Duration |")
        lines.append("| :-: | :--- | :-: | ---: |")
        for idx, t in enumerate(ctest_list, 1):
            lines.append(f"| {idx} | `{t['name']}` | **{t['status']}** | {t['elapsed_s']:.2f} s |")
        lines.append("")
    if py_list:
        lines.append("### Python Integration Suites")
        lines.append("")
        lines.append("| Suite | Status | Duration | Notes |")
        lines.append("| :--- | :-: | ---: | :--- |")
        for t in py_list:
            note = t.get("note") or "-"
            lines.append(f"| `{t['name']}` | **{t['status']}** | {t['elapsed_s']:.2f} s | {note} |")
        lines.append("")
    if not build_ok and b_info.get("error_excerpt"):
        lines.append("### Build Diagnostics")
        lines.append("```text")
        lines.append(b_info["error_excerpt"])
        lines.append("```")
        lines.append("")

    lines.append("---")
    lines.append("")

    # Section 4: Offline Kernel Compilation
    lines.append("## 4. Offline Kernel Compilation & Resource Audit (`OFFLINE_COMPILE`)")
    lines.append("")
    lines.append("> **Scope Notice**: Compiles ATLAS-emitted kernels through real vendor toolchains (`nvcc -cubin -Xptxas=-v` / `hipcc -c -O3`) to verify ISA/PTX/ROCDL assembly legality and register/SMEM/LDS/spill budgets. Does **not** verify runtime execution or numerical accuracy.")
    lines.append("")

    lines.append("### 4.1 Dynamic Codegen (`atlas.compile_gemm`, `4096×4096×4096`, `bias_gelu`)")
    lines.append("")
    lines.append("| Target | Arch | Dtype | Status | Binary Size | Compiler Resource Summary | Time | Notes |")
    lines.append("| :--- | :--- | :--- | :-: | ---: | :--- | ---: | :--- |")
    for r in offline["dynamic"]:
        sz = f"{r['binary_bytes']:,} B" if r.get("binary_bytes") else "-"
        t_s = f"{r['elapsed_s']:.2f} s" if "elapsed_s" in r else "-"
        note = r.get("reason") or "-"
        lines.append(
            f"| `{r['target']}` | `{r['arch']}` | `{r['dtype']}` | **{r['status']}** | {sz} | {format_resources(r)} | {t_s} | {note} |"
        )
    lines.append("")

    if offline["shards"]:
        lines.append("### 4.2 Representative Generated Kernel Shards (`generated/`)")
        lines.append("")
        lines.append("| Target | Arch | Dtype | Shard File | Status | Binary Size | Compiler Resource Summary | Time |")
        lines.append("| :--- | :--- | :--- | :--- | :-: | ---: | :--- | ---: |")
        for r in offline["shards"]:
            sz = f"{r['binary_bytes']:,} B" if r.get("binary_bytes") else "-"
            t_s = f"{r['elapsed_s']:.2f} s" if "elapsed_s" in r else "-"
            lines.append(
                f"| `{r['target']}` | `{r['arch']}` | `{r['dtype']}` | `{r['file']}` | **{r['status']}** | {sz} | {format_resources(r)} | {t_s} |"
            )
        lines.append("")

    lines.append("---")
    lines.append("")

    # Section 5: Physical GPU Execution & Baseline Telemetry
    lines.append("## 5. Physical GPU Execution & Vendor Baseline (`MEASURED_HW`)")
    lines.append("")
    if hw["executed"] and hw.get("device_info"):
        d = hw["device_info"]
        lines.append(
            f"- **Active Device**: `{d['name']}` (`{d['arch']}`, `{d['sms_or_cus']}` SMs/CUs, `{d['memory_gib']:.1f} GiB` HBM/VRAM, "
            f"driver `{d['driver_ver']}`, runtime `{d['runtime_ver']}`)"
        )
        lines.append(f"- **Measured Vendor Baseline**: {hw['baseline_lib']}")
        if hw.get("profiler_note"):
            lines.append(f"- **Hardware Profiler**: `{hw['profiler_note']}`")
        lines.append("")

        if hw["baseline_rows"]:
            lines.append("### 5.1 Live Vendor GEMM Measurements (`MEASURED_HW` — 10 warmup + 40 timed iterations)")
            lines.append("")
            lines.append("| Provenance | Device (`Arch`) | Shape | Dtype | Median Latency | P95 Latency | Measured TFLOPS |")
            lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: |")
            for r in hw["baseline_rows"]:
                lines.append(
                    f"| `MEASURED_HW` | {d['name']} (`{d['arch']}`) | `{r['shape']}` | `{r['dtype']}` | "
                    f"{r['median_us']:.1f} us | {r['p95_us']:.1f} us | **{r['tflops']:.2f} TF** |"
                )
            lines.append("")

        smoke = hw.get("atlas_smoke")
        if smoke:
            if smoke.get("mode") == "sm120_full":
                lines.append("### 5.2 ATLAS Emitted Kernel Numerical Verification (`MEASURED_HW` vs FP64 CPU Reference)")
                lines.append("")
                lines.append("Executes unmodified ATLAS-emitted `sm_120` 1-CTA TMA (`SWIZZLE_64B`) + `ldmatrix` + `mma.sync` kernels via the emitted host launcher on non-tile-multiple edge shape `264×256×128` (`bias_gelu`):")
                lines.append("")
                lines.append("| Provenance | Target | Dtype | Shape (`Epilogue`) | Emitted Tile | Max Abs Err | Cosine Sim | Non-Finite | Status |")
                lines.append("| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :-: | :-: |")
                for r in smoke.get("numerical_rows", []):
                    if "max_abs" in r:
                        lines.append(
                            f"| `MEASURED_HW` | `{smoke['target']}` | `{r['dtype']}` | `{r['shape']}` (`{r['epilogue']}`) | "
                            f"`{r['tile']}` | `{r['max_abs']:.6f}` (≤ `{r['tol']}`) | `{r['cosine']:.8f}` | `{r['non_finite']}` | **{r['status']}** |"
                        )
                    else:
                        lines.append(
                            f"| `MEASURED_HW` | `{smoke['target']}` | `{r['dtype']}` | `{r['shape']}` (`{r['epilogue']}`) | "
                            f"`{r['tile']}` | - | - | - | **{r['status']}** ({r.get('reason', '')}) |"
                        )
                lines.append("")

                lines.append("### 5.3 ATLAS Emitted Kernel Live Performance (`MEASURED_HW` — 10 warmup + 40 timed iterations)")
                lines.append("")
                lines.append("| Provenance | Target (`Arch`) | Shape | Dtype | Emitted Tile / Stages | Median Latency | P95 Latency | Measured TFLOPS |")
                lines.append("| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |")
                for r in smoke.get("perf_rows", []):
                    if r["status"] == "PASS":
                        lines.append(
                            f"| `MEASURED_HW` | `{smoke['target']}` (`{d['arch']}`) | `{r['shape']}` | `{r['dtype']}` | "
                            f"`{r['tile']}` | {r['median_us']:.1f} us | {r['p95_us']:.1f} us | **{r['tflops']:.2f} TF** |"
                        )
                    else:
                        lines.append(
                            f"| `MEASURED_HW` | `{smoke['target']}` (`{d['arch']}`) | `{r['shape']}` | `{r['dtype']}` | "
                            f"`{r['tile']}` | - | - | **{r['status']}** ({r.get('reason', '')}) |"
                        )
                lines.append("")
            else:
                lines.append("### 5.2 ATLAS Emitted Kernel Smoke Launch (`MEASURED_HW`)")
                lines.append("")
                if smoke["status"] == "PASS":
                    lines.append(
                        f"- **Status**: **PASS** on `{smoke['target']}` (`{smoke['shape']}`, `{smoke['dtype']}`) — "
                        f"latency `{smoke['latency_us']:.2f} us`, `{smoke['tflops']:.2f} TF`, non-finite outputs: `{smoke['non_finite']}`"
                    )
                else:
                    lines.append(
                        f"- **Status**: **{smoke['status']}** (target: `{smoke.get('target', 'n/a')}`) — {smoke.get('reason', '-')}"
                    )
                lines.append("")
    else:
        lines.append(f"> Physical GPU execution was not performed: **{hw['status']}** — {hw.get('reason') or 'N/A'}.")
        lines.append("")

    lines.append("---")
    lines.append("")

    # Section 6: Analytical Roofline vs Measured Hardware Comparison
    lines.append("## 6. Analytical Roofline (`ESTIMATED_MODEL`) vs. Physical Hardware (`MEASURED_HW`)")
    lines.append("")
    if analytical:
        lines.append("### 6.1 Side-by-Side Model vs. Hardware Comparison")
        lines.append("")
        d_info = hw.get("device_info") if hw["executed"] else None
        matched_target = d_info.get("atlas_target") if d_info else None

        if hw["executed"] and matched_target and (hw["baseline_rows"] or (hw.get("atlas_smoke") or {}).get("perf_rows")):
            baseline_map = {(r["shape"], r["dtype"]): r for r in hw["baseline_rows"]}
            atlas_perf_map = {
                (r["shape"], r["dtype"]): r
                for r in (hw.get("atlas_smoke") or {}).get("perf_rows", [])
                if r.get("status") == "PASS"
            }
            ordered_keys: List[Tuple[str, str]] = []
            for r in hw["baseline_rows"]:
                k = (r["shape"], r["dtype"])
                if k not in ordered_keys:
                    ordered_keys.append(k)
            for k in atlas_perf_map:
                if k not in ordered_keys:
                    ordered_keys.append(k)

            lines.append(
                f"Comparing `AnalyticalRooflineModel` predictions (`ESTIMATED_MODEL`, target=`{matched_target}`) "
                f"against live hardware measurements (`MEASURED_HW`, {d_info['name']}):"
            )
            lines.append("")
            if atlas_perf_map:
                lines.append("| Target | Shape | Dtype | Analytical Pred (`ESTIMATED_MODEL`) | Vendor Baseline (`MEASURED_HW`) | ATLAS Kernel (`MEASURED_HW`) | ATLAS / Baseline | ATLAS / Pred | Latency Δ (ATLAS - Pred) |")
                lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | :-: | :-: | ---: |")
                for shape_str, dt_name in ordered_keys:
                    pred = analytical["by_target_shape"].get((matched_target, shape_str, dt_name))
                    base = baseline_map.get((shape_str, dt_name))
                    atl = atlas_perf_map.get((shape_str, dt_name))
                    pred_col = f"{pred['tflops']:.2f} TF (`{pred['total_us']:.1f} us`)" if pred else "-"
                    base_col = f"{base['tflops']:.2f} TF (`{base['median_us']:.1f} us`)" if base else "-"
                    atl_col = f"**{atl['tflops']:.2f} TF** (`{atl['median_us']:.1f} us`)" if atl else "-"
                    vs_base = f"**{(atl['tflops'] / base['tflops'] * 100.0):.1f}%**" if (atl and base and base["tflops"] > 0) else "-"
                    vs_pred = f"**{(atl['tflops'] / pred['tflops'] * 100.0):.1f}%**" if (atl and pred and pred["tflops"] > 0) else "-"
                    delta_col = f"{(atl['median_us'] - pred['total_us']):+.1f} us" if (atl and pred) else "-"
                    lines.append(
                        f"| `{matched_target}` | `{shape_str}` | `{dt_name}` | {pred_col} | {base_col} | {atl_col} | {vs_base} | {vs_pred} | {delta_col} |"
                    )
            else:
                lines.append("| Target | Shape | Dtype | Analytical Pred (`ESTIMATED_MODEL`) | Live Baseline (`MEASURED_HW`) | Measured / Predicted | Latency Delta |")
                lines.append("| :--- | :--- | :--- | ---: | ---: | :-: | ---: |")
                for shape_str, dt_name in ordered_keys:
                    pred = analytical["by_target_shape"].get((matched_target, shape_str, dt_name))
                    base = baseline_map.get((shape_str, dt_name))
                    if pred and base:
                        ratio_pct = (base["tflops"] / pred["tflops"] * 100.0) if pred["tflops"] > 0 else 0.0
                        delta_us = base["median_us"] - pred["total_us"]
                        lines.append(
                            f"| `{matched_target}` | `{shape_str}` | `{dt_name}` | "
                            f"{pred['tflops']:.2f} TF (`{pred['total_us']:.1f} us`) | "
                            f"{base['tflops']:.2f} TF (`{base['median_us']:.1f} us`) | "
                            f"**{ratio_pct:.1f}%** | {delta_us:+.1f} us |"
                        )
            lines.append("")
        elif hw["executed"] and hw["baseline_rows"]:
            lines.append(
                f"> **Note**: The attached physical GPU (`{d_info['name']}`, `{d_info['arch']}`) is not one of ATLAS's 8 supported targets. "
                "Live hardware telemetry is reported in Section 5 (`MEASURED_HW`) without computing misleading cross-GPU model residuals."
            )
            lines.append("")
        else:
            lines.append(
                "> No physical GPU measurements were collected in this run; only `ESTIMATED_MODEL` projections are shown below. "
                "Re-run `./scripts/cloud_verify.sh` on a target GPU cloud instance to populate `MEASURED_HW` columns and model residuals."
            )
            lines.append("")

        lines.append("### 6.2 8-Target Single-GPU Roofline Reference (`4096×4096×4096`, `bias_gelu` — `ESTIMATED_MODEL`)")
        lines.append("")
        lines.append("| Target | Arch | Provenance | FP16 TFLOPS (Latency) | BF16 TFLOPS (Latency) | FP8 E4M3 TFLOPS (Latency) | Autotuned FP16 Tile | SMEM / TMEM | AI (FP16) |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: |")
        for row in analytical["single_gpu_4096"]:
            f16 = row["fp16"]
            bf16 = row["bf16"]
            f8 = row["fp8_e4m3"]
            mark = " *(host)*" if (d_info and d_info.get("atlas_target") == row["target"]) else ""
            lines.append(
                f"| **`{row['target']}`**{mark} | `{f16['arch']}` | `ESTIMATED_MODEL` | "
                f"{f16['tflops']:.1f} TF (`{f16['total_us']:.1f} us`) | "
                f"{bf16['tflops']:.1f} TF (`{bf16['total_us']:.1f} us`) | "
                f"{f8['tflops']:.1f} TF (`{f8['total_us']:.1f} us`) | "
                f"`{f16['tile']}`, `s={f16['stages']}` | "
                f"{f16['smem_bytes']:,} B / {f16['tmem_bytes']:,} B | {f16['ai']:.1f} |"
            )
        lines.append("")

        lines.append("### 6.3 8-GPU Scale-Out Projections (`4096×4096×16384` — `ESTIMATED_MODEL`)")
        lines.append("")
        lines.append("| Target (8 GPUs) | Arch | Provenance | FP16 `row_parallel` | FP16 `fused_gemm_rs` (Flux) | Flux Speedup | FP8 `fused_gemm_rs` | Comm (`row_parallel`) |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | :-: | ---: | ---: |")
        for row in analytical["scaleout_8gpu"]:
            lines.append(
                f"| **`8× {row['target']}`** | `{row['arch']}` | `ESTIMATED_MODEL` | "
                f"{row['rp_tflops']:.1f} TF | **{row['flux_fp16_tflops']:.1f} TF** (`{row['flux_fp16_us']:.1f} us`) | "
                f"{row['flux_speedup']:.2f}× | {row['flux_fp8_tflops']:.1f} TF | {row['rp_comm_us']:.1f} us |"
            )
        lines.append("")
    else:
        lines.append("_Analytical roofline projection skipped because `libatlas_bridge.so` was not available._")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 7. Reproducibility")
    lines.append("")
    lines.append("```bash")
    lines.append(repro_cmd)
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def resolve_targets(raw: str, env: Dict[str, Any]) -> List[str]:
    if raw.strip().lower() == "all":
        return list(ALL_TARGETS)
    if raw.strip().lower() != "auto":
        parsed = [t.strip().lower() for t in raw.split(",") if t.strip()]
        invalid = [t for t in parsed if t not in ALL_TARGETS]
        if invalid:
            raise ValueError(f"Unknown target(s): {invalid}. Valid: {ALL_TARGETS}")
        return parsed

    # Auto mode: pick all targets supported by installed vendor compilers; if neither compiler
    # is installed, still list all 7 targets (which will be transparently marked SKIPPED).
    chosen: List[str] = []
    if env["tools"].get("nvcc"):
        chosen.extend(NVIDIA_TARGETS.keys())
    if env["tools"].get("hipcc"):
        chosen.extend(AMD_TARGETS.keys())
    return chosen if chosen else list(ALL_TARGETS)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate ATLAS-GlassBox Cloud Verification Markdown Report.")
    parser.add_argument("--build-dir", default="build", help="CMake build directory (default: build)")
    parser.add_argument("--report-dir", default="build/reports", help="Output report directory (default: build/reports)")
    parser.add_argument("--host-meta", default="", help="Optional JSON file with build/ctest/python test results")
    parser.add_argument("--targets", default="auto", help="Comma-separated targets, 'auto', or 'all'")
    parser.add_argument("--shapes", default="1024x1024x1024,4096x4096x4096", help="Comma-separated MxNxK GEMM shapes")
    parser.add_argument("--dtypes", default="fp16,bf16,fp8_e4m3,fp8_e5m2", help="Comma-separated dtypes for offline compile")
    parser.add_argument("--skip-shard-compile", action="store_true", help="Skip compiling representative generated/ shards")
    parser.add_argument("--skip-gpu-exec", action="store_true", help="Skip physical GPU benchmark & smoke execution")
    parser.add_argument("--profile", action="store_true", help="Attempt ncu/rocprofv3 profiling when a GPU is available")
    parser.add_argument("--repro-cmd", default="./scripts/cloud_verify.sh", help="Command string recorded in report")
    args = parser.parse_args()

    build_dir = (REPO_ROOT / args.build_dir).resolve() if not os.path.isabs(args.build_dir) else Path(args.build_dir)
    report_dir = (REPO_ROOT / args.report_dir).resolve() if not os.path.isabs(args.report_dir) else Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    # Point Python DSL at the requested build directory's bridge library.
    bridge_so = build_dir / "frontend" / "parser" / "libatlas_bridge.so"
    if bridge_so.exists():
        os.environ["ATLAS_BRIDGE_LIB"] = str(bridge_so)

    host_meta: Dict[str, Any] = {}
    if args.host_meta and Path(args.host_meta).exists():
        host_meta = json.loads(Path(args.host_meta).read_text(encoding="utf-8"))

    env = collect_environment()
    targets = resolve_targets(args.targets, env)
    shapes = [parse_shape(s) for s in args.shapes.split(",") if s.strip()]
    dtypes = [d.strip().lower() for d in args.dtypes.split(",") if d.strip()]

    atlas_mod = None
    if bridge_so.exists():
        try:
            import frontend.dsl as atlas_dsl
            atlas_mod = atlas_dsl
        except Exception as exc:
            print(f"[warn] Failed to import frontend.dsl: {exc}", file=sys.stderr)

    with tempfile.TemporaryDirectory(prefix="atlas_cloud_verify_") as tmp_str:
        work_dir = Path(tmp_str)

        if atlas_mod is not None:
            print(f"[verify] Running offline kernel compilation for targets={targets} ...", flush=True)
            offline = run_offline_compile_checks(
                targets, dtypes,
                include_shards=not args.skip_shard_compile,
                atlas_mod=atlas_mod,
                work_dir=work_dir,
            )
        else:
            offline = {"nvcc_available": bool(shutil.which("nvcc")), "hipcc_available": bool(shutil.which("hipcc")), "dynamic": [], "shards": []}

        if args.skip_gpu_exec:
            hw = {
                "executed": False, "status": "SKIPPED", "reason": "Skipped by --skip-gpu-exec",
                "vendor": None, "device_info": None, "baseline_lib": None,
                "baseline_rows": [], "atlas_smoke": None, "profiler_note": None,
            }
        elif atlas_mod is not None:
            print("[verify] Checking physical GPU runtime & vendor baseline ...", flush=True)
            hw = run_physical_gpu_benchmarks(
                env["gpus"], shapes,
                enable_profile=args.profile,
                atlas_mod=atlas_mod,
                work_dir=work_dir,
            )
        else:
            hw = {
                "executed": False, "status": "SKIPPED", "reason": "libatlas_bridge.so not built",
                "vendor": None, "device_info": None, "baseline_lib": None,
                "baseline_rows": [], "atlas_smoke": None, "profiler_note": None,
            }

        analytical = None
        if atlas_mod is not None:
            print("[verify] Computing 8-target analytical roofline projections ...", flush=True)
            analytical = collect_analytical_roofline(atlas_mod, shapes)

    md = render_markdown_report(env, host_meta, offline, hw, analytical, args.repro_cmd)

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    arch_tag = env["gpus"][0]["arch"] if env["gpus"] else "cpu_only"
    arch_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", arch_tag)
    report_path = report_dir / f"verification_report_{stamp}_{arch_tag}.md"
    latest_path = report_dir / "latest_verification_report.md"

    report_path.write_text(md, encoding="utf-8")
    latest_path.write_text(md, encoding="utf-8")

    # Concise terminal summary
    dyn_eval = [r for r in offline["dynamic"] if r["status"] in ("PASS", "FAIL")]
    dyn_pass = sum(1 for r in dyn_eval if r["status"] == "PASS")
    sh_eval = [r for r in offline["shards"] if r["status"] in ("PASS", "FAIL")]
    sh_pass = sum(1 for r in sh_eval if r["status"] == "PASS")

    print("")
    print("=" * 72)
    print("ATLAS-GlassBox Cloud Verification Summary")
    print("=" * 72)
    print(f"  Build (`HOST_VERIFIED`)       : {host_meta.get('build', {}).get('status', 'SKIPPED')}")
    ct = host_meta.get("ctest", {})
    if ct.get("tests"):
        ct_ok = sum(1 for t in ct["tests"] if t["status"] == "PASS")
        print(f"  C++ ctest (`HOST_VERIFIED`)   : {ct.get('status')} ({ct_ok}/{len(ct['tests'])})")
    py_t = host_meta.get("python_tests", [])
    if py_t:
        py_ok = sum(1 for t in py_t if t["status"] == "PASS")
        print(f"  Python E2E (`HOST_VERIFIED`)  : {'PASS' if py_ok == len(py_t) else 'FAIL'} ({py_ok}/{len(py_t)})")
    if dyn_eval:
        print(f"  Offline Dynamic (`OFFLINE`)   : {dyn_pass}/{len(dyn_eval)} PASS")
    if sh_eval:
        print(f"  Offline Shards (`OFFLINE`)    : {sh_pass}/{len(sh_eval)} PASS")
    print(f"  Physical GPU (`MEASURED_HW`)  : {hw['status']}" + (f" ({hw['device_info']['name']}, {len(hw['baseline_rows'])} points)" if hw.get("device_info") else f" ({hw.get('reason', '')})"))
    smoke = hw.get("atlas_smoke") or {}
    if smoke.get("mode") == "sm120_full":
        print(f"  ATLAS Kernel (`MEASURED_HW`)  : {smoke['status']} (numerical {smoke['num_pass']}/{smoke['num_total']}, perf {smoke['perf_pass']}/{smoke['perf_total']})")
    print(f"  Report (Markdown)             : {report_path}")
    print(f"  Latest copy                   : {latest_path}")
    print("=" * 72)

    offline_failed = any(r["status"] == "FAIL" for r in dyn_eval) or any(r["status"] == "FAIL" for r in sh_eval)
    hw_failed = hw.get("status") in ("FAIL", "COMPILE_FAIL", "RUNTIME_FAIL", "NON_FINITE")
    return 1 if (offline_failed or hw_failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
