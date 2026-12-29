#pragma once
#include <stdexcept>
#include <string>
#include "backends/common/target_info.h"

namespace atlas::backends::nvidia {

// Supported NVIDIA GPUs: Datacenter A100 (sm_80), H100/H200 (sm_90a), B200 (sm_100a),
// plus local workstation validation target GeForce RTX 5070 Ti (sm_120, GB203).
enum class SMArch : uint8_t {
    kA100 = 0,
    kH100 = 1,
    kH200 = 2,
    kB200 = 3,
    kRTX5070Ti = 4,
    kSM80 = kA100,
    kSM90a = kH100,
    kSM100 = kB200,
    kSM120 = kRTX5070Ti,
};

// Returns calibrated architectural specs for A100 SXM4, H100 SXM5, H200 SXM, or B200 SXM.
inline TargetInfo get_sm_target_info(SMArch arch) {
    TargetInfo info;
    info.vendor = Vendor::kNVIDIA;
    info.warp_size = 32;
    info.max_threads_per_block = 1024;
    info.max_registers_per_thread = 255;
    info.registers_per_cu = 65536;
    info.smem_banks = 32;
    info.smem_bank_width_bytes = 4;
    info.supports_cp_async = true;
    info.supports_ldmatrix = true;

    switch (arch) {
        case SMArch::kA100:
            // Ampere A100 SXM4 80GB: cp.async + ldmatrix + mma.sync.m16n8k16 without TMA/WGMMA/FP8.
            info.arch = TargetArch::kNvidiaA100;
            info.device_name = "NVIDIA_A100_SXM4";
            info.arch_name = "sm_80";
            info.compute_units = 108;
            info.max_shared_mem_per_block = 166912;
            info.l2_cache_bytes = 40u * 1024u * 1024u;
            info.hbm_capacity_bytes = 80ull * 1024ull * 1024ull * 1024ull;
            info.hbm_bandwidth_gbps = 2039.0;
            info.peak_fp16_tflops = 312.0;
            info.peak_bf16_tflops = 312.0;
            info.peak_fp8_tflops = 0.0;
            info.interconnect_bandwidth_gbps = 600.0;
            info.supports_tma = false;
            info.supports_wgmma = false;
            info.supports_cluster = false;
            info.supports_warp_specialization = false;
            info.supports_native_fp8 = false;
            info.default_cluster_m = 1;
            info.default_cluster_n = 1;
            return info;
        case SMArch::kH100:
            // Hopper H100 SXM5: TMA + WGMMA + 2x1 Cluster + Warp Specialization on 3.35 TB/s HBM3.
            info.arch = TargetArch::kNvidiaH100;
            info.device_name = "NVIDIA_H100_SXM5";
            info.arch_name = "sm_90a";
            info.compute_units = 132;
            info.max_shared_mem_per_block = 232448;
            info.l2_cache_bytes = 50u * 1024u * 1024u;
            info.hbm_capacity_bytes = 80ull * 1024ull * 1024ull * 1024ull;
            info.hbm_bandwidth_gbps = 3350.0;
            info.peak_fp16_tflops = 989.5;
            info.peak_bf16_tflops = 989.5;
            info.peak_fp8_tflops = 1979.0;
            info.interconnect_bandwidth_gbps = 900.0;
            info.supports_tma = true;
            info.supports_wgmma = true;
            info.supports_cluster = true;
            info.supports_warp_specialization = true;
            info.supports_native_fp8 = true;
            info.default_cluster_m = 2;
            info.default_cluster_n = 1;
            return info;
        case SMArch::kH200:
            // Hopper H200 SXM: keeps sm_90a compute while scaling HBM3e to 141 GB and 4.8 TB/s.
            info.arch = TargetArch::kNvidiaH200;
            info.device_name = "NVIDIA_H200_SXM";
            info.arch_name = "sm_90a";
            info.compute_units = 132;
            info.max_shared_mem_per_block = 232448;
            info.l2_cache_bytes = 50u * 1024u * 1024u;
            info.hbm_capacity_bytes = 141ull * 1024ull * 1024ull * 1024ull;
            info.hbm_bandwidth_gbps = 4800.0;
            info.peak_fp16_tflops = 989.5;
            info.peak_bf16_tflops = 989.5;
            info.peak_fp8_tflops = 1979.0;
            info.interconnect_bandwidth_gbps = 900.0;
            info.supports_tma = true;
            info.supports_wgmma = true;
            info.supports_cluster = true;
            info.supports_warp_specialization = true;
            info.supports_native_fp8 = true;
            info.default_cluster_m = 2;
            info.default_cluster_n = 1;
            return info;
        case SMArch::kB200:
            // Blackwell B200 SXM: sm_100a tcgen05 2-CTA UMMA, 256 KB per-SM TMEM, 8 TB/s HBM3e.
            info.arch = TargetArch::kNvidiaB200;
            info.device_name = "NVIDIA_B200_SXM";
            info.arch_name = "sm_100a";
            info.compute_units = 148;
            info.max_shared_mem_per_block = 232448;
            info.tensor_memory_bytes_per_sm = 256u * 1024u;
            info.l2_cache_bytes = 126u * 1024u * 1024u;
            info.hbm_capacity_bytes = 192ull * 1024ull * 1024ull * 1024ull;
            info.hbm_bandwidth_gbps = 8000.0;
            info.peak_fp16_tflops = 2250.0;
            info.peak_bf16_tflops = 2250.0;
            info.peak_fp8_tflops = 4500.0;
            info.interconnect_bandwidth_gbps = 1800.0;
            info.supports_tma = true;
            info.supports_tcgen05 = true;
            info.supports_cluster = true;
            info.supports_warp_specialization = true;
            info.supports_native_fp8 = true;
            info.default_cluster_m = 2;
            info.default_cluster_n = 1;
            return info;
        case SMArch::kRTX5070Ti:
            // GeForce Blackwell RTX 5070 Ti (sm_120, GB203): local workstation validation target.
            // Silicon-verified properties: 70 SMs, 99 KB opt-in SMEM (101,376 B), 48 MiB L2,
            // 16 GiB GDDR7 (896 GB/s). Supports 1-CTA TMA + ldmatrix + warp-level mma.sync
            // (m16n8k16 FP16/BF16, native m16n8k32 FP8); does NOT support wgmma, tcgen05/TMEM,
            // or multi-CTA clusters. Dense FP32-acc peak at 3.09 GHz max boost: 110.7 / 221.5 TF.
            info.arch = TargetArch::kNvidiaRTX5070Ti;
            info.device_name = "NVIDIA_RTX_5070_TI";
            info.arch_name = "sm_120";
            info.compute_units = 70;
            info.max_shared_mem_per_block = 101376;
            info.tensor_memory_bytes_per_sm = 0;
            info.l2_cache_bytes = 50331648u;
            info.hbm_capacity_bytes = 16ull * 1024ull * 1024ull * 1024ull;
            info.hbm_bandwidth_gbps = 896.0;
            info.peak_fp16_tflops = 110.7;
            info.peak_bf16_tflops = 110.7;
            info.peak_fp8_tflops = 221.5;
            info.interconnect_bandwidth_gbps = 128.0; // PCIe Gen5 x16 bidirectional
            info.supports_tma = true;
            info.supports_wgmma = false;
            info.supports_tcgen05 = false;
            info.supports_cluster = false;
            info.supports_warp_specialization = false;
            info.supports_native_fp8 = true;
            info.default_cluster_m = 1;
            info.default_cluster_n = 1;
            return info;
    }
    throw std::invalid_argument("Unsupported NVIDIA SM architecture");
}

} // namespace atlas::backends::nvidia
