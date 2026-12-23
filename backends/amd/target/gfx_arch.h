#pragma once
#include <stdexcept>
#include <string>
#include "backends/common/target_info.h"

namespace atlas::backends::amd {

// Supported AMD datacenter GPUs: CDNA1 (MI100 gfx908), CDNA2 (MI250X gfx90a), CDNA3 (MI300X gfx942).
enum class GFXArch : uint8_t {
    kCDNA1 = 0,
    kCDNA2 = 1,
    kCDNA3 = 2,
    kGFX908 = kCDNA1,
    kGFX90a = kCDNA2,
    kGFX942 = kCDNA3,
};

// Returns calibrated architectural specs for CDNA1 (gfx908), CDNA2 (gfx90a), and CDNA3 (gfx942).
inline TargetInfo get_gfx_target_info(GFXArch arch) {
    TargetInfo info;
    info.vendor = Vendor::kAMD;
    info.warp_size = 64;
    info.max_threads_per_block = 1024;
    info.max_shared_mem_per_block = 65536;
    info.max_registers_per_thread = 256;
    info.registers_per_cu = 512 * 64;
    info.smem_banks = 32;
    info.smem_bank_width_bytes = 4;
    info.supports_mfma = true;

    switch (arch) {
        case GFXArch::kCDNA1:
            // MI100 CDNA1: split 256 VGPR + 256 AGPR, half-rate BF16 (k=4), VGPR-staged LDS loads.
            info.arch = TargetArch::kAmdCDNA1;
            info.device_name = "AMD_MI100_CDNA1";
            info.arch_name = "gfx908";
            info.compute_units = 120;
            info.xcd_count = 1;
            info.l2_cache_bytes = 8u * 1024u * 1024u;
            info.hbm_capacity_bytes = 32ull * 1024ull * 1024ull * 1024ull;
            info.hbm_bandwidth_gbps = 1228.0;
            info.peak_fp16_tflops = 184.6;
            info.peak_bf16_tflops = 92.3;
            info.peak_fp8_tflops = 0.0;
            info.interconnect_bandwidth_gbps = 276.0;
            info.supports_native_fp8 = false;
            info.supports_direct_global_to_lds = false;
            info.unified_vgpr_agpr = false;
            return info;
        case GFXArch::kCDNA2:
            // MI250X CDNA2 per-GCD: unified VGPR+AGPR, direct global-to-LDS, full-rate FP16/BF16 MFMA.
            info.arch = TargetArch::kAmdCDNA2;
            info.device_name = "AMD_MI250X_CDNA2";
            info.arch_name = "gfx90a";
            info.compute_units = 110;
            info.xcd_count = 1;
            info.l2_cache_bytes = 8u * 1024u * 1024u;
            info.hbm_capacity_bytes = 64ull * 1024ull * 1024ull * 1024ull;
            info.hbm_bandwidth_gbps = 1638.0;
            info.peak_fp16_tflops = 191.5;
            info.peak_bf16_tflops = 191.5;
            info.peak_fp8_tflops = 0.0;
            info.interconnect_bandwidth_gbps = 400.0;
            info.supports_native_fp8 = false;
            info.supports_direct_global_to_lds = true;
            info.unified_vgpr_agpr = true;
            return info;
        case GFXArch::kCDNA3:
            // MI300X CDNA3: 304 CUs across 8 XCDs, 256 MB LLC, native FP8/BF16/FP16 MFMA, direct LDS.
            info.arch = TargetArch::kAmdCDNA3;
            info.device_name = "AMD_MI300X_CDNA3";
            info.arch_name = "gfx942";
            info.compute_units = 304;
            info.xcd_count = 8;
            info.l2_cache_bytes = 32u * 1024u * 1024u;
            info.llc_cache_bytes = 256u * 1024u * 1024u;
            info.hbm_capacity_bytes = 192ull * 1024ull * 1024ull * 1024ull;
            info.hbm_bandwidth_gbps = 5300.0;
            info.peak_fp16_tflops = 1307.0;
            info.peak_bf16_tflops = 1307.0;
            info.peak_fp8_tflops = 2614.0;
            info.interconnect_bandwidth_gbps = 896.0;
            info.supports_native_fp8 = true;
            info.supports_direct_global_to_lds = true;
            info.unified_vgpr_agpr = true;
            return info;
    }
    throw std::invalid_argument("Unsupported AMD GFX architecture");
}

} // namespace atlas::backends::amd
