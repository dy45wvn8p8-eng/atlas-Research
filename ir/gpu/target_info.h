#pragma once
#include <cstdint>
#include <string>

namespace atlas::target {

// Supported GPU hardware vendors.
enum class Vendor : uint8_t { kNVIDIA = 0, kAMD = 1 };

// Unified hardware target enum covering 7 datacenter GPUs plus local workstation SM120.
enum class TargetArch : uint8_t {
    kNvidiaA100 = 0,
    kNvidiaH100 = 1,
    kNvidiaH200 = 2,
    kNvidiaB200 = 3,
    kAmdCDNA1 = 4,
    kAmdCDNA2 = 5,
    kAmdCDNA3 = 6,
    kNvidiaRTX5070Ti = 7,
};

// Returns canonical lowercase target key matching generated/ KernelLibrary entries.
inline const char* canonical_target_key(TargetArch arch) {
    switch (arch) {
        case TargetArch::kNvidiaA100: return "a100";
        case TargetArch::kNvidiaH100: return "h100";
        case TargetArch::kNvidiaH200: return "h200";
        case TargetArch::kNvidiaB200: return "b200";
        case TargetArch::kNvidiaRTX5070Ti: return "rtx5070ti";
        case TargetArch::kAmdCDNA1: return "cdna1";
        case TargetArch::kAmdCDNA2: return "cdna2";
        case TargetArch::kAmdCDNA3: return "cdna3";
    }
    return "h100";
}

// Complete architectural capability and roofline descriptor for a target GPU.
struct TargetInfo {
    Vendor vendor = Vendor::kNVIDIA;
    TargetArch arch = TargetArch::kNvidiaH100;
    std::string device_name;
    std::string arch_name;
    uint32_t warp_size = 32;
    uint32_t compute_units = 0;
    uint32_t xcd_count = 1;
    uint32_t max_threads_per_block = 1024;
    uint32_t max_shared_mem_per_block = 0;
    uint32_t tensor_memory_bytes_per_sm = 0;
    uint32_t max_registers_per_thread = 255;
    uint32_t registers_per_cu = 65536;
    uint32_t l2_cache_bytes = 0;
    uint32_t llc_cache_bytes = 0;
    uint64_t hbm_capacity_bytes = 0;
    double hbm_bandwidth_gbps = 0.0;
    double peak_fp16_tflops = 0.0;
    double peak_bf16_tflops = 0.0;
    double peak_fp8_tflops = 0.0;
    double interconnect_bandwidth_gbps = 0.0;
    uint32_t smem_banks = 32;
    uint32_t smem_bank_width_bytes = 4;
    bool supports_cp_async = false;
    bool supports_ldmatrix = false;
    bool supports_tma = false;
    bool supports_wgmma = false;
    bool supports_tcgen05 = false;
    bool supports_cluster = false;
    bool supports_warp_specialization = false;
    bool supports_mfma = false;
    bool supports_native_fp8 = false;
    bool supports_direct_global_to_lds = false;
    bool unified_vgpr_agpr = false;
    uint32_t default_cluster_m = 1;
    uint32_t default_cluster_n = 1;

    // Returns peak tensor/matrix core TFLOPS for the given element byte width and bf16 flag.
    double peak_tflops_for_dtype(uint32_t elem_bytes, bool is_bf16 = false) const {
        if (elem_bytes == 1 && supports_native_fp8 && peak_fp8_tflops > 0.0) return peak_fp8_tflops;
        if (is_bf16 && peak_bf16_tflops > 0.0) return peak_bf16_tflops;
        return peak_fp16_tflops;
    }

    double peak_tflops_for_bytes(uint32_t elem_bytes) const {
        return peak_tflops_for_dtype(elem_bytes, false);
    }

    // Returns roofline ridge point in FLOPs per HBM byte.
    double ridge_point(uint32_t elem_bytes, bool is_bf16 = false) const {
        if (hbm_bandwidth_gbps <= 0.0) return 0.0;
        return (peak_tflops_for_dtype(elem_bytes, is_bf16) * 1e3) / hbm_bandwidth_gbps;
    }
};

} // namespace atlas::target

// Backward-compatible aliases preserving existing atlas::backends::TargetInfo call sites.
namespace atlas::backends {
using target::Vendor;
using target::TargetArch;
using target::TargetInfo;
using target::canonical_target_key;
} // namespace atlas::backends
