#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include "backends/amd/target/gfx_arch.h"
#include "backends/common/target_info.h"
#include "backends/nvidia/target/sm_arch.h"
#include "ir/core/ir_node.h"

namespace atlas::backends {

// Abstract interface implemented by NVIDIA and AMD backends for GEMM lowering and codegen.
class BackendInterface {
public:
    virtual ~BackendInterface() = default;
    virtual Vendor vendor() const = 0;
    virtual void lower_to_target_ir(ir::Region& region, const TargetInfo& target) = 0;
    virtual std::string generate_source(const ir::Region& region, const TargetInfo& target) = 0;
    virtual std::vector<uint8_t> compile_to_binary(const std::string& src, const TargetInfo& target) = 0;
};

// Resolves canonical target names (a100, h100, h200, b200, rtx5070ti, cdna1, cdna2, cdna3) to TargetInfo.
inline TargetInfo resolve_target_info(const std::string& name) {
    std::string key = name;
    std::transform(key.begin(), key.end(), key.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (key == "a100" || key == "a100_sxm4" || key == "sm_80" || key == "sm80")
        return nvidia::get_sm_target_info(nvidia::SMArch::kA100);
    if (key == "h100" || key == "h100_sxm5" || key == "sm_90a" || key == "sm90a")
        return nvidia::get_sm_target_info(nvidia::SMArch::kH100);
    if (key == "h200" || key == "h200_sxm")
        return nvidia::get_sm_target_info(nvidia::SMArch::kH200);
    if (key == "b200" || key == "b200_sxm" || key == "sm_100a" || key == "sm100" || key == "sm100a")
        return nvidia::get_sm_target_info(nvidia::SMArch::kB200);
    if (key == "rtx5070ti" || key == "rtx_5070_ti" || key == "sm_120" || key == "sm120" ||
        key == "sm_120a" || key == "sm120a" || key == "gb203")
        return nvidia::get_sm_target_info(nvidia::SMArch::kRTX5070Ti);
    if (key == "cdna1" || key == "mi100" || key == "gfx908")
        return amd::get_gfx_target_info(amd::GFXArch::kCDNA1);
    if (key == "cdna2" || key == "mi250x" || key == "gfx90a")
        return amd::get_gfx_target_info(amd::GFXArch::kCDNA2);
    if (key == "cdna3" || key == "mi300x" || key == "gfx942")
        return amd::get_gfx_target_info(amd::GFXArch::kCDNA3);
    throw std::invalid_argument("Unknown ATLAS target architecture: " + name);
}

// Returns all 8 first-class targets (7 datacenter GPUs + 1 local workstation sm_120 target).
inline std::vector<TargetInfo> all_supported_targets() {
    return {
        nvidia::get_sm_target_info(nvidia::SMArch::kA100),
        nvidia::get_sm_target_info(nvidia::SMArch::kH100),
        nvidia::get_sm_target_info(nvidia::SMArch::kH200),
        nvidia::get_sm_target_info(nvidia::SMArch::kB200),
        nvidia::get_sm_target_info(nvidia::SMArch::kRTX5070Ti),
        amd::get_gfx_target_info(amd::GFXArch::kCDNA1),
        amd::get_gfx_target_info(amd::GFXArch::kCDNA2),
        amd::get_gfx_target_info(amd::GFXArch::kCDNA3),
    };
}

// Factory helpers implemented in NVIDIA and AMD backend translation units.
std::unique_ptr<BackendInterface> create_nvidia_backend();
std::unique_ptr<BackendInterface> create_amd_backend();

// Extensible registry mapping hardware vendors to backend factory functions.
class BackendRegistry {
public:
    using FactoryFn = std::function<std::unique_ptr<BackendInterface>()>;

    static BackendRegistry& instance() {
        static BackendRegistry reg;
        return reg;
    }

    void register_backend(Vendor vendor, FactoryFn factory) {
        factories_[static_cast<uint8_t>(vendor)] = std::move(factory);
    }

    bool has_backend(Vendor vendor) const {
        return factories_.find(static_cast<uint8_t>(vendor)) != factories_.end();
    }

    std::unique_ptr<BackendInterface> create(Vendor vendor) {
        auto it = factories_.find(static_cast<uint8_t>(vendor));
        if (it == factories_.end()) {
            // Ensure built-in vendor factories are bound even when linked from static archives.
            if (vendor == Vendor::kNVIDIA) {
                register_backend(Vendor::kNVIDIA, &create_nvidia_backend);
                it = factories_.find(static_cast<uint8_t>(vendor));
            } else if (vendor == Vendor::kAMD) {
                register_backend(Vendor::kAMD, &create_amd_backend);
                it = factories_.find(static_cast<uint8_t>(vendor));
            }
        }
        if (it == factories_.end()) {
            throw std::runtime_error("No backend registered for requested GPU vendor");
        }
        return it->second();
    }

private:
    std::unordered_map<uint8_t, FactoryFn> factories_;
};

// On-disk JIT binary cache utilities keyed by source hash and target arch.
std::string compute_jit_cache_key(const std::string& source, const std::string& arch_name);
std::vector<uint8_t> lookup_jit_cache(const std::string& cache_key);
void store_jit_cache(const std::string& cache_key, const std::vector<uint8_t>& binary);

namespace nvidia {
void lower_gpu_to_nvgpu(ir::Region& region, const TargetInfo& target);
void run_async_copy_pass(ir::Region& region, bool enable_tma, bool enable_multicast = false);
void run_warp_specialization_pass(ir::Region& region, bool use_tmem = false);
std::string emit_mma_instruction(const ir::Op& mma_op);
std::string emit_cuda_source(const ir::Region& region, const TargetInfo& target);
std::string emit_cuda_source(const ir::Region& region);
std::vector<uint8_t> compile_cuda_with_nvrtc(const std::string& cuda_src, const std::string& sm_arch);
} // namespace nvidia

namespace amd {
void lower_gpu_to_amdgpu(ir::Region& region, const TargetInfo& target);
void run_lds_direct_load_pass(ir::Region& region);
void run_wavefront_schedule_pass(ir::Region& region, bool enable_xcd_swizzle = false);
std::string emit_mfma_instruction(const ir::Op& mfma_op);
std::string emit_hip_source(const ir::Region& region, const TargetInfo& target);
std::string emit_hip_source(const ir::Region& region);
std::vector<uint8_t> compile_hip_with_hiprtc(const std::string& hip_src, const std::string& gfx_arch);
} // namespace amd

} // namespace atlas::backends
