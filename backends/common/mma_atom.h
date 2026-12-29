#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include "backends/common/target_info.h"
#include "ir/affine/layout_algebra.h"
#include "ir/core/type.h"

namespace atlas::backends {

// ============================================================================
// Upstream References & Attribution:
//   1. NVIDIA CUTLASS 3.x (CuTe), BSD-3-Clause License:
//      - include/cute/atom/mma_traits_sm80.hpp (ThrID = Layout<_32>, warp mma.sync)
//      - include/cute/atom/mma_traits_sm89.hpp / mma_traits_sm120.hpp (warp m16n8k32 FP8)
//      - include/cute/atom/mma_traits_sm90_gmma.hpp (ThrID = Layout<_128>, _SS SMEM A/B)
//      - include/cute/atom/mma_traits_sm100.hpp (ThrID = Layout<_1> single-thread
//        async tcgen05.mma issue with TMEM accumulators and 1-CTA / 2-CTA groups)
//   2. OpenAI Triton, MIT License:
//      - include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td
//        (NvidiaMmaEncodingAttr, AMDMfmaEncodingAttr, NVMMASharedEncodingAttr)
//
// Layering note: Placed under backends/common/ rather than ir/affine/ so atlas_ir
// retains a strict acyclic dependency graph (ir -> compiler -> backends) with zero
// header dependency on TargetInfo.
// ============================================================================

// Hardware instruction issue scope for an MMA/MFMA atom.
enum class MmaIssueScope : uint8_t {
    kWarp = 0,              // 32-lane warp synchronous (NVIDIA SM80 mma.sync)
    kWavefront = 1,         // 64-lane wavefront synchronous (AMD CDNA MFMA)
    kWarpgroup = 2,         // 128-lane warpgroup async (NVIDIA SM90 WGMMA)
    kSingleThreadAsync = 3, // 1 elected thread async issue (NVIDIA SM100 tcgen05.mma)
};

// Hardware Tensor/Matrix Core MMA atom catalog entry across A100/H100/H200/B200 and CDNA1/2/3.
struct MmaAtomDescriptor {
    std::string name;
    uint32_t m = 16;
    uint32_t n = 16;
    uint32_t k = 16;
    // Threads issuing the instruction itself (matches CUTLASS MMA_Traits::ThrID).
    uint32_t issue_threads = 32;
    // Minimum cooperative thread group participating in fragment/epilogue consumption.
    uint32_t threads_per_atom = 32;
    // Number of collaborating CTAs (2 for Blackwell 2-CTA cluster tcgen05.mma).
    uint32_t cta_group = 1;
    MmaIssueScope scope = MmaIssueScope::kWarp;
    ir::ScalarType effective_dtype = ir::ScalarType::kFP16;
    ir::ScalarType acc_dtype = ir::ScalarType::kFP32;
    bool requires_fp8_upcast = false;
    bool uses_smem_a = false;
    bool uses_tmem_acc = false;
    bool requires_agpr_read = false;
    // Preferred shared-memory swizzle atom width for TMA/WGMMA/UMMA or LDS staging.
    ir::affine::NvmmaSwizzleMode preferred_smem_swizzle = ir::affine::NvmmaSwizzleMode::kSwizzle128B;
    // Compact (threads_per_atom, vals_per_thread) accumulator TV-layout summary
    // (for TMEM accumulators on SM100, represents the per-CTA TMEM (rows, cols) tile).
    ir::affine::TensorLayout acc_tv_layout;
};

namespace detail {

inline ir::affine::TensorLayout make_reg_acc_tv(uint32_t threads, uint32_t m, uint32_t n) {
    const int64_t vals = static_cast<int64_t>((m * n) / threads);
    return ir::affine::TensorLayout::make_col_major({static_cast<int64_t>(threads), vals});
}

inline const char* fp8_pair_tag(ir::ScalarType dtype) {
    return (dtype == ir::ScalarType::kFP8E5M2) ? "E5M2E5M2" : "E4M3E4M3";
}

inline const char* fp8_single_tag(ir::ScalarType dtype) {
    return (dtype == ir::ScalarType::kFP8E5M2) ? "FP8E5M2" : "FP8E4M3";
}

} // namespace detail

// Selects the optimal hardware MMA/MFMA atom for any of the 7 supported target GPUs.
// Rejects unsupported dtypes (e.g., FP32, INT8, INT4, kInvalid) explicitly instead of
// silently falling back to FP16. FP8 on targets without native FP8 (A100, CDNA1, CDNA2)
// is explicitly flagged with requires_fp8_upcast = true and effective_dtype = kFP16.
inline MmaAtomDescriptor select_mma_atom(const TargetInfo& target, ir::ScalarType dtype) {
    const bool is_fp8 = ir::Type{dtype, 1}.is_fp8();
    const bool is_bf16 = (dtype == ir::ScalarType::kBF16);
    const bool is_fp16 = (dtype == ir::ScalarType::kFP16);
    if (!is_fp8 && !is_bf16 && !is_fp16) {
        throw std::invalid_argument(
            std::string("select_mma_atom: unsupported MMA input dtype '") +
            ir::Type::scalar_name(dtype) + "' (supported: fp16, bf16, fp8_e4m3, fp8_e5m2)");
    }

    using Swz = ir::affine::NvmmaSwizzleMode;
    switch (target.arch) {
        case TargetArch::kNvidiaA100: {
            const ir::ScalarType eff = is_fp8 ? ir::ScalarType::kFP16 : dtype;
            const std::string name = (eff == ir::ScalarType::kBF16)
                ? "SM80_16x8x16_F32BF16BF16F32"
                : "SM80_16x8x16_F32F16F16F32";
            return {name, 16, 8, 16, 32, 32, 1, MmaIssueScope::kWarp, eff, ir::ScalarType::kFP32,
                    is_fp8, false, false, false, Swz::kSwizzle64B,
                    detail::make_reg_acc_tv(32, 16, 8)};
        }
        case TargetArch::kNvidiaH100:
        case TargetArch::kNvidiaH200: {
            if (is_fp8) {
                return {std::string("SM90_64x128x32_F32") + detail::fp8_pair_tag(dtype) + "_SS",
                        64, 128, 32, 128, 128, 1, MmaIssueScope::kWarpgroup, dtype, ir::ScalarType::kFP32,
                        false, true, false, false, Swz::kSwizzle128B,
                        detail::make_reg_acc_tv(128, 64, 128)};
            }
            return {is_bf16 ? "SM90_64x128x16_F32BF16BF16_SS" : "SM90_64x128x16_F32F16F16_SS",
                    64, 128, 16, 128, 128, 1, MmaIssueScope::kWarpgroup, dtype, ir::ScalarType::kFP32,
                    false, true, false, false, Swz::kSwizzle128B,
                    detail::make_reg_acc_tv(128, 64, 128)};
        }
        case TargetArch::kNvidiaB200: {
            // CUTLASS SM100 models tcgen05.mma with ThrID = Layout<_1> (single-thread async issue);
            // 128 threads represent the epilogue/TMEM-consumer warpgroup per CTA in a 2-CTA group.
            auto tmem_layout = ir::affine::TensorLayout::make_col_major({128, 256});
            if (is_fp8) {
                return {std::string("SM100_128x256x32_F32") + detail::fp8_pair_tag(dtype) + "_2CTA_TMEM",
                        128, 256, 32, 1, 128, 2, MmaIssueScope::kSingleThreadAsync, dtype,
                        ir::ScalarType::kFP32, false, true, true, false, Swz::kSwizzle128B,
                        tmem_layout};
            }
            return {is_bf16 ? "SM100_128x256x16_F32BF16BF16_2CTA_TMEM"
                            : "SM100_128x256x16_F32F16F16_2CTA_TMEM",
                    128, 256, 16, 1, 128, 2, MmaIssueScope::kSingleThreadAsync, dtype,
                    ir::ScalarType::kFP32, false, true, true, false, Swz::kSwizzle128B,
                    tmem_layout};
        }
        case TargetArch::kNvidiaRTX5070Ti: {
            // GeForce Blackwell (SM120): lacks wgmma and tcgen05/TMEM, but supports 1-CTA TMA
            // and warp-synchronous mma.sync with native FP8 m16n8k32 and FP16/BF16 m16n8k16.
            if (is_fp8) {
                return {std::string("SM120_16x8x32_F32") + detail::fp8_pair_tag(dtype) + "F32",
                        16, 8, 32, 32, 32, 1, MmaIssueScope::kWarp, dtype, ir::ScalarType::kFP32,
                        false, false, false, false, Swz::kSwizzle64B,
                        detail::make_reg_acc_tv(32, 16, 8)};
            }
            const std::string name = is_bf16 ? "SM120_16x8x16_F32BF16BF16F32"
                                             : "SM120_16x8x16_F32F16F16F32";
            return {name, 16, 8, 16, 32, 32, 1, MmaIssueScope::kWarp, dtype, ir::ScalarType::kFP32,
                    false, false, false, false, Swz::kSwizzle64B,
                    detail::make_reg_acc_tv(32, 16, 8)};
        }
        case TargetArch::kAmdCDNA1: {
            if (is_bf16) {
                return {"CDNA1_16x16x4_F32BF16", 16, 16, 4, 64, 64, 1, MmaIssueScope::kWavefront,
                        ir::ScalarType::kBF16, ir::ScalarType::kFP32, false, false, false, true,
                        Swz::kSwizzle32B, detail::make_reg_acc_tv(64, 16, 16)};
            }
            return {"CDNA1_32x32x8_F32F16", 32, 32, 8, 64, 64, 1, MmaIssueScope::kWavefront,
                    ir::ScalarType::kFP16, ir::ScalarType::kFP32, is_fp8, false, false, true,
                    Swz::kSwizzle64B, detail::make_reg_acc_tv(64, 32, 32)};
        }
        case TargetArch::kAmdCDNA2: {
            if (is_bf16) {
                return {"CDNA2_16x16x8_F32BF16_1K", 16, 16, 8, 64, 64, 1, MmaIssueScope::kWavefront,
                        ir::ScalarType::kBF16, ir::ScalarType::kFP32, false, false, false, false,
                        Swz::kSwizzle64B, detail::make_reg_acc_tv(64, 16, 16)};
            }
            return {"CDNA2_32x32x8_F32F16", 32, 32, 8, 64, 64, 1, MmaIssueScope::kWavefront,
                    ir::ScalarType::kFP16, ir::ScalarType::kFP32, is_fp8, false, false, false,
                    Swz::kSwizzle64B, detail::make_reg_acc_tv(64, 32, 32)};
        }
        case TargetArch::kAmdCDNA3: {
            if (is_fp8) {
                return {std::string("CDNA3_16x16x32_F32") + detail::fp8_single_tag(dtype),
                        16, 16, 32, 64, 64, 1, MmaIssueScope::kWavefront, dtype, ir::ScalarType::kFP32,
                        false, false, false, false, Swz::kSwizzle64B,
                        detail::make_reg_acc_tv(64, 16, 16)};
            }
            if (is_bf16) {
                return {"CDNA3_16x16x16_F32BF16_1K", 16, 16, 16, 64, 64, 1, MmaIssueScope::kWavefront,
                        ir::ScalarType::kBF16, ir::ScalarType::kFP32, false, false, false, false,
                        Swz::kSwizzle64B, detail::make_reg_acc_tv(64, 16, 16)};
            }
            return {"CDNA3_16x16x16_F32F16", 16, 16, 16, 64, 64, 1, MmaIssueScope::kWavefront,
                    ir::ScalarType::kFP16, ir::ScalarType::kFP32, false, false, false, false,
                    Swz::kSwizzle64B, detail::make_reg_acc_tv(64, 16, 16)};
        }
    }
    throw std::invalid_argument("select_mma_atom: unknown TargetArch");
}

} // namespace atlas::backends
