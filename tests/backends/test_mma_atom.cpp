#include <cassert>
#include <stdexcept>
#include <vector>
#include "backends/amd/target/gfx_arch.h"
#include "backends/common/backend_interface.h"
#include "backends/common/mma_atom.h"
#include "backends/nvidia/target/sm_arch.h"

namespace {

template <typename Fn>
void expect_throws_invalid(Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

} // namespace

int main() {
    using namespace atlas::ir;
    using namespace atlas::backends;

    auto a100 = nvidia::get_sm_target_info(nvidia::SMArch::kA100);
    auto h100 = nvidia::get_sm_target_info(nvidia::SMArch::kH100);
    auto h200 = nvidia::get_sm_target_info(nvidia::SMArch::kH200);
    auto b200 = nvidia::get_sm_target_info(nvidia::SMArch::kB200);
    auto rtx5070ti = nvidia::get_sm_target_info(nvidia::SMArch::kRTX5070Ti);
    auto cdna1 = amd::get_gfx_target_info(amd::GFXArch::kCDNA1);
    auto cdna2 = amd::get_gfx_target_info(amd::GFXArch::kCDNA2);
    auto cdna3 = amd::get_gfx_target_info(amd::GFXArch::kCDNA3);

    // Ampere A100 (SM80): warp-synchronous m16n8k16, FP8 explicitly flagged for upcast.
    auto a100_fp16 = select_mma_atom(a100, ScalarType::kFP16);
    assert(a100_fp16.m == 16 && a100_fp16.n == 8 && a100_fp16.k == 16);
    assert(a100_fp16.issue_threads == 32 && a100_fp16.threads_per_atom == 32);
    assert(a100_fp16.scope == MmaIssueScope::kWarp && !a100_fp16.requires_fp8_upcast);
    assert(a100_fp16.acc_tv_layout.size() == 16 * 8);
    auto a100_fp8 = select_mma_atom(a100, ScalarType::kFP8E4M3);
    assert(a100_fp8.requires_fp8_upcast && a100_fp8.effective_dtype == ScalarType::kFP16);

    // Hopper H100/H200 (SM90a): distinct E4M3 vs E5M2 atom names, 128-thread warpgroup WGMMA.
    auto h100_e4m3 = select_mma_atom(h100, ScalarType::kFP8E4M3);
    auto h100_e5m2 = select_mma_atom(h100, ScalarType::kFP8E5M2);
    assert(h100_e4m3.name.find("E4M3E4M3") != std::string::npos);
    assert(h100_e5m2.name.find("E5M2E5M2") != std::string::npos);
    assert(h100_e4m3.issue_threads == 128 && h100_e4m3.scope == MmaIssueScope::kWarpgroup);
    assert(h100_e4m3.uses_smem_a && !h100_e4m3.requires_fp8_upcast);
    assert(select_mma_atom(h200, ScalarType::kBF16).name.find("BF16") != std::string::npos);

    // Blackwell B200 (SM100a): single-thread async issue (CUTLASS ThrID = Layout<_1>),
    // 128-thread consumer warpgroup, 2-CTA group, TMEM accumulator.
    auto b200_fp16 = select_mma_atom(b200, ScalarType::kFP16);
    auto b200_e5m2 = select_mma_atom(b200, ScalarType::kFP8E5M2);
    assert(b200_fp16.issue_threads == 1 && b200_fp16.threads_per_atom == 128);
    assert(b200_fp16.cta_group == 2 && b200_fp16.scope == MmaIssueScope::kSingleThreadAsync);
    assert(b200_fp16.uses_tmem_acc && b200_fp16.uses_smem_a);
    assert(b200_e5m2.k == 32 && b200_e5m2.name.find("E5M2E5M2") != std::string::npos);

    // GeForce Blackwell RTX 5070 Ti (SM120): 32-lane warp mma.sync (no wgmma/tcgen05),
    // native FP8 m16n8k32 without upcast, 64B TMA swizzle atom.
    auto sm120_fp16 = select_mma_atom(rtx5070ti, ScalarType::kFP16);
    auto sm120_e4m3 = select_mma_atom(rtx5070ti, ScalarType::kFP8E4M3);
    auto sm120_e5m2 = select_mma_atom(rtx5070ti, ScalarType::kFP8E5M2);
    assert(sm120_fp16.m == 16 && sm120_fp16.n == 8 && sm120_fp16.k == 16);
    assert(sm120_fp16.issue_threads == 32 && sm120_fp16.scope == MmaIssueScope::kWarp);
    assert(!sm120_fp16.uses_tmem_acc && !sm120_fp16.uses_smem_a && !sm120_fp16.requires_fp8_upcast);
    assert(sm120_e4m3.k == 32 && !sm120_e4m3.requires_fp8_upcast && sm120_e4m3.name.find("E4M3E4M3") != std::string::npos);
    assert(sm120_e5m2.k == 32 && !sm120_e5m2.requires_fp8_upcast && sm120_e5m2.name.find("E5M2E5M2") != std::string::npos);
    assert(sm120_e4m3.preferred_smem_swizzle == affine::NvmmaSwizzleMode::kSwizzle64B);

    // AMD CDNA1/2/3: 64-lane wavefront MFMA.
    auto c1_bf16 = select_mma_atom(cdna1, ScalarType::kBF16);
    auto c1_fp8 = select_mma_atom(cdna1, ScalarType::kFP8E4M3);
    assert(c1_bf16.k == 4 && c1_bf16.requires_agpr_read && c1_bf16.issue_threads == 64);
    assert(c1_bf16.preferred_smem_swizzle == affine::NvmmaSwizzleMode::kSwizzle32B);
    assert(c1_fp8.requires_fp8_upcast && c1_fp8.effective_dtype == ScalarType::kFP16);

    auto c2_bf16 = select_mma_atom(cdna2, ScalarType::kBF16);
    assert(c2_bf16.k == 8 && !c2_bf16.requires_agpr_read);
    assert(select_mma_atom(cdna2, ScalarType::kFP8E5M2).requires_fp8_upcast);

    auto c3_e4m3 = select_mma_atom(cdna3, ScalarType::kFP8E4M3);
    auto c3_e5m2 = select_mma_atom(cdna3, ScalarType::kFP8E5M2);
    assert(c3_e4m3.k == 32 && !c3_e4m3.requires_fp8_upcast);
    assert(c3_e4m3.name.find("FP8E4M3") != std::string::npos);
    assert(c3_e5m2.name.find("FP8E5M2") != std::string::npos);

    // Reject unsupported dtypes explicitly across all 7 targets.
    for (const auto& t : all_supported_targets()) {
        for (ScalarType bad : {ScalarType::kInvalid, ScalarType::kFP32, ScalarType::kINT8, ScalarType::kINT4}) {
            expect_throws_invalid([&] { (void)select_mma_atom(t, bad); });
        }
    }
    return 0;
}
