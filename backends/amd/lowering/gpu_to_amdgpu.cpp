#include <memory>
#include <string>
#include "backends/common/backend_interface.h"
#include "backends/common/mma_atom.h"
#include "ir/amd/amdgpu_ops.h"
#include "ir/amd/rocdl_intrinsics.h"
#include "ir/gpu/gpu_ops.h"

namespace atlas::backends::amd {

namespace {

// Recursively lowers generic GPU tile copies and MMAs into CDNA1/CDNA2/CDNA3 amdgpu ops.
void lower_region_ops(ir::Region& region, const TargetInfo& target) {
    auto& ops = region.mutable_ops();
    for (size_t i = 0; i < ops.size(); ++i) {
        if (auto* copy = dynamic_cast<ir::gpu::TileCopyOp*>(ops[i].get())) {
            std::string role = copy->get_attr_or<std::string>("operand_role", "A");
            if (target.supports_direct_global_to_lds) {
                auto lds_load = std::make_unique<ir::amd::GlobalLoadToLDSOp>(
                    role == "A" ? "lds_A" : "lds_B", 16u, copy->rows(), copy->cols(), copy->stage());
                lds_load->set_id(copy->id());
                lds_load->set_attr("operand_role", role);
                ops[i] = std::move(lds_load);
            } else {
                // CDNA1 (gfx908) lacks direct Global-to-LDS DMA and stages tiles via VGPRs.
                copy->set_attr("lds_staging", std::string("vgpr_staged_cdna1"));
            }
            continue;
        }
        if (auto* mma = dynamic_cast<ir::gpu::TiledMmaOp*>(ops[i].get())) {
            const auto atom = select_mma_atom(target, mma->in_dtype());
            const bool use_cdna3_fp8 =
                (target.arch == TargetArch::kAmdCDNA3) && ir::Type{atom.effective_dtype, 1}.is_fp8();
            auto mfma = std::make_unique<ir::amd::MFMAOp>(
                atom.m, atom.n, atom.k, atom.effective_dtype, mma->acc_dtype(), 1u, use_cdna3_fp8);
            mfma->set_id(mma->id());
            mfma->set_attr("mma_atom", atom.name);
            mfma->set_attr("issue_threads", static_cast<int64_t>(atom.issue_threads));
            mfma->set_attr("smem_swizzle_bytes", static_cast<int64_t>(static_cast<uint32_t>(atom.preferred_smem_swizzle)));
            if (atom.requires_fp8_upcast) mfma->set_attr("fp8_to_fp16_upcast", true);
            ops[i] = std::move(mfma);

            if (atom.requires_agpr_read || !target.unified_vgpr_agpr) {
                // CDNA1 requires explicit v_accvgpr_read_b32 to copy AGPR accumulators to VGPRs.
                auto agpr_read = std::make_unique<ir::amd::ROCDLIntrinsicOp>(
                    ir::amd::ROCDLIntrinsic::kAccVgprReadB32);
                region.insert_op(i + 1, std::move(agpr_read));
                ++i;
            }
            continue;
        }
        for (ir::Region* child : ops[i]->nested_regions()) {
            if (child) lower_region_ops(*child, target);
        }
    }
}

} // namespace

// Lowers vendor-neutral GPU IR into CDNA1/CDNA2/CDNA3 amdgpu dialect ops and wavefront passes.
void lower_gpu_to_amdgpu(ir::Region& region, const TargetInfo& target) {
    lower_region_ops(region, target);
    if (target.supports_direct_global_to_lds) run_lds_direct_load_pass(region);
    run_wavefront_schedule_pass(region, target.xcd_count > 1);
    region.set_attr("target_device", target.device_name);
    region.set_attr("target_arch", target.arch_name);
    region.set_attr("dialect", std::string("amdgpu"));
}

} // namespace atlas::backends::amd
