#include <memory>
#include <string>
#include "backends/common/backend_interface.h"
#include "backends/common/mma_atom.h"
#include "ir/gpu/gpu_ops.h"
#include "ir/nvidia/nvgpu_ops.h"
#include "ir/nvidia/ptx_intrinsics.h"

namespace atlas::backends::nvidia {

namespace {

// Recursively lowers generic GPU tile copies and MMAs to Ampere/Hopper/Blackwell nvgpu ops.
void lower_region_ops(ir::Region& region, const TargetInfo& target) {
    auto& ops = region.mutable_ops();
    for (size_t i = 0; i < ops.size(); ++i) {
        if (auto* copy = dynamic_cast<ir::gpu::TileCopyOp*>(ops[i].get())) {
            std::string role = copy->get_attr_or<std::string>("operand_role", "A");
            uint32_t multicast = (target.default_cluster_m > 1) ? 0x3u : 0u;
            if (target.supports_tma) {
                const uint32_t tma_swizzle_b =
                    (target.arch == TargetArch::kNvidiaRTX5070Ti) ? 64u : 128u;
                auto tma = std::make_unique<ir::nvidia::TMALoadOp>(
                    role == "A" ? "tma_a" : "tma_b", copy->rows(), copy->cols(),
                    copy->stage(), multicast, tma_swizzle_b);
                tma->set_id(copy->id());
                tma->set_attr("operand_role", role);
                if (!target.supports_cluster) tma->set_attr("tma_scope", std::string("cta"));
                ops[i] = std::move(tma);
            } else {
                // Ampere A100 lowers global-to-shared tile copies to cp.async.cg 16B transfers.
                auto cp = std::make_unique<ir::nvidia::CpAsyncOp>(16u, copy->stage());
                cp->set_id(copy->id());
                cp->set_attr("operand_role", role);
                ops[i] = std::move(cp);
            }
            continue;
        }
        if (auto* mma = dynamic_cast<ir::gpu::TiledMmaOp*>(ops[i].get())) {
            const auto atom = select_mma_atom(target, mma->in_dtype());
            if (target.supports_tcgen05) {
                auto umma = std::make_unique<ir::nvidia::TCGen05MMAOp>(
                    mma->tile_m(), mma->tile_n(), mma->tile_k(),
                    mma->in_dtype(), mma->acc_dtype(), atom.cta_group, mma->tile_n());
                umma->set_id(mma->id());
                umma->set_attr("mma_atom", atom.name);
                umma->set_attr("issue_threads", static_cast<int64_t>(atom.issue_threads));
                umma->set_attr("smem_swizzle_bytes", static_cast<int64_t>(static_cast<uint32_t>(atom.preferred_smem_swizzle)));
                ops[i] = std::move(umma);
            } else if (target.supports_wgmma) {
                auto wgmma = std::make_unique<ir::nvidia::WGMMAOp>(
                    mma->tile_m(), mma->tile_n(), mma->tile_k(),
                    mma->in_dtype(), mma->acc_dtype(), atom.uses_smem_a);
                wgmma->set_id(mma->id());
                wgmma->set_attr("mma_atom", atom.name);
                wgmma->set_attr("issue_threads", static_cast<int64_t>(atom.issue_threads));
                wgmma->set_attr("smem_swizzle_bytes", static_cast<int64_t>(static_cast<uint32_t>(atom.preferred_smem_swizzle)));
                ops[i] = std::move(wgmma);
            } else {
                // Ampere A100 lowers tiled GEMM to ldmatrix + warp-level mma.sync.m16n8k16.
                auto sync = std::make_unique<ir::nvidia::MMASyncOp>(atom.m, atom.n, atom.k, atom.effective_dtype);
                sync->set_id(mma->id());
                sync->set_attr("mma_atom", atom.name);
                sync->set_attr("issue_threads", static_cast<int64_t>(atom.issue_threads));
                if (atom.requires_fp8_upcast) sync->set_attr("a100_fp8_upcast", true);
                ops[i] = std::move(sync);
                auto ldmat = std::make_unique<ir::nvidia::PTXIntrinsicOp>(
                    ir::nvidia::PTXIntrinsic::kLdMatrixX4, "smem_to_reg");
                region.insert_op(i, std::move(ldmat));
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

// Lowers vendor-neutral GPU IR to NVIDIA A100/H100/H200/B200 dialect ops and arch passes.
void lower_gpu_to_nvgpu(ir::Region& region, const TargetInfo& target) {
    lower_region_ops(region, target);
    run_async_copy_pass(region, target.supports_tma, target.default_cluster_m > 1);
    if (target.supports_warp_specialization) {
        run_warp_specialization_pass(region, target.supports_tcgen05);
    }
    region.set_attr("target_device", target.device_name);
    region.set_attr("target_arch", target.arch_name);
    region.set_attr("dialect", std::string("nvgpu"));
}

} // namespace atlas::backends::nvidia
