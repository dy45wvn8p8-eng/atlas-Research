#include <algorithm>
#include <memory>
#include "compiler/optimization/pass_manager.h"
#include "ir/affine/affine_map.h"
#include "ir/affine/affine_ops.h"
#include "ir/core/builder.h"
#include "ir/gpu/gpu_ops.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::compiler::transformation {

// Lowers a MatmulOp into multi-level block, K-reduction, and warp tiled AffineFor loops.
void tile_gemm_loops(ir::Region& region, optimization::CompileContext& ctx) {
    ir::tensor::MatmulOp* matmul = nullptr;
    size_t matmul_idx = 0;
    for (size_t i = 0; i < region.ops().size(); ++i) {
        if (auto* m = dynamic_cast<ir::tensor::MatmulOp*>(region.ops()[i].get())) {
            matmul = m;
            matmul_idx = i;
            break;
        }
    }
    if (!matmul || !ctx.ir_ctx) return;

    const auto& spec = matmul->spec();
    const auto& sched = ctx.schedule_tree.schedule();
    ctx.gemm_spec = spec;

    // Partition effective M/N/K bounds when multi-GPU tensor sharding or Split-K is active.
    int64_t eff_m = spec.m;
    int64_t eff_n = spec.n;
    int64_t eff_k = spec.k;
    if (sched.world_size > 1) {
        if (sched.sharding == ir::tensor::GemmShardingKind::kRowParallel ||
            sched.sharding == ir::tensor::GemmShardingKind::kSplitK ||
            sched.sharding == ir::tensor::GemmShardingKind::kFusedGemmReduceScatter) {
            eff_k = (spec.k + sched.world_size - 1) / sched.world_size;
        } else if (sched.sharding == ir::tensor::GemmShardingKind::kColumnParallel ||
                   sched.sharding == ir::tensor::GemmShardingKind::kFusedAllGatherGemm) {
            eff_n = (spec.n + sched.world_size - 1) / sched.world_size;
        } else if (sched.sharding == ir::tensor::GemmShardingKind::kSumma2D) {
            uint32_t side = 1;
            while ((side + 1) * (side + 1) <= sched.world_size) ++side;
            eff_m = (spec.m + side - 1) / side;
            eff_n = (spec.n + side - 1) / side;
        }
    }
    if (sched.split_k > 1) eff_k = (eff_k + sched.split_k - 1) / sched.split_k;

    ir::IRBuilder builder(*ctx.ir_ctx);
    ir::Value* a_val = matmul->operands().size() > 0 ? matmul->operands()[0] : nullptr;
    ir::Value* b_val = matmul->operands().size() > 1 ? matmul->operands()[1] : nullptr;
    ir::Value* out_val = matmul->results().empty() ? nullptr : matmul->results()[0];

    auto block_m_loop = std::make_unique<ir::affine::AffineForOp>(0, eff_m, sched.block_m, "bm", true);
    block_m_loop->set_id(ctx.ir_ctx->next_id());
    block_m_loop->set_attr("gpu_bind", std::string("blockIdx.y"));
    if (sched.xcd_swizzle) block_m_loop->set_attr("xcd_swizzle", true);

    builder.set_insertion_region(block_m_loop->body());
    auto* block_n_loop = builder.create<ir::affine::AffineForOp>(0, eff_n, sched.block_n, "bn", true);
    block_n_loop->set_attr("gpu_bind", std::string("blockIdx.x"));

    builder.set_insertion_region(block_n_loop->body());
    ir::Value* acc_val = ctx.ir_ctx->create_tensor_value(
        spec.accum_dtype, {static_cast<int64_t>(sched.block_m), static_cast<int64_t>(sched.block_n)}, "acc_frag");
    ir::gpu::MemRefDescriptor acc_desc;
    acc_desc.symbol_name = sched.use_tmem ? "acc_tmem" : "acc_reg";
    acc_desc.element_type = spec.accum_dtype;
    acc_desc.shape = {static_cast<int64_t>(sched.block_m), static_cast<int64_t>(sched.block_n)};
    acc_desc.space = sched.use_tmem ? ir::gpu::AddressSpace::kTensorMemory : ir::gpu::AddressSpace::kLocal;
    builder.create<ir::gpu::AllocOp>(acc_val, acc_desc);

    auto* k_loop = builder.create<ir::affine::AffineForOp>(0, eff_k, sched.block_k, "bk", false);
    k_loop->set_attr("pipeline_stages", static_cast<int64_t>(sched.pipeline_stages));

    builder.set_insertion_region(k_loop->body());
    ir::Value* a_frag = ctx.ir_ctx->create_value(ir::Type{spec.input_dtype, 1}, nullptr, "a_frag");
    ir::Value* b_frag = ctx.ir_ctx->create_value(ir::Type{spec.input_dtype, 1}, nullptr, "b_frag");
    auto* load_a = builder.create<ir::affine::AffineLoadOp>(
        a_val, a_frag, ir::affine::AffineMap::make_row_major_2d(sched.block_k));
    load_a->set_attr("operand_role", std::string("A"));
    load_a->set_attr("elem_bytes", static_cast<int64_t>(ir::Type{spec.input_dtype, 1}.byte_size()));
    auto* load_b = builder.create<ir::affine::AffineLoadOp>(
        b_val, b_frag, ir::affine::AffineMap::make_row_major_2d(sched.block_k));
    load_b->set_attr("operand_role", std::string("B"));
    load_b->set_attr("elem_bytes", static_cast<int64_t>(ir::Type{spec.input_dtype, 1}.byte_size()));

    auto* mma = builder.create<ir::gpu::TiledMmaOp>(
        a_frag, b_frag, acc_val, sched.mma_m, sched.mma_n, sched.mma_k,
        spec.input_dtype, spec.accum_dtype);
    mma->set_attr("block_tile", std::vector<int64_t>{sched.block_m, sched.block_n, sched.block_k});

    builder.set_insertion_region(block_n_loop->body());
    auto* store_c = builder.create<ir::affine::AffineStoreOp>(
        acc_val, out_val, ir::affine::AffineMap::make_row_major_2d(eff_n));
    store_c->set_attr("epilogue", std::string(ir::tensor::epilogue_name(spec.epilogue)));
    store_c->set_attr("elem_bytes", static_cast<int64_t>(ir::Type{spec.output_dtype, 1}.byte_size()));

    region.mutable_ops()[matmul_idx] = std::move(block_m_loop);
    region.set_attr("gemm_m", spec.m);
    region.set_attr("gemm_n", spec.n);
    region.set_attr("gemm_k", spec.k);
    region.set_attr("gemm_dtype", std::string(ir::Type::scalar_name(spec.input_dtype)));
    region.set_attr("gemm_epilogue", std::string(ir::tensor::epilogue_name(spec.epilogue)));
    region.set_attr("gemm_sharding", std::string(ir::tensor::sharding_name(sched.sharding)));
    region.set_attr("world_size", static_cast<int64_t>(sched.world_size));
    // Persist the active (autotuned or user-supplied) schedule on the IR region for downstream codegen.
    region.set_attr("sched_block_m", static_cast<int64_t>(sched.block_m));
    region.set_attr("sched_block_n", static_cast<int64_t>(sched.block_n));
    region.set_attr("sched_block_k", static_cast<int64_t>(sched.block_k));
    region.set_attr("sched_pipeline_stages", static_cast<int64_t>(sched.pipeline_stages));
    region.set_attr("sched_swizzle_bits", static_cast<int64_t>(sched.swizzle_bits));
    region.set_attr("sched_num_warps", static_cast<int64_t>(sched.num_warps));
    region.set_attr("sched_threads_per_block", static_cast<int64_t>(sched.threads_per_block));
    region.set_attr("sched_cluster_m", static_cast<int64_t>(sched.cluster_m));
    region.set_attr("sched_cluster_n", static_cast<int64_t>(sched.cluster_n));
    region.set_attr("sched_split_k", static_cast<int64_t>(sched.split_k));
    region.set_attr("sched_warp_specialized", sched.warp_specialized);
    region.set_attr("sched_use_tma", sched.use_tma);
    region.set_attr("sched_use_tmem", sched.use_tmem);
    region.set_attr("sched_use_lds_direct_load", sched.use_lds_direct_load);
    region.set_attr("sched_xcd_swizzle", sched.xcd_swizzle);
}

// Tiles a standalone AffineForOp loop by updating its outer step to tile_size.
void tile_loop(ir::affine::AffineForOp& loop, int64_t tile_size) {
    if (tile_size <= 0) return;
    loop.set_bounds(loop.lower_bound(), loop.upper_bound(), tile_size);
    loop.set_attr("tile_size", tile_size);
}

} // namespace atlas::compiler::transformation
