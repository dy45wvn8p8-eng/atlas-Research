#include <algorithm>
#include <memory>
#include "compiler/optimization/pass_manager.h"
#include "ir/affine/affine_ops.h"
#include "ir/gpu/gpu_ops.h"

namespace atlas::compiler::optimization {

namespace {

// Inserts multi-stage async prologue copies and stage-tracked barriers around the K loop.
void pipeline_in_region(ir::Region& region, CompileContext* ctx) {
    uint32_t stages = ctx ? std::max(1u, ctx->schedule_tree.schedule().pipeline_stages) : 3u;
    bool use_mbarrier = ctx ? ctx->schedule_tree.schedule().use_tma : false;

    for (auto& op : region.mutable_ops()) {
        auto* loop = dynamic_cast<ir::affine::AffineForOp*>(op.get());
        if (!loop || !loop->body()) continue;

        if (!loop->is_parallel()) {
            loop->set_attr("pipelined", true);
            loop->set_attr("pipeline_stages", static_cast<int64_t>(stages));
            loop->set_attr("prologue_stages", static_cast<int64_t>(stages > 1 ? stages - 1 : 0));

            auto wait_barrier = std::make_unique<ir::gpu::BarrierOp>(use_mbarrier, 0);
            auto release_barrier = std::make_unique<ir::gpu::BarrierOp>(use_mbarrier, stages - 1);
            if (ctx && ctx->ir_ctx) {
                wait_barrier->set_id(ctx->ir_ctx->next_id());
                release_barrier->set_id(ctx->ir_ctx->next_id());
            }
            wait_barrier->set_attr("phase", std::string("wait_producer"));
            release_barrier->set_attr("phase", std::string("release_stage"));

            // Place wait barrier right before the first TiledMmaOp and release barrier after it.
            auto& body_ops = loop->body()->mutable_ops();
            size_t mma_pos = body_ops.size();
            for (size_t i = 0; i < body_ops.size(); ++i) {
                if (dynamic_cast<ir::gpu::TiledMmaOp*>(body_ops[i].get())) {
                    mma_pos = i;
                    break;
                }
            }
            loop->body()->insert_op(mma_pos, std::move(wait_barrier));
            loop->body()->append_op(std::move(release_barrier));
            return;
        }
        pipeline_in_region(*loop->body(), ctx);
    }
}

// Concrete pass wrappers connecting all compiler analyses and transformations to PassManager.
class DependencePass : public Pass {
public:
    const char* name() const override { return "dependence_analysis"; }
    void run(ir::Region& region) override { (void)analysis::analyze_loop_dependences(region); }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        ctx.dependence = analysis::analyze_loop_dependences(region);
    }
};

class EpilogueFusionPass : public Pass {
public:
    const char* name() const override { return "epilogue_fusion"; }
    void run(ir::Region& region) override { transformation::fuse_gemm_epilogue(region, nullptr); }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        transformation::fuse_gemm_epilogue(region, &ctx);
    }
};

class BufferizationPass : public Pass {
public:
    const char* name() const override { return "bufferization"; }
    void run(ir::Region& region) override {
        bufferization::lower_tensor_to_memref(region, nullptr);
        bufferization::run_inplace_analysis(region, nullptr);
    }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        bufferization::lower_tensor_to_memref(region, &ctx);
        bufferization::run_inplace_analysis(region, &ctx);
    }
};

class LoopTilingPass : public Pass {
public:
    const char* name() const override { return "loop_tiling"; }
    void run(ir::Region& region) override { (void)region; }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        transformation::tile_gemm_loops(region, ctx);
    }
};

class SharedMemPromotionPass : public Pass {
public:
    const char* name() const override { return "shared_mem_promotion"; }
    void run(ir::Region& region) override { run_shared_mem_promotion(region, nullptr); }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        run_shared_mem_promotion(region, &ctx);
    }
};

class MemoryCoalescingPass : public Pass {
public:
    const char* name() const override { return "memory_coalescing"; }
    void run(ir::Region& region) override { run_memory_coalescing(region, nullptr); }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        run_memory_coalescing(region, &ctx);
    }
};

class VectorizationPass : public Pass {
public:
    const char* name() const override { return "vectorization"; }
    void run(ir::Region& region) override { transformation::vectorize_memory_ops(region, 8); }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        transformation::vectorize_memory_ops(region, ctx.schedule_tree.schedule().vector_width);
    }
};

class SwizzlingPass : public Pass {
public:
    const char* name() const override { return "swizzling"; }
    void run(ir::Region& region) override { run_swizzling(region, nullptr); }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        run_swizzling(region, &ctx);
    }
};

class SoftwarePipeliningPass : public Pass {
public:
    const char* name() const override { return "software_pipelining"; }
    void run(ir::Region& region) override { run_software_pipelining(region, nullptr); }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        run_software_pipelining(region, &ctx);
    }
};

class LoopUnrollingPass : public Pass {
public:
    const char* name() const override { return "loop_unrolling"; }
    void run(ir::Region& region) override { transformation::unroll_loops(region, 2); }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        transformation::unroll_loops(region, ctx.schedule_tree.schedule().unroll_k);
    }
};

class StorageRewritePass : public Pass {
public:
    const char* name() const override { return "storage_rewrite"; }
    void run(ir::Region& region) override { (void)bufferization::run_storage_rewrite(region, nullptr); }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        ctx.liveness = analysis::analyze_buffer_liveness(region);
        ctx.total_dynamic_shared_bytes = bufferization::run_storage_rewrite(region, &ctx);
    }
};

class MemoryFootprintPass : public Pass {
public:
    const char* name() const override { return "memory_footprint"; }
    void run(ir::Region& region) override { (void)analysis::estimate_shared_memory_bytes(region); }
    void run_with_context(ir::Region& region, CompileContext& ctx) override {
        (void)region;
        ctx.footprint = analysis::estimate_memory_footprint(
            ctx.gemm_spec, ctx.schedule_tree.schedule(), ctx.target);
    }
};

} // namespace

// Transforms tiled K loops into multi-stage async producer-consumer software pipelines.
void run_software_pipelining(ir::Region& region, CompileContext* ctx) {
    pipeline_in_region(region, ctx);
}

// Constructs the ordered middle-end pass pipeline lowering Tensor GEMM IR to GPU IR.
PassManager build_gemm_pass_pipeline() {
    PassManager pm;
    pm.add_pass(std::make_unique<DependencePass>());
    pm.add_pass(std::make_unique<EpilogueFusionPass>());
    pm.add_pass(std::make_unique<BufferizationPass>());
    pm.add_pass(std::make_unique<LoopTilingPass>());
    pm.add_pass(std::make_unique<SharedMemPromotionPass>());
    pm.add_pass(std::make_unique<MemoryCoalescingPass>());
    pm.add_pass(std::make_unique<VectorizationPass>());
    pm.add_pass(std::make_unique<SwizzlingPass>());
    pm.add_pass(std::make_unique<SoftwarePipeliningPass>());
    pm.add_pass(std::make_unique<LoopUnrollingPass>());
    pm.add_pass(std::make_unique<StorageRewritePass>());
    pm.add_pass(std::make_unique<MemoryFootprintPass>());
    return pm;
}

} // namespace atlas::compiler::optimization
