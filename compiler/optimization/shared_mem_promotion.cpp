#include <algorithm>
#include <memory>
#include "compiler/optimization/pass_manager.h"
#include "ir/affine/affine_ops.h"
#include "ir/gpu/gpu_ops.h"

namespace atlas::compiler::optimization {

namespace {

// Recursively locates the K reduction loop and inserts shared/LDS staging allocations and copies.
void promote_in_region(ir::Region& region, CompileContext* ctx) {
    for (auto& op : region.mutable_ops()) {
        auto* loop = dynamic_cast<ir::affine::AffineForOp*>(op.get());
        if (!loop || !loop->body()) continue;

        if (!loop->is_parallel()) {
            uint32_t bm = ctx ? ctx->schedule_tree.schedule().block_m : 128;
            uint32_t bn = ctx ? ctx->schedule_tree.schedule().block_n : 128;
            uint32_t bk = ctx ? ctx->schedule_tree.schedule().block_k : 64;
            uint32_t stages = ctx ? std::max(1u, ctx->schedule_tree.schedule().pipeline_stages) : 2;
            ir::ScalarType dtype = ctx ? ctx->gemm_spec.input_dtype : ir::ScalarType::kFP16;
            // Targets lacking native FP8 (A100, CDNA1, CDNA2) stage tiles as FP16 in SMEM/LDS.
            if (ctx && !ctx->target.supports_native_fp8 && ir::Type{dtype, 1}.is_fp8()) {
                dtype = ir::ScalarType::kFP16;
            }

            ir::Value* smem_a_val = ctx && ctx->ir_ctx
                ? ctx->ir_ctx->create_tensor_value(dtype, {stages, bm, bk}, "smem_A")
                : nullptr;
            ir::Value* smem_b_val = ctx && ctx->ir_ctx
                ? ctx->ir_ctx->create_tensor_value(dtype, {stages, bn, bk}, "smem_B")
                : nullptr;

            ir::gpu::MemRefDescriptor desc_a;
            desc_a.symbol_name = "smem_A";
            desc_a.element_type = dtype;
            desc_a.shape = {stages, bm, bk};
            desc_a.space = ir::gpu::AddressSpace::kShared;
            desc_a.alignment_bytes = 128;

            ir::gpu::MemRefDescriptor desc_b;
            desc_b.symbol_name = "smem_B";
            desc_b.element_type = dtype;
            desc_b.shape = {stages, bn, bk};
            desc_b.space = ir::gpu::AddressSpace::kShared;
            desc_b.alignment_bytes = 128;

            // Extract global A/B source values and rewire inner loads to read from staged shared/LDS buffers.
            ir::Value* global_a = nullptr;
            ir::Value* global_b = nullptr;
            for (auto& inner : loop->body()->mutable_ops()) {
                if (auto* load = dynamic_cast<ir::affine::AffineLoadOp*>(inner.get())) {
                    std::string role = load->get_attr_or<std::string>("operand_role", "");
                    if (role == "A" && !load->operands().empty()) {
                        global_a = load->operands()[0];
                        if (smem_a_val) load->set_operands({smem_a_val});
                    } else if (role == "B" && !load->operands().empty()) {
                        global_b = load->operands()[0];
                        if (smem_b_val) load->set_operands({smem_b_val});
                    }
                    load->set_attr("shared_access", true);
                    load->set_attr("elem_bytes", static_cast<int64_t>(ir::Type{dtype, 1}.byte_size()));
                }
            }

            auto alloc_a = std::make_unique<ir::gpu::AllocOp>(smem_a_val, desc_a);
            auto alloc_b = std::make_unique<ir::gpu::AllocOp>(smem_b_val, desc_b);
            auto copy_a = std::make_unique<ir::gpu::TileCopyOp>(
                global_a, smem_a_val, ir::gpu::AddressSpace::kGlobal, ir::gpu::AddressSpace::kShared, bm, bk, 0, true);
            auto copy_b = std::make_unique<ir::gpu::TileCopyOp>(
                global_b, smem_b_val, ir::gpu::AddressSpace::kGlobal, ir::gpu::AddressSpace::kShared, bn, bk, 0, true);
            copy_a->set_attr("operand_role", std::string("A"));
            copy_b->set_attr("operand_role", std::string("B"));

            if (ctx && ctx->ir_ctx) {
                alloc_a->set_id(ctx->ir_ctx->next_id());
                alloc_b->set_id(ctx->ir_ctx->next_id());
                copy_a->set_id(ctx->ir_ctx->next_id());
                copy_b->set_id(ctx->ir_ctx->next_id());
            }

            loop->body()->insert_op(0, std::move(copy_b));
            loop->body()->insert_op(0, std::move(copy_a));
            loop->body()->insert_op(0, std::move(alloc_b));
            loop->body()->insert_op(0, std::move(alloc_a));
            return;
        }
        promote_in_region(*loop->body(), ctx);
    }
}

} // namespace

// Promotes A and B matrix tiles from global HBM into staged shared memory / LDS buffers.
void run_shared_mem_promotion(ir::Region& region, CompileContext* ctx) {
    promote_in_region(region, ctx);
}

} // namespace atlas::compiler::optimization
