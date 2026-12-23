#include <cassert>
#include <string>
#include "backends/common/backend_interface.h"
#include "compiler/optimization/pass_manager.h"
#include "compiler/scheduling/schedule_tree.h"
#include "ir/core/builder.h"
#include "ir/tensor/tensor_ops.h"

int main() {
    using namespace atlas::ir;
    using namespace atlas::compiler;

    // Verify initial GEMM schedule and full middle-end pipeline across all 5 GPU targets.
    for (const auto& target : atlas::backends::all_supported_targets()) {
        IRContext ctx;
        Region region;
        IRBuilder builder(ctx);
        builder.set_insertion_region(&region);

        tensor::GemmSpec spec;
        spec.m = 4096; spec.n = 4096; spec.k = 4096;
        spec.input_dtype = ScalarType::kFP16;
        spec.output_dtype = ScalarType::kFP16;
        spec.sharding = tensor::GemmShardingKind::kRowParallel;
        spec.world_size = 4;

        Value* a = ctx.create_tensor_value(spec.input_dtype, {spec.m, spec.k}, "A");
        Value* b = ctx.create_tensor_value(spec.input_dtype, {spec.k, spec.n}, "B");
        Value* bias = ctx.create_tensor_value(spec.output_dtype, {spec.n}, "bias");
        Value* tmp = ctx.create_tensor_value(spec.output_dtype, {spec.m, spec.n}, "tmp");
        Value* out = ctx.create_tensor_value(spec.output_dtype, {spec.m, spec.n}, "D");

        builder.create<tensor::MatmulOp>(a, b, tmp, spec);
        builder.create<tensor::EpilogueOp>(tmp, bias, out, tensor::EpilogueKind::kBiasGELU);

        optimization::CompileContext cctx;
        cctx.ir_ctx = &ctx;
        cctx.target = target;
        cctx.gemm_spec = spec;
        cctx.schedule_tree = scheduling::generate_initial_gemm_schedule(spec, target);

        auto pm = optimization::build_gemm_pass_pipeline();
        pm.run(region, cctx);

        assert(cctx.gemm_spec.epilogue == tensor::EpilogueKind::kBiasGELU);
        assert(cctx.footprint.fits_hardware);
        assert(cctx.bank_conflicts.conflict_free);
        assert(cctx.total_dynamic_shared_bytes > 0);
        assert(cctx.executed_passes.size() == 12);

        std::string ir_str = region_to_string(region);
        assert(ir_str.find("affine.for") != std::string::npos);
        assert(ir_str.find("gpu.tiled_mma") != std::string::npos);
        assert(ir_str.find("gpu.tile_copy") != std::string::npos);
    }
    return 0;
}
