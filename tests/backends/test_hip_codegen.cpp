#include <cassert>
#include <cstdio>
#include <filesystem>
#include <string>
#include "autotuning/modeling/cost_model.h"
#include "autotuning/search/search_space.h"
#include "backends/amd/target/gfx_arch.h"
#include "backends/common/backend_interface.h"
#include "compiler/optimization/pass_manager.h"
#include "generated/manifest/kernel_registry.h"
#include "ir/core/builder.h"
#include "ir/tensor/tensor_ops.h"
#include "runtime/device/device_api.h"

int main() {
    using namespace atlas::ir;
    using namespace atlas::backends;
    using namespace atlas::compiler;
    using namespace atlas::autotuning;

    // Verify CDNA1 (MI100 gfx908), CDNA2 (MI250X gfx90a), and CDNA3 (MI300X gfx942) specs.
    auto cdna1 = amd::get_gfx_target_info(amd::GFXArch::kCDNA1);
    auto cdna2 = amd::get_gfx_target_info(amd::GFXArch::kCDNA2);
    auto cdna3 = amd::get_gfx_target_info(amd::GFXArch::kCDNA3);
    assert(cdna1.arch_name == "gfx908" && !cdna1.supports_direct_global_to_lds && !cdna1.unified_vgpr_agpr);
    assert(cdna1.peak_bf16_tflops < cdna1.peak_fp16_tflops);
    assert(cdna2.arch_name == "gfx90a" && cdna2.supports_direct_global_to_lds && !cdna2.supports_native_fp8);
    assert(cdna3.arch_name == "gfx942" && cdna3.supports_native_fp8 && cdna3.xcd_count == 8);

    auto backend = BackendRegistry::instance().create(Vendor::kAMD);

    // Verify CDNA1 native BF16 k=4 MFMA + VGPR-staged LDS + AGPR readback.
    {
        IRContext ctx;
        Region region;
        IRBuilder builder(ctx);
        builder.set_insertion_region(&region);
        tensor::GemmSpec bf16_spec;
        bf16_spec.m = 4096; bf16_spec.n = 4096; bf16_spec.k = 4096;
        bf16_spec.input_dtype = ScalarType::kBF16;
        bf16_spec.output_dtype = ScalarType::kBF16;
        Value* a = ctx.create_tensor_value(ScalarType::kBF16, {4096, 4096}, "A");
        Value* b = ctx.create_tensor_value(ScalarType::kBF16, {4096, 4096}, "B");
        Value* d = ctx.create_tensor_value(ScalarType::kBF16, {4096, 4096}, "D");
        builder.create<tensor::MatmulOp>(a, b, d, bf16_spec);

        optimization::CompileContext cctx;
        cctx.ir_ctx = &ctx;
        cctx.target = cdna1;
        cctx.gemm_spec = bf16_spec;
        cctx.schedule_tree = scheduling::generate_initial_gemm_schedule(bf16_spec, cdna1);
        auto pm = optimization::build_gemm_pass_pipeline();
        pm.run(region, cctx);
        backend->lower_to_target_ir(region, cdna1);
        std::string hip_src = backend->generate_source(region, cdna1);
        assert(hip_src.find("__builtin_amdgcn_mfma_f32_16x16x4bf16") != std::string::npos);
        assert(hip_src.find("v_accvgpr_read_b32") != std::string::npos);
    }

    for (const auto& target : {cdna1, cdna2, cdna3}) {
        IRContext ctx;
        Region region;
        IRBuilder builder(ctx);
        builder.set_insertion_region(&region);

        tensor::GemmSpec spec;
        spec.m = 4096; spec.n = 4096; spec.k = 4096;
        spec.input_dtype = ScalarType::kFP8E4M3;
        spec.output_dtype = ScalarType::kFP16;
        spec.epilogue = tensor::EpilogueKind::kBiasReLU;

        auto space = SearchSpace::generate_for_gemm(spec, target);
        AnalyticalRooflineModel model(target, spec);
        auto res = run_grid_search(spec, target, space, model);
        assert(res.evaluated_count > 0 && res.predicted_tflops > 50.0);

        Value* a = ctx.create_tensor_value(spec.input_dtype, {spec.m, spec.k}, "A");
        Value* b = ctx.create_tensor_value(spec.input_dtype, {spec.k, spec.n}, "B");
        Value* d = ctx.create_tensor_value(spec.output_dtype, {spec.m, spec.n}, "D");
        builder.create<tensor::MatmulOp>(a, b, d, spec);

        optimization::CompileContext cctx;
        cctx.ir_ctx = &ctx;
        cctx.target = target;
        cctx.gemm_spec = spec;
        cctx.schedule_tree = scheduling::ScheduleTree(res.best_config.to_schedule(spec, target));

        auto pm = optimization::build_gemm_pass_pipeline();
        pm.run(region, cctx);
        backend->lower_to_target_ir(region, target);

        std::string hip_src = backend->generate_source(region, target);
        // Verify autotuned tile & stage parameters propagate identically into emitted HIP source.
        assert(hip_src.find("kBlockM = " + std::to_string(res.best_config.block_tile_m) + ";") != std::string::npos);
        assert(hip_src.find("kBlockN = " + std::to_string(res.best_config.block_tile_n) + ";") != std::string::npos);
        assert(hip_src.find("kBlockK = " + std::to_string(res.best_config.block_tile_k) + ";") != std::string::npos);
        assert(hip_src.find("kStages = " + std::to_string(res.best_config.pipeline_stages) + ";") != std::string::npos);
        assert(hip_src.find("stage = (stage + 1) % kStages;") != std::string::npos);
        assert(hip_src.find("__builtin_amdgcn_sched_group_barrier") != std::string::npos);
        if (target.arch == TargetArch::kAmdCDNA3) {
            assert(hip_src.find("__builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8") != std::string::npos);
            assert(hip_src.find("xcd_id") != std::string::npos);
        } else {
            assert(hip_src.find("CDNA1/CDNA2 fallback") != std::string::npos);
            assert(hip_src.find("__builtin_amdgcn_mfma_f32_32x32x8f16") != std::string::npos);
        }

        auto bin = backend->compile_to_binary(hip_src, target);
        auto mod = atlas::runtime::load_binary_module(bin);
        assert(mod.loaded && mod.metadata.arch == target.arch_name);

        if (target.arch == TargetArch::kAmdCDNA3) {
            // Verify TuningDatabase save/reload roundtrip fidelity.
            std::string db_path = (std::filesystem::temp_directory_path() / "atlas_test_tuning_db.tsv").string();
            TuningDatabase db_out(db_path);
            std::string key = TuningDatabase::make_key(target, spec);
            db_out.upsert(key, res.best_config, res.best_cost_us, res.predicted_tflops);
            assert(db_out.save());

            TuningDatabase db_in(db_path);
            assert(db_in.load() && db_in.entry_count() == 1);
            TuningConfig loaded_cfg;
            double loaded_tflops = 0.0;
            assert(db_in.query(key, loaded_cfg, &loaded_tflops));
            assert(loaded_cfg.block_tile_m == res.best_config.block_tile_m);
            assert(loaded_cfg.block_tile_n == res.best_config.block_tile_n);
            assert(loaded_cfg.block_tile_k == res.best_config.block_tile_k);
            assert(loaded_cfg.pipeline_stages == res.best_config.pipeline_stages);
            assert(loaded_tflops > 50.0);
            std::filesystem::remove(db_path);
        }
    }

    // Verify materialized generated/ kernel library covers CDNA1, CDNA2, and CDNA3.
    const auto& klib = atlas::generated::KernelLibrary::instance();
    assert(klib.select_best("cdna1", "bf16", "tn", "bias_relu", "replicated", 4096, 4096, 4096) != nullptr);
    assert(klib.select_best("cdna2", "fp16", "tn", "bias_gelu", "row_parallel", 4096, 4096, 4096) != nullptr);
    assert(klib.select_best("cdna3", "fp8_e4m3", "tn", "bias_gelu", "fused_gemm_rs", 4096, 4096, 4096) != nullptr);
    return 0;
}
