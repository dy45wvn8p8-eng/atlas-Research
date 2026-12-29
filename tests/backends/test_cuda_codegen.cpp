#include <cassert>
#include <string>
#include <vector>
#include "autotuning/modeling/cost_model.h"
#include "autotuning/search/search_space.h"
#include "backends/common/backend_interface.h"
#include "backends/nvidia/target/sm_arch.h"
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

    // Verify distinct hardware calibration across A100, H100, H200, B200, and workstation RTX 5070 Ti (sm_120).
    auto a100 = nvidia::get_sm_target_info(nvidia::SMArch::kA100);
    auto h100 = nvidia::get_sm_target_info(nvidia::SMArch::kH100);
    auto h200 = nvidia::get_sm_target_info(nvidia::SMArch::kH200);
    auto b200 = nvidia::get_sm_target_info(nvidia::SMArch::kB200);
    auto rtx5070ti = nvidia::get_sm_target_info(nvidia::SMArch::kRTX5070Ti);
    assert(a100.arch_name == "sm_80" && !a100.supports_tma && a100.supports_cp_async && a100.peak_fp16_tflops == 312.0);
    assert(h100.arch_name == "sm_90a" && h100.hbm_bandwidth_gbps == 3350.0);
    assert(h200.arch_name == "sm_90a" && h200.hbm_bandwidth_gbps == 4800.0);
    assert(b200.arch_name == "sm_100a" && b200.tensor_memory_bytes_per_sm == 256u * 1024u);
    assert(rtx5070ti.arch_name == "sm_120" && rtx5070ti.supports_tma && !rtx5070ti.supports_wgmma &&
           !rtx5070ti.supports_tcgen05 && !rtx5070ti.supports_cluster && rtx5070ti.supports_native_fp8 &&
           rtx5070ti.max_shared_mem_per_block == 101376u);

    auto backend = BackendRegistry::instance().create(Vendor::kNVIDIA);

    for (const auto& target : {a100, h100, h200, b200, rtx5070ti}) {
        IRContext ctx;
        Region region;
        IRBuilder builder(ctx);
        builder.set_insertion_region(&region);

        tensor::GemmSpec spec;
        spec.m = 4096; spec.n = 4096; spec.k = 4096;
        spec.input_dtype = ScalarType::kFP16;
        spec.output_dtype = ScalarType::kFP16;
        spec.epilogue = tensor::EpilogueKind::kBiasGELU;

        auto space = SearchSpace::generate_for_gemm(spec, target);
        AnalyticalRooflineModel model(target, spec);
        auto grid = run_grid_search(spec, target, space, model);
        const double min_expected_tf = (target.arch == TargetArch::kNvidiaRTX5070Ti) ? 60.0 : 200.0;
        assert(grid.evaluated_count > 0 && grid.predicted_tflops > min_expected_tf);

        Value* a = ctx.create_tensor_value(spec.input_dtype, {spec.m, spec.k}, "A");
        Value* b = ctx.create_tensor_value(spec.input_dtype, {spec.k, spec.n}, "B");
        Value* d = ctx.create_tensor_value(spec.output_dtype, {spec.m, spec.n}, "D");
        builder.create<tensor::MatmulOp>(a, b, d, spec);

        optimization::CompileContext cctx;
        cctx.ir_ctx = &ctx;
        cctx.target = target;
        cctx.gemm_spec = spec;
        cctx.schedule_tree = scheduling::ScheduleTree(grid.best_config.to_schedule(spec, target));

        auto pm = optimization::build_gemm_pass_pipeline();
        pm.run(region, cctx);
        backend->lower_to_target_ir(region, target);

        std::string cuda_src = backend->generate_source(region, target);
        // Verify autotuned tile & stage parameters propagate identically into emitted CUDA source.
        assert(cuda_src.find("kBlockM = " + std::to_string(grid.best_config.block_tile_m) + ";") != std::string::npos);
        assert(cuda_src.find("kBlockN = " + std::to_string(grid.best_config.block_tile_n) + ";") != std::string::npos);
        assert(cuda_src.find("kBlockK = " + std::to_string(grid.best_config.block_tile_k) + ";") != std::string::npos);
        assert(cuda_src.find("kStages = " + std::to_string(grid.best_config.pipeline_stages) + ";") != std::string::npos);
        if (target.arch == TargetArch::kNvidiaA100) {
            assert(cuda_src.find("cp.async.cg.shared.global") != std::string::npos);
            assert(cuda_src.find("ldmatrix.sync.aligned") != std::string::npos);
            assert(cuda_src.find("mma.sync.aligned.m16n8k16") != std::string::npos);
        } else if (target.arch == TargetArch::kNvidiaRTX5070Ti) {
            assert(cuda_src.find("cp.async.bulk.tensor.2d.shared::cta") != std::string::npos);
            assert(cuda_src.find("ldmatrix.sync.aligned.m8n8.x4") != std::string::npos);
            assert(cuda_src.find("mma.sync.aligned.m16n8k16") != std::string::npos);
            assert(cuda_src.find("cuTensorMapEncodeTiled") != std::string::npos);
            assert(cuda_src.find("wgmma.mma_async") == std::string::npos);
            assert(cuda_src.find("tcgen05.mma") == std::string::npos);
        } else if (target.supports_tcgen05) {
            assert(cuda_src.find("tcgen05.mma") != std::string::npos);
            assert(cuda_src.find("tcgen05.alloc") != std::string::npos);
        } else {
            assert(cuda_src.find("cp.async.bulk.tensor.2d") != std::string::npos);
            assert(cuda_src.find("wgmma.mma_async") != std::string::npos);
        }

        auto bin = backend->compile_to_binary(cuda_src, target);
        auto mod = atlas::runtime::load_binary_module(bin);
        assert(mod.loaded && mod.metadata.arch == target.arch_name);

        if (target.arch == TargetArch::kNvidiaH100) {
            auto evo = run_evolutionary_search(spec, target, space, model, 5, 8, 42);
            assert(evo.evaluated_count > 0 && evo.predicted_tflops > 200.0);
        }
    }

    // Verify materialized generated/ kernel library indexes all 4 NVIDIA targets.
    const auto& klib = atlas::generated::KernelLibrary::instance();
    assert(klib.total_kernels() > 15000);
    assert(klib.select_best("a100", "fp16", "tn", "bias_gelu", "replicated", 4096, 4096, 4096) != nullptr);
    assert(klib.select_best("b200", "fp8_e4m3", "tn", "bias_gelu", "fused_gemm_rs", 4096, 4096, 4096) != nullptr);

    // Verify FP64 CPU reference GEMM and numerical checker.
    tensor::GemmSpec small;
    small.m = 2; small.n = 2; small.k = 2;
    small.epilogue = tensor::EpilogueKind::kBiasReLU;
    auto ref = compute_reference_gemm({1.0f, 2.0f, -3.0f, 1.0f}, {2.0f, 0.0f, 1.0f, 2.0f}, {}, {1.0f, -1.0f}, small);
    auto check = check_numerical_accuracy({5.001f, 2.999f, 0.0f, 1.001f}, ref, ScalarType::kFP16);
    assert(check.passed && !check.has_nan_or_inf && check.cosine_similarity > 0.9999);
    return 0;
}
