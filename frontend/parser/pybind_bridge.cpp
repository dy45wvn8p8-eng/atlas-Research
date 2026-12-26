#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include "autotuning/modeling/cost_model.h"
#include "autotuning/search/search_space.h"
#include "backends/common/backend_interface.h"
#include "compiler/optimization/pass_manager.h"
#include "generated/manifest/kernel_registry.h"
#include "ir/core/builder.h"
#include "ir/tensor/tensor_ops.h"
#include "runtime/device/device_api.h"
#include "runtime/distributed/communicator.h"

namespace atlas::frontend {

namespace {

// Escapes special characters so generated IR and CUDA/HIP code embed cleanly in JSON strings.
std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 32);
    for (char c : input) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    return out;
}

ir::ScalarType parse_scalar(const char* name) {
    std::string s = name ? name : "fp16";
    if (s == "fp32") return ir::ScalarType::kFP32;
    if (s == "bf16") return ir::ScalarType::kBF16;
    if (s == "fp8" || s == "fp8_e4m3") return ir::ScalarType::kFP8E4M3;
    if (s == "fp8_e5m2") return ir::ScalarType::kFP8E5M2;
    return ir::ScalarType::kFP16;
}

ir::tensor::EpilogueKind parse_epilogue(const char* name) {
    std::string s = name ? name : "none";
    if (s == "bias") return ir::tensor::EpilogueKind::kBias;
    if (s == "bias_relu") return ir::tensor::EpilogueKind::kBiasReLU;
    if (s == "bias_gelu") return ir::tensor::EpilogueKind::kBiasGELU;
    if (s == "residual_add") return ir::tensor::EpilogueKind::kResidualAdd;
    return ir::tensor::EpilogueKind::kNone;
}

ir::tensor::GemmShardingKind parse_sharding(const char* name) {
    std::string s = name ? name : "replicated";
    if (s == "row_parallel") return ir::tensor::GemmShardingKind::kRowParallel;
    if (s == "column_parallel") return ir::tensor::GemmShardingKind::kColumnParallel;
    if (s == "split_k") return ir::tensor::GemmShardingKind::kSplitK;
    if (s == "summa_2d") return ir::tensor::GemmShardingKind::kSumma2D;
    if (s == "fused_ag_gemm") return ir::tensor::GemmShardingKind::kFusedAllGatherGemm;
    if (s == "fused_gemm_rs") return ir::tensor::GemmShardingKind::kFusedGemmReduceScatter;
    return ir::tensor::GemmShardingKind::kReplicated;
}

struct ScheduleOverrides {
    int block_m = 0;
    int block_n = 0;
    int block_k = 0;
    int stages = 0;
    int swizzle_bits = -1;
    int split_k = 0;
};

// Runs the complete Tensor->Affine->GPU->Vendor GEMM compilation and autotuning pipeline.
std::string compile_gemm_pipeline_json(int64_t m, int64_t n, int64_t k,
                                       const char* dtype_str, const char* target_str,
                                       const char* epilogue_str, const char* sharding_str,
                                       int world_size, bool run_autotune,
                                       ScheduleOverrides overrides = {}) {
    auto target = backends::resolve_target_info(target_str ? target_str : "h100");
    ir::tensor::GemmSpec spec;
    spec.m = m;
    spec.n = n;
    spec.k = k;
    spec.input_dtype = parse_scalar(dtype_str);
    spec.accum_dtype = ir::ScalarType::kFP32;
    spec.output_dtype = ir::Type{spec.input_dtype, 1}.is_fp8() ? ir::ScalarType::kFP16 : spec.input_dtype;
    spec.epilogue = parse_epilogue(epilogue_str);
    spec.sharding = parse_sharding(sharding_str);
    spec.world_size = static_cast<uint32_t>(world_size > 0 ? world_size : 1);
    if (overrides.split_k > 0) spec.split_k = static_cast<uint32_t>(overrides.split_k);

    // Optional autotuning selects the best tile, pipeline depth, and split-K configuration.
    auto sched_tree = compiler::scheduling::generate_initial_gemm_schedule(spec, target);
    if (overrides.block_m > 0) compiler::scheduling::apply_split(sched_tree, "m", overrides.block_m);
    if (overrides.block_n > 0) compiler::scheduling::apply_split(sched_tree, "n", overrides.block_n);
    if (overrides.block_k > 0) compiler::scheduling::apply_split(sched_tree, "k", overrides.block_k);
    if (overrides.stages > 0) compiler::scheduling::apply_pipeline(sched_tree, static_cast<uint32_t>(overrides.stages));
    if (overrides.swizzle_bits >= 0) {
        compiler::scheduling::apply_swizzle(sched_tree, static_cast<uint32_t>(overrides.swizzle_bits));
    }
    if (overrides.split_k > 0) {
        compiler::scheduling::apply_split_k(sched_tree, static_cast<uint32_t>(overrides.split_k));
    }
    autotuning::TuningConfig chosen_cfg;
    chosen_cfg.block_tile_m = sched_tree.schedule().block_m;
    chosen_cfg.block_tile_n = sched_tree.schedule().block_n;
    chosen_cfg.block_tile_k = sched_tree.schedule().block_k;
    chosen_cfg.num_warps = sched_tree.schedule().num_warps;
    chosen_cfg.pipeline_stages = sched_tree.schedule().pipeline_stages;
    chosen_cfg.swizzle_bits = sched_tree.schedule().swizzle_bits;
    chosen_cfg.cluster_m = sched_tree.schedule().cluster_m;
    chosen_cfg.cluster_n = sched_tree.schedule().cluster_n;
    chosen_cfg.split_k = sched_tree.schedule().split_k;
    chosen_cfg.warp_specialized = sched_tree.schedule().warp_specialized;
    chosen_cfg.use_tmem = sched_tree.schedule().use_tmem;
    chosen_cfg.use_lds_direct_load = sched_tree.schedule().use_lds_direct_load;
    chosen_cfg.xcd_swizzle = sched_tree.schedule().xcd_swizzle;

    autotuning::AnalyticalRooflineModel model(target, spec);
    if (run_autotune) {
        auto space = autotuning::SearchSpace::generate_for_gemm(spec, target);
        auto res = autotuning::run_grid_search(spec, target, space, model);
        if (res.evaluated_count > 0) {
            chosen_cfg = res.best_config;
            sched_tree.mutable_schedule() = chosen_cfg.to_schedule(spec, target);
        }
    }

    auto breakdown = model.evaluate_gemm(spec, chosen_cfg, target);
    auto counters = autotuning::collect_hardware_counters(spec, chosen_cfg, target);
    auto dist_plan = runtime::distributed::plan_distributed_gemm(spec, target);

    // Construct Tensor IR and run the full middle-end + vendor lowering + codegen pipeline.
    ir::IRContext ir_ctx;
    ir::Region region;
    ir::IRBuilder builder(ir_ctx);
    builder.set_insertion_region(&region);
    auto* a_val = ir_ctx.create_tensor_value(spec.input_dtype, {m, k}, "A");
    auto* b_val = ir_ctx.create_tensor_value(spec.input_dtype, {k, n}, "B");
    auto* d_val = ir_ctx.create_tensor_value(spec.output_dtype, {m, n}, "D");
    builder.create<ir::tensor::MatmulOp>(a_val, b_val, d_val, spec);

    compiler::optimization::CompileContext cctx;
    cctx.ir_ctx = &ir_ctx;
    cctx.target = target;
    cctx.gemm_spec = spec;
    cctx.schedule_tree = sched_tree;

    auto pm = compiler::optimization::build_gemm_pass_pipeline();
    pm.run(region, cctx);

    auto backend = backends::BackendRegistry::instance().create(target.vendor);
    backend->lower_to_target_ir(region, target);
    std::string ir_dump = ir::region_to_string(region);
    std::string source = backend->generate_source(region, target);
    auto binary = backend->compile_to_binary(source, target);
    auto loaded = runtime::load_binary_module(binary);
    const auto& klib = generated::KernelLibrary::instance();
    const std::string target_key = backends::canonical_target_key(target.arch);
    const auto* matched_lib_kernel = klib.select_best(
        target_key, ir::Type::scalar_name(spec.input_dtype), "tn",
        ir::tensor::epilogue_name(spec.epilogue), ir::tensor::sharding_name(spec.sharding), m, n, k);

    std::ostringstream js;
    js << "{"
       << "\"device\":\"" << json_escape(target.device_name) << "\","
       << "\"arch\":\"" << json_escape(target.arch_name) << "\","
       << "\"vendor\":\"" << (target.vendor == backends::Vendor::kNVIDIA ? "nvidia" : "amd") << "\","
       << "\"m\":" << m << ",\"n\":" << n << ",\"k\":" << k << ","
       << "\"dtype\":\"" << ir::Type::scalar_name(spec.input_dtype) << "\","
       << "\"epilogue\":\"" << ir::tensor::epilogue_name(spec.epilogue) << "\","
       << "\"sharding\":\"" << ir::tensor::sharding_name(spec.sharding) << "\","
       << "\"world_size\":" << spec.world_size << ","
       << "\"block_m\":" << chosen_cfg.block_tile_m << ","
       << "\"block_n\":" << chosen_cfg.block_tile_n << ","
       << "\"block_k\":" << chosen_cfg.block_tile_k << ","
       << "\"stages\":" << chosen_cfg.pipeline_stages << ","
       << "\"split_k\":" << chosen_cfg.split_k << ","
       << "\"total_us\":" << breakdown.total_us << ","
       << "\"compute_us\":" << breakdown.compute_us << ","
       << "\"memory_us\":" << breakdown.memory_us << ","
       << "\"comm_us\":" << breakdown.comm_us << ","
       << "\"achieved_tflops\":" << breakdown.achieved_tflops << ","
       << "\"arithmetic_intensity\":" << breakdown.arithmetic_intensity << ","
       << "\"tensor_core_util_pct\":" << counters.tensor_core_util_pct << ","
       << "\"bank_conflicts\":" << cctx.bank_conflicts.swizzled_conflict_ways << ","
       << "\"shared_mem_bytes\":" << cctx.footprint.shared_mem_bytes << ","
       << "\"tmem_bytes\":" << cctx.footprint.tmem_bytes << ","
       << "\"collective_op\":\"" << dist_plan.collective_op << "\","
       << "\"local_m\":" << dist_plan.local_m << ","
       << "\"local_n\":" << dist_plan.local_n << ","
       << "\"local_k\":" << dist_plan.local_k << ","
       << "\"binary_bytes\":" << binary.size() << ","
       << "\"module_loaded\":" << (loaded.loaded ? "true" : "false") << ","
       << "\"library_total_kernels\":" << klib.total_kernels() << ","
       << "\"matched_library_kernel\":\"" << (matched_lib_kernel ? matched_lib_kernel->name : "") << "\","
       << "\"ir\":\"" << json_escape(ir_dump) << "\","
       << "\"source\":\"" << json_escape(source) << "\""
       << "}";
    return js.str();
}

char* dup_cstr(const std::string& s) {
    char* ptr = static_cast<char*>(std::malloc(s.size() + 1));
    if (ptr) std::memcpy(ptr, s.c_str(), s.size() + 1);
    return ptr;
}

} // namespace

// Initializes the frontend-to-C++ bridge module.
void register_pybind_module() {}

} // namespace atlas::frontend

extern "C" {

// C ABI entry point allowing Python ctypes to invoke the full C++ GEMM compiler pipeline.
char* atlas_compile_gemm_json(int64_t m, int64_t n, int64_t k,
                              const char* dtype, const char* target,
                              const char* epilogue, const char* sharding,
                              int world_size, int run_autotune) {
    try {
        std::string res = atlas::frontend::compile_gemm_pipeline_json(
            m, n, k, dtype, target, epilogue, sharding, world_size, run_autotune != 0);
        return atlas::frontend::dup_cstr(res);
    } catch (const std::exception& ex) {
        std::string err = std::string("{\"error\":\"") + ex.what() + "\"}";
        return atlas::frontend::dup_cstr(err);
    }
}

// Extended C ABI entry point forwarding explicit Python Schedule overrides (0 / -1 = auto).
char* atlas_compile_gemm_with_schedule_json(int64_t m, int64_t n, int64_t k,
                                            const char* dtype, const char* target,
                                            const char* epilogue, const char* sharding,
                                            int world_size, int run_autotune,
                                            int block_m, int block_n, int block_k,
                                            int stages, int swizzle_bits, int split_k) {
    try {
        atlas::frontend::ScheduleOverrides ov{block_m, block_n, block_k, stages, swizzle_bits, split_k};
        std::string res = atlas::frontend::compile_gemm_pipeline_json(
            m, n, k, dtype, target, epilogue, sharding, world_size, run_autotune != 0, ov);
        return atlas::frontend::dup_cstr(res);
    } catch (const std::exception& ex) {
        std::string err = std::string("{\"error\":\"") + ex.what() + "\"}";
        return atlas::frontend::dup_cstr(err);
    }
}

void atlas_free_string(char* ptr) {
    std::free(ptr);
}

} // extern "C"
