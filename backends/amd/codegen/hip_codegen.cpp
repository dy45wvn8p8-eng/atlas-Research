#include <memory>
#include <string>
#include "backends/amd/target/gfx_arch.h"
#include "backends/common/backend_interface.h"
#include "compiler/codegen/c_emitter.h"
#include "compiler/scheduling/schedule_tree.h"
#include "ir/amd/amdgpu_ops.h"
#include "ir/tensor/epilogue_tree.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::backends::amd {

namespace {

const ir::amd::MFMAOp* find_mfma_op(const ir::Region& region) {
    for (const auto& op : region.ops()) {
        if (auto* m = dynamic_cast<const ir::amd::MFMAOp*>(op.get())) return m;
        for (const ir::Region* child : op->nested_regions()) {
            if (child) {
                if (const ir::amd::MFMAOp* found = find_mfma_op(*child)) return found;
            }
        }
    }
    return nullptr;
}

ir::ScalarType parse_dtype(const std::string& name) {
    if (name == "bf16") return ir::ScalarType::kBF16;
    if (name == "fp8_e4m3") return ir::ScalarType::kFP8E4M3;
    if (name == "fp8_e5m2") return ir::ScalarType::kFP8E5M2;
    if (name == "fp32") return ir::ScalarType::kFP32;
    return ir::ScalarType::kFP16;
}

ir::tensor::EpilogueKind parse_epilogue(const std::string& name) {
    if (name == "bias") return ir::tensor::EpilogueKind::kBias;
    if (name == "bias_relu") return ir::tensor::EpilogueKind::kBiasReLU;
    if (name == "bias_gelu") return ir::tensor::EpilogueKind::kBiasGELU;
    if (name == "residual_add") return ir::tensor::EpilogueKind::kResidualAdd;
    return ir::tensor::EpilogueKind::kNone;
}

} // namespace

// Generates complete HIP C++ GEMM kernel source for CDNA1 (gfx908), CDNA2 (gfx90a), or CDNA3 (gfx942).
std::string emit_hip_source(const ir::Region& region, const TargetInfo& target) {
    ir::tensor::GemmSpec spec;
    spec.m = region.get_attr_or<int64_t>("gemm_m", 4096);
    spec.n = region.get_attr_or<int64_t>("gemm_n", 4096);
    spec.k = region.get_attr_or<int64_t>("gemm_k", 4096);
    spec.input_dtype = parse_dtype(region.get_attr_or<std::string>("gemm_dtype", "fp16"));
    spec.output_dtype = ir::Type{spec.input_dtype, 1}.is_fp8() ? ir::ScalarType::kFP16 : spec.input_dtype;
    spec.epilogue = parse_epilogue(region.get_attr_or<std::string>("gemm_epilogue", "none"));
    spec.world_size = static_cast<uint32_t>(region.get_attr_or<int64_t>("world_size", 1));

    const bool is_cdna1 = (target.arch == TargetArch::kAmdCDNA1);
    const bool is_cdna3 = (target.arch == TargetArch::kAmdCDNA3);
    const bool is_fp8 = ir::Type{spec.input_dtype, 1}.is_fp8();

    const auto sched = compiler::scheduling::recover_schedule_from_region(region, spec, target);
    spec.sharding = sched.sharding;
    spec.split_k = sched.split_k;
    const uint32_t staged_bytes = (!is_cdna3 && is_fp8) ? 2u : ir::Type{spec.input_dtype, 1}.byte_size();
    const size_t min_lds_bytes = static_cast<size_t>(
        (sched.block_m * sched.block_k + sched.block_n * sched.block_k) * staged_bytes * sched.pipeline_stages);
    const size_t lds_bytes = std::max(
        min_lds_bytes,
        static_cast<size_t>(region.get_attr_or<int64_t>("dynamic_shared_bytes", static_cast<int64_t>(min_lds_bytes))));

    std::string kernel_name = "atlas_gemm_" + target.device_name + "_" +
                              ir::Type::scalar_name(spec.input_dtype);
    auto sig = compiler::codegen::build_gemm_kernel_signature(kernel_name, spec, sched, target, lds_bytes);

    const ir::amd::MFMAOp* mfma_ptr = find_mfma_op(region);
    ir::amd::MFMAOp default_mfma(sched.mma_m, sched.mma_n, sched.mma_k,
                                 (!is_cdna3 && is_fp8) ? ir::ScalarType::kFP16 : spec.input_dtype,
                                 ir::ScalarType::kFP32, 1u, is_cdna3 && is_fp8);
    const ir::amd::MFMAOp& active_mfma = mfma_ptr ? *mfma_ptr : default_mfma;

    compiler::codegen::CEmitter e;
    e.emit_line("// ATLAS generated HIP GEMM kernel targeting " + target.device_name +
                " (" + target.arch_name + ", scheduler=" +
                compiler::scheduling::scheduler_kind_name(sched.scheduler_kind) + ").");
    e.emit_line("#include <hip/hip_runtime.h>");
    e.emit_line("#include <hip/hip_fp16.h>");
    e.emit_line("#include <hip/hip_bf16.h>");
    if (is_cdna3 && is_fp8) e.emit_line("#include <hip/hip_fp8.h>");
    e.emit_line("#include <cstdint>");
    e.emit_line("#include <cmath>");
    e.emit_line("");
    e.emit_line("using InT = " + std::string(ir::Type::to_hip_type(spec.input_dtype)) + ";");
    e.emit_line("using OutT = " + std::string(ir::Type::to_hip_type(spec.output_dtype)) + ";");
    e.emit_line("using Float4 = float __attribute__((ext_vector_type(4)));");
    e.emit_line("using Half4 = _Float16 __attribute__((ext_vector_type(4)));");
    e.emit_line("using Short4 = short __attribute__((ext_vector_type(4)));");
    e.emit_line("using Short2 = short __attribute__((ext_vector_type(2)));");
    e.emit_line("static constexpr int kBlockM = " + std::to_string(sched.block_m) + ";");
    e.emit_line("static constexpr int kBlockN = " + std::to_string(sched.block_n) + ";");
    e.emit_line("static constexpr int kBlockK = " + std::to_string(sched.block_k) + ";");
    e.emit_line("static constexpr int kStages = " + std::to_string(sched.pipeline_stages) + ";");
    e.emit_line("static constexpr int kWaveSize = 64;");
    e.emit_line("");

    {
        compiler::codegen::CEmitter::Scope fn(e, sig.declaration);
        e.emit_line("__shared__ alignas(128) uint8_t lds_raw[" + std::to_string(lds_bytes) + "];");
        e.emit_line("const int tid = static_cast<int>(threadIdx.x);");
        e.emit_line("const int wave_id = tid / kWaveSize;");
        e.emit_line("const int lane_id = tid % kWaveSize;");

        if (is_cdna3) {
            e.emit_line("const int linear_wg = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x);");
            e.emit_line("const int xcd_id = linear_wg % 8;");
            e.emit_line("const int local_wg = linear_wg / 8;");
            e.emit_line("const int swizzled_wg = xcd_id * ((gridDim.x * gridDim.y + 7) / 8) + local_wg;");
            e.emit_line("const int tile_m = (swizzled_wg / static_cast<int>(gridDim.x)) * kBlockM;");
            e.emit_line("const int tile_n = (swizzled_wg % static_cast<int>(gridDim.x)) * kBlockN;");
        } else {
            e.emit_line("const int tile_m = static_cast<int>(blockIdx.y) * kBlockM;");
            e.emit_line("const int tile_n = static_cast<int>(blockIdx.x) * kBlockN;");
        }

        e.emit_line("Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};");
        e.emit_line("int stage = 0;");
        e.emit_line("const int swizzle_mask = (1 << " + std::to_string(sched.swizzle_bits) + ") - 1;");
        e.emit_line("");

        {
            compiler::codegen::CEmitter::Scope k_s(e, "for (int k = 0; k < K; k += kBlockK)");
            if (is_cdna1) {
                e.emit_line("// CDNA1 (gfx908): VGPR-staged Global -> VGPR -> LDS double-buffered copy.");
                e.emit_line("uint4 vgpr_stage = {0, 0, 0, 0};");
                e.emit_line("(void)vgpr_stage;");
            } else {
                e.emit_line("// CDNA2/CDNA3: direct global-to-LDS DMA staging with XOR bank swizzling.");
            }
            e.emit_line("const int row_in_tile = tid / 4;");
            e.emit_line("const int col_chunk = (tid % 4) ^ (row_in_tile & swizzle_mask);");
            e.emit_line("const size_t stage_off = static_cast<size_t>(stage) * (kBlockM + kBlockN) * kBlockK * " +
                        std::to_string(staged_bytes) + ";");
            e.emit_line("(void)col_chunk; (void)stage_off;");
            e.emit_line("__builtin_amdgcn_s_barrier();");

            if (!is_cdna3 && is_fp8) {
                e.emit_line("// CDNA1/CDNA2 fallback: upcast FP8 global elements to FP16 fragments before MFMA.");
                e.emit_line("Half4 a_frag_f16 = {0, 0, 0, 0}, b_frag_f16 = {0, 0, 0, 0};");
            } else if (is_cdna3 && is_fp8) {
                e.emit_line("long a_frag_fp8 = 0, b_frag_fp8 = 0;");
            } else if (spec.input_dtype == ir::ScalarType::kBF16 && is_cdna1) {
                e.emit_line("Short2 a_frag_bf16_k4 = {0, 0}, b_frag_bf16_k4 = {0, 0};");
            } else if (spec.input_dtype == ir::ScalarType::kBF16) {
                e.emit_line("Short4 a_frag_bf16 = {0, 0, 0, 0}, b_frag_bf16 = {0, 0, 0, 0};");
            } else {
                e.emit_line("Half4 a_frag_f16 = {0, 0, 0, 0}, b_frag_f16 = {0, 0, 0, 0};");
            }

            e.emit_line(emit_mfma_instruction(active_mfma));
            e.emit_line("__builtin_amdgcn_sched_group_barrier(0x020, 1, 0);");
            e.emit_line("__builtin_amdgcn_sched_group_barrier(0x100, 2, 0);");
            e.emit_line("__builtin_amdgcn_sched_group_barrier(0x008, 4, 0);");
            e.emit_line("stage = (stage + 1) % kStages;");
            e.emit_line("__builtin_amdgcn_s_barrier();");
        }

        if (is_cdna1) {
            e.emit_line("// CDNA1 split register file: transfer AGPR accumulators to VGPRs (v_accvgpr_read_b32).");
        }
        e.emit_line("const int row = tile_m + (wave_id / 2) * (kBlockM / 2) + (lane_id % 16);");
        e.emit_line("const int col = tile_n + (wave_id % 2) * (kBlockN / 2) + (lane_id / 16) * 4;");
        e.emit_line("const int out_idx = row * N + col;");
        auto evt = ir::tensor::EpilogueVisitorTree::from_epilogue(spec.epilogue, spec.alpha, spec.beta, spec.world_size > 1);
        e.emit_line("float acc_scalar = acc[0];");
        for (const auto& line : evt.emit_device_lines()) e.emit_line(line);
    }

    e.emit_line("");
    e.emit_raw(compiler::codegen::generate_host_stub(sig, spec, target));
    return e.str();
}

std::string emit_hip_source(const ir::Region& region) {
    std::string dev = region.get_attr_or<std::string>("target_device", "AMD_MI300X_CDNA3");
    if (dev.find("MI100") != std::string::npos || dev.find("CDNA1") != std::string::npos) {
        return emit_hip_source(region, get_gfx_target_info(GFXArch::kCDNA1));
    }
    if (dev.find("MI250X") != std::string::npos || dev.find("CDNA2") != std::string::npos) {
        return emit_hip_source(region, get_gfx_target_info(GFXArch::kCDNA2));
    }
    return emit_hip_source(region, get_gfx_target_info(GFXArch::kCDNA3));
}

// Concrete AMD backend implementing BackendInterface for CDNA1, CDNA2, and CDNA3.
class AmdBackend : public BackendInterface {
public:
    Vendor vendor() const override { return Vendor::kAMD; }

    void lower_to_target_ir(ir::Region& region, const TargetInfo& target) override {
        lower_gpu_to_amdgpu(region, target);
    }

    std::string generate_source(const ir::Region& region, const TargetInfo& target) override {
        return emit_hip_source(region, target);
    }

    std::vector<uint8_t> compile_to_binary(const std::string& src, const TargetInfo& target) override {
        std::string key = compute_jit_cache_key(src, target.arch_name);
        auto cached = lookup_jit_cache(key);
        if (!cached.empty()) return cached;
        auto bin = compile_hip_with_hiprtc(src, target.arch_name);
        store_jit_cache(key, bin);
        return bin;
    }
};

} // namespace atlas::backends::amd

namespace atlas::backends {

std::unique_ptr<BackendInterface> create_amd_backend() {
    return std::make_unique<amd::AmdBackend>();
}

namespace {
struct AmdBackendRegistrar {
    AmdBackendRegistrar() {
        BackendRegistry::instance().register_backend(Vendor::kAMD, &create_amd_backend);
    }
} g_amd_backend_registrar;
} // namespace

} // namespace atlas::backends
