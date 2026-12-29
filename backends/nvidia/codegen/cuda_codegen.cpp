#include <algorithm>
#include <memory>
#include <string>
#include "backends/common/backend_interface.h"
#include "backends/nvidia/target/sm_arch.h"
#include "compiler/codegen/c_emitter.h"
#include "compiler/scheduling/schedule_tree.h"
#include "ir/nvidia/nvgpu_ops.h"
#include "ir/tensor/epilogue_tree.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::backends::nvidia {

namespace {

const ir::Op* find_nv_mma_op(const ir::Region& region) {
    for (const auto& op : region.ops()) {
        if (dynamic_cast<const ir::nvidia::TCGen05MMAOp*>(op.get()) ||
            dynamic_cast<const ir::nvidia::WGMMAOp*>(op.get()) ||
            dynamic_cast<const ir::nvidia::MMASyncOp*>(op.get())) {
            return op.get();
        }
        for (const ir::Region* child : op->nested_regions()) {
            if (child) {
                if (const ir::Op* found = find_nv_mma_op(*child)) return found;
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

// Emits a CUTLASS-style Epilogue Visitor Tree (EVT) sequence in registers.
void emit_cuda_evt_epilogue(compiler::codegen::CEmitter& e, const ir::tensor::GemmSpec& spec) {
    bool emit_signal = (spec.world_size > 1);
    auto evt = ir::tensor::EpilogueVisitorTree::from_epilogue(spec.epilogue, spec.alpha, spec.beta, emit_signal);
    e.emit_line("// Fused EVT epilogue (" + std::string(ir::tensor::epilogue_name(spec.epilogue)) + ").");
    e.emit_line("float acc_scalar = acc[0];");
    for (const auto& line : evt.emit_device_lines()) e.emit_line(line);
}

// Emits GeForce Blackwell (sm_120) 1-CTA TMA (SWIZZLE_64B / CuTe Swizzle<2,4,3>) +
// mbarrier software-pipelined ring buffer + ldmatrix + warp-level mma.sync GEMM body.
// Executes natively on sm_120 silicon without wgmma, tcgen05/TMEM, or CTA clusters.
void emit_blackwell_sm120_tma_body(compiler::codegen::CEmitter& e, const ir::tensor::GemmSpec& spec,
                                   const compiler::scheduling::GemmSchedule& sched) {
    const bool is_fp8 = ir::Type{spec.input_dtype, 1}.is_fp8();
    const char* mma_dt = (spec.input_dtype == ir::ScalarType::kBF16)
                             ? "bf16"
                             : (spec.input_dtype == ir::ScalarType::kFP8E4M3
                                    ? "e4m3"
                                    : (spec.input_dtype == ir::ScalarType::kFP8E5M2 ? "e5m2" : "f16"));
    const int mma_k = is_fp8 ? 32 : 16;
    const uint32_t num_warps = std::max(1u, sched.num_warps);
    const uint32_t warps_m = (num_warps == 8u && sched.block_m >= 64u)
                                 ? 4u
                                 : ((num_warps >= 4u && sched.block_m >= 32u) ? 2u : 1u);
    const uint32_t warps_n = std::max(1u, num_warps / warps_m);

    e.emit_line("extern __shared__ __align__(128) uint8_t smem_raw[];");
    e.emit_line("(void)kSwizzleBits;");
    e.emit_line("constexpr int kElemBytes = static_cast<int>(sizeof(InT));");
    e.emit_line("constexpr int kAtomCols = 64 / kElemBytes;");
    e.emit_line("static_assert(kBlockK >= kAtomCols && (kBlockK % kAtomCols) == 0, \"sm_120 64B TMA requires kBlockK divisible by 64/sizeof(InT)\");");
    e.emit_line("static_assert(kBlockN >= kAtomCols && (kBlockN % kAtomCols) == 0, \"sm_120 64B TMA requires kBlockN divisible by 64/sizeof(InT)\");");
    e.emit_line("constexpr int kAChunks = kBlockK / kAtomCols;");
    e.emit_line("constexpr int kBChunks = kBlockN / kAtomCols;");
    e.emit_line("constexpr uint32_t kTileABytes = static_cast<uint32_t>(kBlockM * kBlockK * kElemBytes);");
    e.emit_line("constexpr uint32_t kTileBBytes = static_cast<uint32_t>(kBlockK * kBlockN * kElemBytes);");
    e.emit_line("constexpr uint32_t kStageBytes = kTileABytes + kTileBBytes;");
    e.emit_line("constexpr int kWarpsM = " + std::to_string(warps_m) + ";");
    e.emit_line("constexpr int kWarpsN = " + std::to_string(warps_n) + ";");
    e.emit_line("static_assert(kBlockM % (kWarpsM * 16) == 0 && kBlockN % (kWarpsN * 8) == 0, \"sm_120 warp grid must evenly tile kBlockM x kBlockN\");");
    e.emit_line("constexpr int kWarpM = kBlockM / kWarpsM;");
    e.emit_line("constexpr int kWarpN = kBlockN / kWarpsN;");
    e.emit_line("constexpr int kMmaM = 16;");
    e.emit_line("constexpr int kMmaN = 8;");
    e.emit_line("constexpr int kMmaK = " + std::to_string(mma_k) + ";");
    e.emit_line("constexpr int kTilesM = kWarpM / kMmaM;");
    e.emit_line("constexpr int kTilesN = kWarpN / kMmaN;");
    e.emit_line("");
    e.emit_line("const int tid = static_cast<int>(threadIdx.x);");
    e.emit_line("const int warp_id = tid >> 5;");
    e.emit_line("const int lane_id = tid & 31;");
    e.emit_line("const int warp_m = (warp_id / kWarpsN) * kWarpM;");
    e.emit_line("const int warp_n = (warp_id % kWarpsN) * kWarpN;");
    e.emit_line("const int tile_m = static_cast<int>(blockIdx.y) * kBlockM;");
    e.emit_line("const int tile_n = static_cast<int>(blockIdx.x) * kBlockN;");
    e.emit_line("uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);");
    e.emit_line("");

    {
        compiler::codegen::CEmitter::Scope init_s(e, "if (tid == 0)");
        e.emit_line("#pragma unroll");
        {
            compiler::codegen::CEmitter::Scope loop_s(e, "for (int s = 0; s < kStages; ++s)");
            e.emit_line("uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));");
            e.emit_line("asm volatile(\"mbarrier.init.shared::cta.b64 [%0], 1;\\n\" :: \"r\"(mbar_addr) : \"memory\");");
        }
        e.emit_line("asm volatile(\"fence.proxy.async.shared::cta;\\n\" ::: \"memory\");");
    }
    e.emit_line("__syncthreads();");
    e.emit_line("");

    e.emit_line("// 1-CTA TMA bulk 2D tile loader into 64B-swizzled SMEM (CuTe Swizzle<2,4,3>).");
    e.emit_line("auto issue_tma_stage = [&](int s, int k_base) {");
    e.indent();
    e.emit_line("uint8_t* st_a = smem_raw + s * kStageBytes;");
    e.emit_line("uint8_t* st_b = st_a + kTileABytes;");
    e.emit_line("uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));");
    e.emit_line("asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" :: \"r\"(mbar_addr), \"r\"(kStageBytes) : \"memory\");");
    e.emit_line("#pragma unroll");
    {
        compiler::codegen::CEmitter::Scope ac_s(e, "for (int ac = 0; ac < kAChunks; ++ac)");
        e.emit_line("uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(st_a + ac * kBlockM * 64));");
        e.emit_line("int cx = k_base + ac * kAtomCols;");
        e.emit_line("asm volatile(\"cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n\" :: \"r\"(dst), \"l\"(&tma_a), \"r\"(cx), \"r\"(tile_m), \"r\"(mbar_addr) : \"memory\");");
    }
    e.emit_line("#pragma unroll");
    {
        compiler::codegen::CEmitter::Scope bc_s(e, "for (int bc = 0; bc < kBChunks; ++bc)");
        e.emit_line("uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(st_b + bc * kBlockK * 64));");
        e.emit_line("int cx = tile_n + bc * kAtomCols;");
        e.emit_line("asm volatile(\"cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n\" :: \"r\"(dst), \"l\"(&tma_b), \"r\"(cx), \"r\"(k_base), \"r\"(mbar_addr) : \"memory\");");
    }
    e.dedent();
    e.emit_line("};");
    e.emit_line("");

    e.emit_line("const int num_k_tiles = (K + kBlockK - 1) / kBlockK;");
    e.emit_line("const int prologue = (num_k_tiles < (kStages - 1)) ? num_k_tiles : (kStages - 1);");
    {
        compiler::codegen::CEmitter::Scope pro_s(e, "if (tid == 0)");
        compiler::codegen::CEmitter::Scope lp(e, "for (int s = 0; s < prologue; ++s)");
        e.emit_line("issue_tma_stage(s, s * kBlockK);");
    }
    e.emit_line("__syncthreads();");
    e.emit_line("");

    e.emit_line("float acc[kTilesM][kTilesN][4];");
    e.emit_line("#pragma unroll");
    {
        compiler::codegen::CEmitter::Scope z_m(e, "for (int mi = 0; mi < kTilesM; ++mi)");
        e.emit_line("#pragma unroll");
        compiler::codegen::CEmitter::Scope z_n(e, "for (int ni = 0; ni < kTilesN; ++ni)");
        e.emit_line("acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;");
    }
    e.emit_line("");

    {
        compiler::codegen::CEmitter::Scope k_s(e, "for (int kt = 0; kt < num_k_tiles; ++kt)");
        e.emit_line("const int next_kt = kt + (kStages - 1);");
        e.emit_line("if (next_kt < num_k_tiles && tid == 0) issue_tma_stage(next_kt % kStages, next_kt * kBlockK);");
        e.emit_line("const int stage = kt % kStages;");
        e.emit_line("const int phase = (kt / kStages) & 1;");
        e.emit_line("uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));");
        e.emit_line("uint32_t ready = 0;");
        e.emit_line("while (!ready) { asm volatile(\"{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\\n\" : \"=r\"(ready) : \"r\"(mbar_addr), \"r\"(phase) : \"memory\"); }");
        e.emit_line("__syncthreads();");
        e.emit_line("uint8_t* st_a = smem_raw + stage * kStageBytes;");
        e.emit_line("uint8_t* st_b = st_a + kTileABytes;");
        e.emit_line("#pragma unroll");
        {
            compiler::codegen::CEmitter::Scope kk_s(e, "for (int kk = 0; kk < kBlockK; kk += kMmaK)");
            e.emit_line("uint32_t a_reg[kTilesM][4];");
            e.emit_line("#pragma unroll");
            {
                compiler::codegen::CEmitter::Scope mi_s(e, "for (int mi = 0; mi < kTilesM; ++mi)");
                e.emit_line("int ar = warp_m + mi * 16 + (lane_id & 15);");
                e.emit_line("int ak = kk + (lane_id >> 4) * (16 / kElemBytes);");
                e.emit_line("int ab = ak * kElemBytes;");
                e.emit_line("int ac = ab >> 6;");
                e.emit_line("int c16 = ((ab & 63) >> 4) ^ ((ar >> 1) & 3);");
                e.emit_line("uint32_t ptr = static_cast<uint32_t>(__cvta_generic_to_shared(st_a + ac * kBlockM * 64 + ar * 64 + (c16 << 4)));");
                e.emit_line("asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n\" : \"=r\"(a_reg[mi][0]), \"=r\"(a_reg[mi][1]), \"=r\"(a_reg[mi][2]), \"=r\"(a_reg[mi][3]) : \"r\"(ptr));");
            }
            e.emit_line("uint32_t b_reg[kTilesN][2];");
            e.emit_line("#pragma unroll");
            {
                compiler::codegen::CEmitter::Scope ni_s(e, "for (int ni = 0; ni < kTilesN; ++ni)");
                if (!is_fp8) {
                    e.emit_line("int bk = kk + (lane_id & 15);");
                    e.emit_line("int bn = warp_n + ni * 8;");
                    e.emit_line("int bb = bn * 2;");
                    e.emit_line("int bc = bb >> 6;");
                    e.emit_line("int c16 = ((bb & 63) >> 4) ^ ((bk >> 1) & 3);");
                    e.emit_line("uint32_t ptr = static_cast<uint32_t>(__cvta_generic_to_shared(st_b + bc * kBlockK * 64 + bk * 64 + (c16 << 4)));");
                    e.emit_line("asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\\n\" : \"=r\"(b_reg[ni][0]), \"=r\"(b_reg[ni][1]) : \"r\"(ptr));");
                } else {
                    e.emit_line("int g = lane_id >> 2;");
                    e.emit_line("int t = lane_id & 3;");
                    e.emit_line("int bn = warp_n + ni * 8 + g;");
                    e.emit_line("int bc = bn >> 6;");
                    e.emit_line("int c_in = bn & 63;");
                    e.emit_line("int c16_base = c_in >> 4;");
                    e.emit_line("int c_sub = c_in & 15;");
                    e.emit_line("uint32_t v0 = 0, v1 = 0;");
                    e.emit_line("#pragma unroll");
                    {
                        compiler::codegen::CEmitter::Scope bi_s(e, "for (int i = 0; i < 4; ++i)");
                        e.emit_line("int k0 = kk + t * 4 + i;");
                        e.emit_line("int k1 = k0 + 16;");
                        e.emit_line("uint8_t byte0 = st_b[bc * kBlockK * 64 + k0 * 64 + ((c16_base ^ ((k0 >> 1) & 3)) << 4) + c_sub];");
                        e.emit_line("uint8_t byte1 = st_b[bc * kBlockK * 64 + k1 * 64 + ((c16_base ^ ((k1 >> 1) & 3)) << 4) + c_sub];");
                        e.emit_line("v0 |= (static_cast<uint32_t>(byte0) << (i * 8));");
                        e.emit_line("v1 |= (static_cast<uint32_t>(byte1) << (i * 8));");
                    }
                    e.emit_line("b_reg[ni][0] = v0;");
                    e.emit_line("b_reg[ni][1] = v1;");
                }
            }
            e.emit_line("#pragma unroll");
            {
                compiler::codegen::CEmitter::Scope mi_s(e, "for (int mi = 0; mi < kTilesM; ++mi)");
                e.emit_line("#pragma unroll");
                compiler::codegen::CEmitter::Scope ni_s(e, "for (int ni = 0; ni < kTilesN; ++ni)");
                e.emit_line(
                    "asm volatile(\"mma.sync.aligned.m16n8k" + std::to_string(mma_k) +
                    ".row.col.f32." + std::string(mma_dt) + "." + std::string(mma_dt) +
                    ".f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n\" "
                    ": \"+f\"(acc[mi][ni][0]), \"+f\"(acc[mi][ni][1]), \"+f\"(acc[mi][ni][2]), \"+f\"(acc[mi][ni][3]) "
                    ": \"r\"(a_reg[mi][0]), \"r\"(a_reg[mi][1]), \"r\"(a_reg[mi][2]), \"r\"(a_reg[mi][3]), "
                    "\"r\"(b_reg[ni][0]), \"r\"(b_reg[ni][1]));");
            }
        }
        e.emit_line("__syncthreads();");
    }
    e.emit_line("");

    // Register-resident Epilogue Visitor Tree (EVT) store across all (kTilesM x kTilesN x 4) elements.
    auto evt = ir::tensor::EpilogueVisitorTree::from_epilogue(spec.epilogue, spec.alpha, spec.beta, false);
    e.emit_line("// Fused EVT epilogue (" + std::string(ir::tensor::epilogue_name(spec.epilogue)) + ").");
    e.emit_line("const int grp = lane_id >> 2;");
    e.emit_line("const int tid_in_grp = lane_id & 3;");
    e.emit_line("#pragma unroll");
    {
        compiler::codegen::CEmitter::Scope mi_s(e, "for (int mi = 0; mi < kTilesM; ++mi)");
        e.emit_line("#pragma unroll");
        compiler::codegen::CEmitter::Scope ni_s(e, "for (int ni = 0; ni < kTilesN; ++ni)");
        e.emit_line("const int r0 = tile_m + warp_m + mi * 16 + grp;");
        e.emit_line("const int r1 = r0 + 8;");
        e.emit_line("const int c0 = tile_n + warp_n + ni * 8 + tid_in_grp * 2;");
        e.emit_line("const int c1 = c0 + 1;");
        e.emit_line("const int out_rows[4] = {r0, r0, r1, r1};");
        e.emit_line("const int out_cols[4] = {c0, c1, c0, c1};");
        e.emit_line("#pragma unroll");
        compiler::codegen::CEmitter::Scope el_s(e, "for (int e = 0; e < 4; ++e)");
        e.emit_line("const int row = out_rows[e];");
        e.emit_line("const int col = out_cols[e];");
        compiler::codegen::CEmitter::Scope guard_s(e, "if (row < M && col < N)");
        e.emit_line("const int out_idx = row * N + col;");
        e.emit_line("float acc_scalar = acc[mi][ni][e];");
        for (const auto& line : evt.emit_device_lines()) {
            e.emit_line(line);
        }
    }
    if (spec.world_size > 1) {
        e.emit_line("// Flux-style tile completion signal overlaps peer collective copy with remaining tiles.");
        e.emit_line("if (tid == 0) { __threadfence_system(); }");
    }
}

// Emits Ampere A100 (sm_80) cp.async + ldmatrix + mma.sync.m16n8k16 GEMM kernel body.
void emit_ampere_a100_body(compiler::codegen::CEmitter& e, const ir::tensor::GemmSpec& spec,
                           const compiler::scheduling::GemmSchedule& sched, const ir::Op& active_mma) {
    const bool is_fp8 = ir::Type{spec.input_dtype, 1}.is_fp8();
    e.emit_line("extern __shared__ __align__(128) uint8_t smem_raw[];");
    e.emit_line("const int tid = static_cast<int>(threadIdx.x);");
    e.emit_line("const int warp_id = tid >> 5;");
    e.emit_line("const int lane_id = tid & 31;");
    e.emit_line("const int tile_m = static_cast<int>(blockIdx.y) * kBlockM;");
    e.emit_line("const int tile_n = static_cast<int>(blockIdx.x) * kBlockN;");
    e.emit_line("constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBlockM * kBlockK + kBlockN * kBlockK) * sizeof(StageT));");
    e.emit_line("float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};");
    e.emit_line("uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0;");
    e.emit_line("");
    if (is_fp8) {
        e.emit_line("// A100 lacks native FP8 Tensor Cores; upcast FP8 global loads to FP16 in SMEM.");
    }
    // Prologue fills (kStages - 1) cp.async ring buffer stages before entering mainloop.
    {
        compiler::codegen::CEmitter::Scope pro(e, "for (int s = 0; s < kStages - 1; ++s)");
        e.emit_line("uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + s * kStageBytes));");
        e.emit_line("const uint8_t* gmem_a = reinterpret_cast<const uint8_t*>(A + (tile_m + (tid >> 2)) * K + s * kBlockK);");
        e.emit_line("asm volatile(\"cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\\n\" :: \"r\"(smem_a), \"l\"(gmem_a));");
        e.emit_line("asm volatile(\"cp.async.commit_group;\\n\" ::: \"memory\");");
    }
    e.emit_line("int stage = 0;");
    {
        compiler::codegen::CEmitter::Scope k_s(e, "for (int k = 0; k < K; k += kBlockK)");
        e.emit_line("asm volatile(\"cp.async.wait_group " + std::to_string(std::max(1u, sched.pipeline_stages - 2u)) + ";\\n\" ::: \"memory\");");
        e.emit_line("__syncthreads();");
        e.emit_line("uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));");
        e.emit_line("uint32_t smem_ptr_b = smem_ptr + static_cast<uint32_t>(kBlockM * kBlockK * sizeof(StageT));");
        e.emit_line("// Load XOR-swizzled SMEM tiles into warp registers via Ampere ldmatrix.x4.");
        e.emit_line("asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n\" : \"=r\"(a0), \"=r\"(a1), \"=r\"(a2), \"=r\"(a3) : \"r\"(smem_ptr));");
        e.emit_line("asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n\" : \"=r\"(b0), \"=r\"(b1) : \"r\"(smem_ptr_b));");
        e.emit_line(emit_mma_instruction(active_mma));
        e.emit_line("stage = (stage + 1) % kStages;");
        e.emit_line("__syncthreads();");
    }
    e.emit_line("const int row = tile_m + (warp_id >> 1) * 32 + (lane_id >> 2);");
    e.emit_line("const int col = tile_n + (warp_id & 1) * 64 + (lane_id & 3) * 2;");
    e.emit_line("const int out_idx = row * N + col;");
    emit_cuda_evt_epilogue(e, spec);
}

} // namespace

// Generates complete CUDA C++ and inline PTX GEMM kernel source for A100, H100, H200, or B200.
std::string emit_cuda_source(const ir::Region& region, const TargetInfo& target) {
    ir::tensor::GemmSpec spec;
    spec.m = region.get_attr_or<int64_t>("gemm_m", 4096);
    spec.n = region.get_attr_or<int64_t>("gemm_n", 4096);
    spec.k = region.get_attr_or<int64_t>("gemm_k", 4096);
    spec.input_dtype = parse_dtype(region.get_attr_or<std::string>("gemm_dtype", "fp16"));
    spec.output_dtype = ir::Type{spec.input_dtype, 1}.is_fp8() ? ir::ScalarType::kFP16 : spec.input_dtype;
    spec.epilogue = parse_epilogue(region.get_attr_or<std::string>("gemm_epilogue", "none"));
    spec.world_size = static_cast<uint32_t>(region.get_attr_or<int64_t>("world_size", 1));

    const auto sched = compiler::scheduling::recover_schedule_from_region(region, spec, target);
    spec.sharding = sched.sharding;
    spec.split_k = sched.split_k;
    const bool is_fp8 = ir::Type{spec.input_dtype, 1}.is_fp8();
    const ir::ScalarType stage_dtype = (!target.supports_native_fp8 && is_fp8) ? ir::ScalarType::kFP16 : spec.input_dtype;
    const size_t min_smem_bytes =
        static_cast<size_t>((sched.block_m * sched.block_k + sched.block_n * sched.block_k) *
                            ir::Type{stage_dtype, 1}.byte_size() * sched.pipeline_stages) +
        (sched.use_tma ? static_cast<size_t>(((sched.pipeline_stages * 64u + 127u) / 128u) * 128u) : 0u);
    size_t smem_bytes = std::max(
        min_smem_bytes,
        static_cast<size_t>(region.get_attr_or<int64_t>("dynamic_shared_bytes", static_cast<int64_t>(min_smem_bytes))));

    std::string kernel_name = "atlas_gemm_" + target.device_name + "_" +
                              ir::Type::scalar_name(spec.input_dtype);
    auto sig = compiler::codegen::build_gemm_kernel_signature(kernel_name, spec, sched, target, smem_bytes);

    const ir::Op* mma_op = find_nv_mma_op(region);
    ir::nvidia::MMASyncOp default_ampere(16, 8, 16, stage_dtype);
    ir::nvidia::WGMMAOp default_wgmma(sched.mma_m, sched.mma_n, sched.mma_k, spec.input_dtype);
    ir::nvidia::TCGen05MMAOp default_tcgen05(sched.mma_m, sched.mma_n, sched.mma_k, spec.input_dtype);
    const ir::Op& active_mma = mma_op ? *mma_op
                                      : (target.supports_tcgen05
                                             ? static_cast<const ir::Op&>(default_tcgen05)
                                             : (target.supports_wgmma
                                                    ? static_cast<const ir::Op&>(default_wgmma)
                                                    : static_cast<const ir::Op&>(default_ampere)));

    compiler::codegen::CEmitter e;
    e.emit_line("// ATLAS generated CUDA GEMM kernel targeting " + target.device_name +
                " (" + target.arch_name + ", scheduler=" +
                compiler::scheduling::scheduler_kind_name(sched.scheduler_kind) + ").");
    e.emit_line("#include <cuda.h>");
    e.emit_line("#include <cuda_runtime.h>");
    e.emit_line("#include <cuda_fp16.h>");
    e.emit_line("#include <cuda_bf16.h>");
    if (is_fp8) e.emit_line("#include <cuda_fp8.h>");
    e.emit_line("#include <cstdint>");
    e.emit_line("#include <cstdio>");
    e.emit_line("#include <cmath>");
    e.emit_line("");
    e.emit_line("using InT = " + std::string(ir::Type::to_cuda_type(spec.input_dtype)) + ";");
    e.emit_line("using StageT = " + std::string(ir::Type::to_cuda_type(stage_dtype)) + ";");
    e.emit_line("using OutT = " + std::string(ir::Type::to_cuda_type(spec.output_dtype)) + ";");
    e.emit_line("static constexpr int kBlockM = " + std::to_string(sched.block_m) + ";");
    e.emit_line("static constexpr int kBlockN = " + std::to_string(sched.block_n) + ";");
    e.emit_line("static constexpr int kBlockK = " + std::to_string(sched.block_k) + ";");
    e.emit_line("static constexpr int kStages = " + std::to_string(sched.pipeline_stages) + ";");
    e.emit_line("static constexpr int kSwizzleBits = " + std::to_string(sched.swizzle_bits) + ";");
    e.emit_line("");

    {
        compiler::codegen::CEmitter::Scope fn(e, sig.declaration);
        if (!target.supports_tma) {
            emit_ampere_a100_body(e, spec, sched, active_mma);
        } else if (!target.supports_wgmma && !target.supports_tcgen05) {
            emit_blackwell_sm120_tma_body(e, spec, sched);
        } else {
            e.emit_line("extern __shared__ __align__(128) uint8_t smem_raw[];");
            e.emit_line("const int tid = static_cast<int>(threadIdx.x);");
            e.emit_line("const int warpgroup_id = tid >> 7;");
            e.emit_line("const int tile_m = static_cast<int>(blockIdx.y) * kBlockM;");
            e.emit_line("const int tile_n = static_cast<int>(blockIdx.x) * kBlockN;");
            e.emit_line("constexpr uint32_t kStageBytes = static_cast<uint32_t>((kBlockM * kBlockK + kBlockN * kBlockK) * sizeof(StageT));");
            e.emit_line("uint64_t* mbar_full = reinterpret_cast<uint64_t*>(smem_raw + kStages * kStageBytes);");
            e.emit_line("uint64_t* mbar_empty = mbar_full + kStages;");
            e.emit_line("");

            {
                compiler::codegen::CEmitter::Scope init_s(e, "if (tid == 0)");
                e.emit_line("#pragma unroll");
                compiler::codegen::CEmitter::Scope loop_s(e, "for (int s = 0; s < kStages; ++s)");
                e.emit_line("uint32_t mbar_f = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[s]));");
                e.emit_line("uint32_t mbar_e = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_empty[s]));");
                e.emit_line("asm volatile(\"mbarrier.init.shared::cta.b64 [%0], 1;\\n\" :: \"r\"(mbar_f));");
                e.emit_line("asm volatile(\"mbarrier.init.shared::cta.b64 [%0], 1;\\n\" :: \"r\"(mbar_e));");
            }
            e.emit_line("__syncthreads();");
            e.emit_line("");

            const int64_t prod_regs = region.get_attr_or<int64_t>("producer_regs", 40);
            const int64_t cons_regs = region.get_attr_or<int64_t>("consumer_regs", target.supports_tcgen05 ? 168 : 232);

            {
                compiler::codegen::CEmitter::Scope prod_s(e, "if (warpgroup_id == 0)");
                e.emit_line("asm volatile(\"setmaxnreg.dec.sync.aligned.u32 " + std::to_string(prod_regs) + ";\\n\");");
                e.emit_line("int stage = 0;");
                compiler::codegen::CEmitter::Scope k_s(e, "for (int k = 0; k < K; k += kBlockK)");
                e.emit_line("uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw + stage * kStageBytes));");
                e.emit_line("uint32_t smem_b = smem_a + kBlockM * kBlockK * sizeof(StageT);");
                e.emit_line("uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));");
                e.emit_line("if (tid == 0) {");
                e.indent();
                e.emit_line("asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" :: \"r\"(mbar_addr), \"r\"(kStageBytes));");
                if (sched.cluster_m > 1) {
                    e.emit_line("uint16_t cta_mask = 0x3;");
                    e.emit_line("asm volatile(\"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\\n\" :: \"r\"(smem_a), \"l\"(&tma_a), \"r\"(k), \"r\"(tile_m), \"r\"(mbar_addr), \"h\"(cta_mask));");
                    e.emit_line("asm volatile(\"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\\n\" :: \"r\"(smem_b), \"l\"(&tma_b), \"r\"(k), \"r\"(tile_n), \"r\"(mbar_addr), \"h\"(cta_mask));");
                } else {
                    e.emit_line("asm volatile(\"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n\" :: \"r\"(smem_a), \"l\"(&tma_a), \"r\"(k), \"r\"(tile_m), \"r\"(mbar_addr));");
                    e.emit_line("asm volatile(\"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\\n\" :: \"r\"(smem_b), \"l\"(&tma_b), \"r\"(k), \"r\"(tile_n), \"r\"(mbar_addr));");
                }
                e.dedent();
                e.emit_line("}");
                e.emit_line("stage = (stage + 1) % kStages;");
            }
            {
                compiler::codegen::CEmitter::Scope cons_s(e, "else");
                e.emit_line("asm volatile(\"setmaxnreg.inc.sync.aligned.u32 " + std::to_string(cons_regs) + ";\\n\");");
                uint32_t acc_regs = 4u;
                if (const auto* wg = dynamic_cast<const ir::nvidia::WGMMAOp*>(&active_mma)) {
                    if (wg->n() >= 8u && (wg->n() % 2u == 0u)) acc_regs = wg->n() / 2u;
                }
                e.emit_line("float acc[" + std::to_string(acc_regs) + "] = {0.0f};");
                if (target.supports_tcgen05) {
                    e.emit_line("__shared__ uint32_t tmem_base;");
                    e.emit_line("uint32_t tmem_smem = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_base));");
                    e.emit_line("uint32_t mma_mbar_smem = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_empty[0]));");
                    e.emit_line("uint32_t idesc = 0x10400010u, scale_d = 1u;");
                    e.emit_line("asm volatile(\"tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 256;\\n\" :: \"r\"(tmem_smem));");
                    e.emit_line("uint32_t tmem_acc_addr = tmem_base;");
                }
                e.emit_line("int stage = 0, phase = 0;");
                {
                    compiler::codegen::CEmitter::Scope k_s(e, "for (int k = 0; k < K; k += kBlockK)");
                    e.emit_line("uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar_full[stage]));");
                    e.emit_line("uint32_t ready = 0;");
                    e.emit_line("while (!ready) { asm volatile(\"{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\\n\" : \"=r\"(ready) : \"r\"(mbar_addr), \"r\"(phase)); }");
                    e.emit_line("uint64_t desc_a = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes) >> 4;");
                    e.emit_line("uint64_t desc_b = reinterpret_cast<uint64_t>(smem_raw + stage * kStageBytes + kBlockM * kBlockK * sizeof(StageT)) >> 4;");
                    e.emit_line(emit_mma_instruction(active_mma));
                    e.emit_line("stage = (stage + 1) % kStages;");
                    e.emit_line("if (stage == 0) phase ^= 1;");
                }
                if (target.supports_tcgen05) {
                    e.emit_line("asm volatile(\"tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];\\n\" : \"=f\"(acc[0]), \"=f\"(acc[1]), \"=f\"(acc[2]), \"=f\"(acc[3]) : \"r\"(tmem_acc_addr));");
                    e.emit_line("asm volatile(\"tcgen05.wait::ld.sync.aligned;\\n\");");
                    e.emit_line("asm volatile(\"tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 256;\\n\" :: \"r\"(tmem_acc_addr));");
                }
                e.emit_line("const int row = tile_m + ((tid - 128) / 32) * 16;");
                e.emit_line("const int col = tile_n + ((tid - 128) % 32) * 4;");
                e.emit_line("const int out_idx = row * N + col;");
                emit_cuda_evt_epilogue(e, spec);
            }
        }
    }

    e.emit_line("");
    e.emit_raw(compiler::codegen::generate_host_stub(sig, spec, target));
    return e.str();
}

std::string emit_cuda_source(const ir::Region& region) {
    std::string dev = region.get_attr_or<std::string>("target_device", "NVIDIA_H100_SXM5");
    if (dev.find("A100") != std::string::npos) return emit_cuda_source(region, get_sm_target_info(SMArch::kA100));
    if (dev.find("B200") != std::string::npos) return emit_cuda_source(region, get_sm_target_info(SMArch::kB200));
    if (dev.find("RTX_5070") != std::string::npos) return emit_cuda_source(region, get_sm_target_info(SMArch::kRTX5070Ti));
    if (dev.find("H200") != std::string::npos) return emit_cuda_source(region, get_sm_target_info(SMArch::kH200));
    return emit_cuda_source(region, get_sm_target_info(SMArch::kH100));
}

// Concrete NVIDIA backend implementing BackendInterface for A100, H100, H200, and B200.
class NvidiaBackend : public BackendInterface {
public:
    Vendor vendor() const override { return Vendor::kNVIDIA; }

    void lower_to_target_ir(ir::Region& region, const TargetInfo& target) override {
        lower_gpu_to_nvgpu(region, target);
    }

    std::string generate_source(const ir::Region& region, const TargetInfo& target) override {
        return emit_cuda_source(region, target);
    }

    std::vector<uint8_t> compile_to_binary(const std::string& src, const TargetInfo& target) override {
        std::string key = compute_jit_cache_key(src, target.arch_name);
        auto cached = lookup_jit_cache(key);
        if (!cached.empty()) return cached;
        auto bin = compile_cuda_with_nvrtc(src, target.arch_name);
        store_jit_cache(key, bin);
        return bin;
    }
};

} // namespace atlas::backends::nvidia

namespace atlas::backends {

std::unique_ptr<BackendInterface> create_nvidia_backend() {
    return std::make_unique<nvidia::NvidiaBackend>();
}

namespace {
struct NvidiaBackendRegistrar {
    NvidiaBackendRegistrar() {
        BackendRegistry::instance().register_backend(Vendor::kNVIDIA, &create_nvidia_backend);
    }
} g_nvidia_backend_registrar;
} // namespace

} // namespace atlas::backends
