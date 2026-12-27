#include <sstream>
#include <string>
#include "backends/common/backend_interface.h"
#include "ir/nvidia/nvgpu_ops.h"
#include "ir/nvidia/ptx_intrinsics.h"

namespace atlas::backends::nvidia {

namespace {

// Maps IR scalar types to PTX Tensor Core operand qualifiers.
const char* ptx_mma_dtype(ir::ScalarType dtype) {
    switch (dtype) {
        case ir::ScalarType::kBF16: return "bf16";
        case ir::ScalarType::kFP8E4M3: return "e4m3";
        case ir::ScalarType::kFP8E5M2: return "e5m2";
        default: return "f16";
    }
}

} // namespace

// Formats inline PTX assembly for Hopper WGMMA, Blackwell tcgen05 UMMA, or mma.sync.
std::string emit_mma_instruction(const ir::Op& mma_op) {
    std::ostringstream oss;
    if (auto* tc = dynamic_cast<const ir::nvidia::TCGen05MMAOp*>(&mma_op)) {
        // Blackwell B200 5th-gen Tensor Core UMMA accumulating directly into TMEM.
        // PTX ISA 8.7+ requires enable-input-d (5th operand) to be a predicate register (.reg .pred).
        const bool is_fp8 = ir::Type{tc->in_dtype(), 1}.is_fp8();
        const char* kind = is_fp8 ? "kind::f8f6f4" : "kind::f16";
        oss << "asm volatile(\n"
            << "    \"{ .reg .pred p; setp.ne.u32 p, %4, 0; \"\n"
            << "    \"tcgen05.mma.cta_group::" << tc->cta_group() << "." << kind << " "
            << "[%0], %1, %2, %3, p; }\\n\"\n"
            << "    :: \"r\"(tmem_acc_addr), \"l\"(desc_a), \"l\"(desc_b), "
            << "\"r\"(idesc), \"r\"(scale_d));\n";
        oss << "asm volatile(\"tcgen05.commit.cta_group::" << tc->cta_group()
            << ".mbarrier::arrive::one.b64 [%0];\\n\" :: \"r\"(mma_mbar_smem));";
        return oss.str();
    }
    if (auto* wg = dynamic_cast<const ir::nvidia::WGMMAOp*>(&mma_op)) {
        // Hopper H100/H200 warpgroup asynchronous MMA from swizzled SMEM descriptors.
        // PTX ISA requires (64 * N) / 128 = N / 2 FP32 accumulator registers per thread,
        // and FP8 (e4m3/e5m2) omits trans-a / trans-b immediates (3 scale immediates only).
        const bool is_fp8 = ir::Type{wg->in_dtype(), 1}.is_fp8();
        const char* dt = ptx_mma_dtype(wg->in_dtype());
        const uint32_t acc_regs = (wg->n() >= 8u && (wg->n() % 2u == 0u)) ? (wg->n() / 2u) : 4u;
        oss << "asm volatile(\"wgmma.fence.sync.aligned;\\n\" ::: \"memory\");\n";
        oss << "asm volatile(\n"
            << "    \"wgmma.mma_async.sync.aligned.m" << wg->m() << "n" << wg->n() << "k" << wg->k()
            << ".f32." << dt << "." << dt << " \"\n"
            << "    \"{";
        for (uint32_t i = 0; i < acc_regs; ++i) {
            if (i > 0) oss << ",";
            oss << "%" << i;
        }
        oss << "}, %" << acc_regs << ", %" << (acc_regs + 1u)
            << (is_fp8 ? ", 1, 1, 1;\\n\"\n" : ", 1, 1, 1, 0, 0;\\n\"\n")
            << "    : ";
        for (uint32_t i = 0; i < acc_regs; ++i) {
            if (i > 0) oss << ", ";
            oss << "\"+f\"(acc[" << i << "])";
        }
        oss << "\n    : \"l\"(desc_a), \"l\"(desc_b));\n";
        oss << "asm volatile(\"wgmma.commit_group.sync.aligned;\\n\" ::: \"memory\");\n";
        oss << "asm volatile(\"wgmma.wait_group.sync.aligned 0;\\n\" ::: \"memory\");";
        return oss.str();
    }
    if (auto* sync = dynamic_cast<const ir::nvidia::MMASyncOp*>(&mma_op)) {
        const char* dt = ptx_mma_dtype(sync->dtype());
        oss << "asm volatile(\"mma.sync.aligned.m" << sync->m() << "n" << sync->n() << "k" << sync->k()
            << ".row.col.f32." << dt << "." << dt << ".f32 "
            << "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n\" "
            << ": \"+f\"(acc[0]), \"+f\"(acc[1]), \"+f\"(acc[2]), \"+f\"(acc[3]) "
            << ": \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));";
        return oss.str();
    }
    return "// Unsupported NVIDIA MMA op";
}

} // namespace atlas::backends::nvidia
