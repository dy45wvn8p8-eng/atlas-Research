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
        const bool is_fp8 = ir::Type{tc->in_dtype(), 1}.is_fp8();
        const char* kind = is_fp8 ? "kind::f8f6f4" : "kind::f16";
        oss << "asm volatile(\n"
            << "    \"tcgen05.mma.cta_group::" << tc->cta_group() << "." << kind << " "
            << "[%0], %1, %2, %3, %4;\\n\"\n"
            << "    :: \"r\"(tmem_acc_addr), \"l\"(desc_a), \"l\"(desc_b), "
            << "\"r\"(idesc), \"r\"(scale_d));\n";
        oss << "asm volatile(\"tcgen05.commit.cta_group::" << tc->cta_group()
            << ".mbarrier::arrive::one.b64 [%0];\\n\" :: \"r\"(mma_mbar_smem));";
        return oss.str();
    }
    if (auto* wg = dynamic_cast<const ir::nvidia::WGMMAOp*>(&mma_op)) {
        // Hopper H100/H200 warpgroup asynchronous MMA from swizzled SMEM descriptors.
        const char* dt = ptx_mma_dtype(wg->in_dtype());
        oss << "asm volatile(\"wgmma.fence.sync.aligned;\\n\" ::: \"memory\");\n";
        oss << "asm volatile(\n"
            << "    \"wgmma.mma_async.sync.aligned.m" << wg->m() << "n" << wg->n() << "k" << wg->k()
            << ".f32." << dt << "." << dt << " \"\n"
            << "    \"{%0, %1, %2, %3}, %4, %5, 1, 1, 1, 0, 0;\\n\"\n"
            << "    : \"+f\"(acc[0]), \"+f\"(acc[1]), \"+f\"(acc[2]), \"+f\"(acc[3])\n"
            << "    : \"l\"(desc_a), \"l\"(desc_b));\n";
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
