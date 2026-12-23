#include <sstream>
#include <string>
#include "backends/common/backend_interface.h"
#include "ir/amd/amdgpu_ops.h"
#include "ir/amd/rocdl_intrinsics.h"

namespace atlas::backends::amd {

// Formats AMDGCN HIP Matrix Core builtin calls for CDNA1 (gfx908), CDNA2 (gfx90a), and CDNA3 (gfx942).
std::string emit_mfma_instruction(const ir::Op& mfma_op) {
    auto* mfma = dynamic_cast<const ir::amd::MFMAOp*>(&mfma_op);
    if (!mfma) return "// Unsupported AMD MFMA op";

    std::ostringstream oss;
    if (mfma->use_cdna3_fp8()) {
        oss << "acc = " << ir::amd::rocdl_builtin_name(ir::amd::ROCDLIntrinsic::kMfmaF32_16x16x32Fp8)
            << "(a_frag_fp8, b_frag_fp8, acc, 0, 0, 0);";
        return oss.str();
    }
    if (mfma->in_dtype() == ir::ScalarType::kBF16) {
        if (mfma->k() <= 4) {
            // CDNA1 (gfx908) native k=4 BF16 MFMA intrinsic.
            oss << "acc = " << ir::amd::rocdl_builtin_name(ir::amd::ROCDLIntrinsic::kMfmaF32_16x16x4BF16)
                << "(a_frag_bf16_k4, b_frag_bf16_k4, acc, 0, 0, 0);";
        } else if (mfma->k() >= 16) {
            oss << "acc = " << ir::amd::rocdl_builtin_name(ir::amd::ROCDLIntrinsic::kMfmaF32_16x16x16BF16_1K)
                << "(a_frag_bf16, b_frag_bf16, acc, 0, 0, 0);";
        } else {
            oss << "acc = " << ir::amd::rocdl_builtin_name(ir::amd::ROCDLIntrinsic::kMfmaF32_16x16x8BF16_1K)
                << "(a_frag_bf16, b_frag_bf16, acc, 0, 0, 0);";
        }
        return oss.str();
    }
    if (mfma->m() == 32 && mfma->n() == 32) {
        oss << "acc = " << ir::amd::rocdl_builtin_name(ir::amd::ROCDLIntrinsic::kMfmaF32_32x32x8F16)
            << "(a_frag_f16, b_frag_f16, acc, 0, 0, 0);";
    } else {
        oss << "acc = " << ir::amd::rocdl_builtin_name(ir::amd::ROCDLIntrinsic::kMfmaF32_16x16x16F16)
            << "(a_frag_f16, b_frag_f16, acc, 0, 0, 0);";
    }
    return oss.str();
}

} // namespace atlas::backends::amd
