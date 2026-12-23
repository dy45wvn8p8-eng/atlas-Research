#pragma once
#include <cstdint>
#include <ostream>
#include <string>
#include "ir/core/ir_node.h"

namespace atlas::ir::amd {

// Supported AMDGCN ROCDL intrinsics targeting CDNA1 (gfx908), CDNA2 (gfx90a), and CDNA3 (gfx942).
enum class ROCDLIntrinsic : uint8_t {
    kMfmaF32_16x16x16F16,
    kMfmaF32_32x32x8F16,
    kMfmaF32_16x16x4BF16,
    kMfmaF32_16x16x8BF16_1K,
    kMfmaF32_16x16x16BF16_1K,
    kMfmaF32_16x16x32Fp8,
    kMfmaF32_32x32x16Fp8,
    kAccVgprReadB32,
    kBufferLoadDwordx4Lds,
    kDsReadB128,
    kDsWriteB128,
    kSBarrier,
    kSWaitcntVmcnt,
    kSWaitcntLgkmcnt,
    kSchedGroupBarrier,
};

// Returns the HIP/Clang builtin name for an AMDGCN ROCDL intrinsic.
inline const char* rocdl_builtin_name(ROCDLIntrinsic intr) {
    switch (intr) {
        case ROCDLIntrinsic::kMfmaF32_16x16x16F16: return "__builtin_amdgcn_mfma_f32_16x16x16f16";
        case ROCDLIntrinsic::kMfmaF32_32x32x8F16: return "__builtin_amdgcn_mfma_f32_32x32x8f16";
        case ROCDLIntrinsic::kMfmaF32_16x16x4BF16: return "__builtin_amdgcn_mfma_f32_16x16x4bf16";
        case ROCDLIntrinsic::kMfmaF32_16x16x8BF16_1K: return "__builtin_amdgcn_mfma_f32_16x16x8bf16_1k";
        case ROCDLIntrinsic::kMfmaF32_16x16x16BF16_1K: return "__builtin_amdgcn_mfma_f32_16x16x16bf16_1k";
        case ROCDLIntrinsic::kMfmaF32_16x16x32Fp8: return "__builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8";
        case ROCDLIntrinsic::kMfmaF32_32x32x16Fp8: return "__builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8";
        case ROCDLIntrinsic::kAccVgprReadB32: return "v_accvgpr_read_b32";
        case ROCDLIntrinsic::kBufferLoadDwordx4Lds: return "__builtin_amdgcn_raw_buffer_load_lds";
        case ROCDLIntrinsic::kDsReadB128: return "ds_read_b128";
        case ROCDLIntrinsic::kDsWriteB128: return "ds_write_b128";
        case ROCDLIntrinsic::kSBarrier: return "__builtin_amdgcn_s_barrier";
        case ROCDLIntrinsic::kSWaitcntVmcnt: return "s_waitcnt vmcnt";
        case ROCDLIntrinsic::kSWaitcntLgkmcnt: return "s_waitcnt lgkmcnt";
        case ROCDLIntrinsic::kSchedGroupBarrier: return "__builtin_amdgcn_sched_group_barrier";
    }
    return "s_nop";
}

// Low-level IR wrapper node directly referencing an AMDGCN ROCDL intrinsic.
class ROCDLIntrinsicOp : public Op {
public:
    explicit ROCDLIntrinsicOp(ROCDLIntrinsic intr, uint32_t mask = 0, uint32_t count = 0)
        : intr_(intr), mask_(mask), count_(count) {}

    const char* op_name() const override { return "amdgpu.rocdl_intrinsic"; }
    ROCDLIntrinsic intrinsic() const { return intr_; }
    uint32_t mask() const { return mask_; }
    uint32_t count() const { return count_; }

    void print_extra(std::ostream& os) const override {
        os << " \"" << rocdl_builtin_name(intr_) << "\"";
        if (mask_ || count_) os << " (mask=0x" << std::hex << mask_ << std::dec << ", count=" << count_ << ")";
    }

private:
    ROCDLIntrinsic intr_;
    uint32_t mask_, count_;
};

} // namespace atlas::ir::amd
