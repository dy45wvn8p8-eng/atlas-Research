#pragma once
#include <cstdint>
#include <ostream>
#include <string>
#include "ir/core/ir_node.h"

namespace atlas::ir::nvidia {

// Supported NVIDIA PTX ISA intrinsics for Ampere (sm_80), Hopper (sm_90a),
// Blackwell datacenter (sm_100a), and Blackwell workstation (sm_120).
enum class PTXIntrinsic : uint8_t {
    kMmaSyncM16N8K16F16,
    kMmaSyncM16N8K16BF16,
    kMmaSyncM16N8K32FP8E4M3,
    kMmaSyncM16N8K32FP8E5M2,
    kLdMatrixX4,
    kLdMatrixX2Trans,
    kCpAsyncCgSharedGlobal16,
    kCpAsyncCommitGroup,
    kCpAsyncWaitGroup,
    kWgmmaFenceAligned,
    kWgmmaM64N128K16F16,
    kWgmmaM64N128K16BF16,
    kWgmmaM64N128K32FP8,
    kWgmmaCommitGroup,
    kWgmmaWaitGroup,
    kTcGen05Alloc,
    kTcGen05MmaCta1F16,
    kTcGen05MmaCta2F16,
    kTcGen05MmaCta2FP8,
    kTcGen05Commit,
    kTcGen05Ld,
    kCpAsyncBulkTensor2DCta,
    kCpAsyncBulkTensor2D,
    kCpAsyncBulkTensor2DMulticast,
    kMbarrierInit,
    kMbarrierArriveExpectTx,
    kMbarrierTryWaitParity,
    kSetMaxNRegInc,
    kSetMaxNRegDec,
};

// Returns the PTX assembly mnemonic corresponding to an NVIDIA intrinsic node.
inline const char* ptx_mnemonic(PTXIntrinsic intr) {
    switch (intr) {
        case PTXIntrinsic::kMmaSyncM16N8K16F16: return "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32";
        case PTXIntrinsic::kMmaSyncM16N8K16BF16: return "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";
        case PTXIntrinsic::kMmaSyncM16N8K32FP8E4M3: return "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32";
        case PTXIntrinsic::kMmaSyncM16N8K32FP8E5M2: return "mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32";
        case PTXIntrinsic::kLdMatrixX4: return "ldmatrix.sync.aligned.m8n8.x4.shared.b16";
        case PTXIntrinsic::kLdMatrixX2Trans: return "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16";
        case PTXIntrinsic::kCpAsyncCgSharedGlobal16: return "cp.async.cg.shared.global.L2::128B";
        case PTXIntrinsic::kCpAsyncCommitGroup: return "cp.async.commit_group";
        case PTXIntrinsic::kCpAsyncWaitGroup: return "cp.async.wait_group";
        case PTXIntrinsic::kWgmmaFenceAligned: return "wgmma.fence.sync.aligned";
        case PTXIntrinsic::kWgmmaM64N128K16F16: return "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16";
        case PTXIntrinsic::kWgmmaM64N128K16BF16: return "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16";
        case PTXIntrinsic::kWgmmaM64N128K32FP8: return "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3";
        case PTXIntrinsic::kWgmmaCommitGroup: return "wgmma.commit_group.sync.aligned";
        case PTXIntrinsic::kWgmmaWaitGroup: return "wgmma.wait_group.sync.aligned";
        case PTXIntrinsic::kTcGen05Alloc: return "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32";
        case PTXIntrinsic::kTcGen05MmaCta1F16: return "tcgen05.mma.cta_group::1.kind::f16";
        case PTXIntrinsic::kTcGen05MmaCta2F16: return "tcgen05.mma.cta_group::2.kind::f16";
        case PTXIntrinsic::kTcGen05MmaCta2FP8: return "tcgen05.mma.cta_group::2.kind::f8f6f4";
        case PTXIntrinsic::kTcGen05Commit: return "tcgen05.commit.cta_group::2.mbarrier::arrive::one.b64";
        case PTXIntrinsic::kTcGen05Ld: return "tcgen05.ld.sync.aligned.32x32b.x32.b32";
        case PTXIntrinsic::kCpAsyncBulkTensor2DCta: return "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes";
        case PTXIntrinsic::kCpAsyncBulkTensor2D: return "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes";
        case PTXIntrinsic::kCpAsyncBulkTensor2DMulticast: return "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster";
        case PTXIntrinsic::kMbarrierInit: return "mbarrier.init.shared::cta.b64";
        case PTXIntrinsic::kMbarrierArriveExpectTx: return "mbarrier.arrive.expect_tx.shared::cta.b64";
        case PTXIntrinsic::kMbarrierTryWaitParity: return "mbarrier.try_wait.parity.shared::cta.b64";
        case PTXIntrinsic::kSetMaxNRegInc: return "setmaxnreg.inc.sync.aligned.u32";
        case PTXIntrinsic::kSetMaxNRegDec: return "setmaxnreg.dec.sync.aligned.u32";
    }
    return "nop";
}

// Low-level IR wrapper node directly referencing a PTX intrinsic.
class PTXIntrinsicOp : public Op {
public:
    explicit PTXIntrinsicOp(PTXIntrinsic intr, std::string imm = "")
        : intr_(intr), imm_(std::move(imm)) {}

    const char* op_name() const override { return "nvgpu.ptx_intrinsic"; }
    PTXIntrinsic intrinsic() const { return intr_; }
    const std::string& immediate() const { return imm_; }

    void print_extra(std::ostream& os) const override {
        os << " \"" << ptx_mnemonic(intr_) << "\"";
        if (!imm_.empty()) os << " (" << imm_ << ")";
    }

private:
    PTXIntrinsic intr_;
    std::string imm_;
};

} // namespace atlas::ir::nvidia
