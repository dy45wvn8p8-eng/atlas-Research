#pragma once
#include <cstdint>
#include <ostream>
#include <string>
#include "ir/core/ir_node.h"

namespace atlas::ir::amd {

// CDNA2 (gfx90a) and CDNA3 (gfx942) 64-lane wavefront Matrix Fused Multiply-Add op.
class MFMAOp : public Op {
public:
    MFMAOp(uint32_t m = 16, uint32_t n = 16, uint32_t k = 16,
           ScalarType in_dtype = ScalarType::kFP16, ScalarType acc_dtype = ScalarType::kFP32,
           uint32_t blocks = 1, bool use_cdna3_fp8 = false)
        : m_(m), n_(n), k_(k), in_dtype_(in_dtype), acc_dtype_(acc_dtype),
          blocks_(blocks), use_cdna3_fp8_(use_cdna3_fp8) {}

    const char* op_name() const override { return "amdgpu.mfma"; }
    uint32_t m() const { return m_; }
    uint32_t n() const { return n_; }
    uint32_t k() const { return k_; }
    ScalarType in_dtype() const { return in_dtype_; }
    ScalarType acc_dtype() const { return acc_dtype_; }
    uint32_t blocks() const { return blocks_; }
    bool use_cdna3_fp8() const { return use_cdna3_fp8_; }

    void print_extra(std::ostream& os) const override {
        os << " [" << m_ << "x" << n_ << "x" << k_ << " " << Type::scalar_name(in_dtype_)
           << "->" << Type::scalar_name(acc_dtype_) << ", blocks=" << blocks_ << "]";
    }

private:
    uint32_t m_, n_, k_;
    ScalarType in_dtype_, acc_dtype_;
    uint32_t blocks_;
    bool use_cdna3_fp8_;
};

// Extensibility placeholder for future RDNA Wave Matrix Multiply-Accumulate targets.
class WMMAOp : public Op {
public:
    const char* op_name() const override { return "amdgpu.wmma"; }
};

// Direct global-to-LDS DMA load bypassing VGPR staging on CDNA2/CDNA3.
class GlobalLoadToLDSOp : public Op {
public:
    GlobalLoadToLDSOp(std::string buffer_name = "lds_tile", uint32_t bytes_per_lane = 4,
                      uint32_t tile_rows = 128, uint32_t tile_cols = 32, uint32_t stage = 0)
        : buffer_name_(std::move(buffer_name)), bytes_per_lane_(bytes_per_lane),
          tile_rows_(tile_rows), tile_cols_(tile_cols), stage_(stage) {}

    const char* op_name() const override { return "amdgpu.global_load_to_lds"; }
    const std::string& buffer_name() const { return buffer_name_; }
    uint32_t bytes_per_lane() const { return bytes_per_lane_; }
    uint32_t tile_rows() const { return tile_rows_; }
    uint32_t tile_cols() const { return tile_cols_; }
    uint32_t stage() const { return stage_; }

    void print_extra(std::ostream& os) const override {
        os << " @" << buffer_name_ << " [" << tile_rows_ << "x" << tile_cols_
           << ", " << bytes_per_lane_ << "B/lane, stage=" << stage_ << "]";
    }

private:
    std::string buffer_name_;
    uint32_t bytes_per_lane_, tile_rows_, tile_cols_, stage_;
};

} // namespace atlas::ir::amd
