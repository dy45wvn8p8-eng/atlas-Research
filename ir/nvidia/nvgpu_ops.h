#pragma once
#include <cstdint>
#include <ostream>
#include <string>
#include "ir/core/ir_node.h"

namespace atlas::ir::nvidia {

// Warp-level synchronous Tensor Core operation preserved as a portable fallback.
class MMASyncOp : public Op {
public:
    MMASyncOp(uint32_t m = 16, uint32_t n = 8, uint32_t k = 16, ScalarType dtype = ScalarType::kFP16)
        : m_(m), n_(n), k_(k), dtype_(dtype) {}

    const char* op_name() const override { return "nvgpu.mma_sync"; }
    uint32_t m() const { return m_; }
    uint32_t n() const { return n_; }
    uint32_t k() const { return k_; }
    ScalarType dtype() const { return dtype_; }

    void print_extra(std::ostream& os) const override {
        os << " [" << m_ << "x" << n_ << "x" << k_ << " " << Type::scalar_name(dtype_) << "]";
    }

private:
    uint32_t m_, n_, k_;
    ScalarType dtype_;
};

// Hopper (H100/H200) warpgroup asynchronous Tensor Core MMA (wgmma.mma_async).
class WGMMAOp : public Op {
public:
    WGMMAOp(uint32_t m = 64, uint32_t n = 128, uint32_t k = 16,
            ScalarType in_dtype = ScalarType::kFP16, ScalarType acc_dtype = ScalarType::kFP32,
            bool a_in_smem = true)
        : m_(m), n_(n), k_(k), in_dtype_(in_dtype), acc_dtype_(acc_dtype), a_in_smem_(a_in_smem) {}

    const char* op_name() const override { return "nvgpu.wgmma"; }
    uint32_t m() const { return m_; }
    uint32_t n() const { return n_; }
    uint32_t k() const { return k_; }
    ScalarType in_dtype() const { return in_dtype_; }
    ScalarType acc_dtype() const { return acc_dtype_; }
    bool a_in_smem() const { return a_in_smem_; }

    void print_extra(std::ostream& os) const override {
        os << " [m" << m_ << "n" << n_ << "k" << k_ << " " << Type::scalar_name(in_dtype_)
           << "->" << Type::scalar_name(acc_dtype_) << (a_in_smem_ ? " SS" : " RS") << "]";
    }

private:
    uint32_t m_, n_, k_;
    ScalarType in_dtype_, acc_dtype_;
    bool a_in_smem_;
};

// Blackwell (B200) 5th-gen Tensor Core UMMA operating directly on Tensor Memory (TMEM).
class TCGen05MMAOp : public Op {
public:
    TCGen05MMAOp(uint32_t m = 128, uint32_t n = 256, uint32_t k = 16,
                 ScalarType in_dtype = ScalarType::kFP16, ScalarType acc_dtype = ScalarType::kFP32,
                 uint32_t cta_group = 2, uint32_t tmem_cols = 256)
        : m_(m), n_(n), k_(k), in_dtype_(in_dtype), acc_dtype_(acc_dtype),
          cta_group_(cta_group), tmem_cols_(tmem_cols) {}

    const char* op_name() const override { return "nvgpu.tcgen05_mma"; }
    uint32_t m() const { return m_; }
    uint32_t n() const { return n_; }
    uint32_t k() const { return k_; }
    ScalarType in_dtype() const { return in_dtype_; }
    ScalarType acc_dtype() const { return acc_dtype_; }
    uint32_t cta_group() const { return cta_group_; }
    uint32_t tmem_cols() const { return tmem_cols_; }

    void print_extra(std::ostream& os) const override {
        os << " [m" << m_ << "n" << n_ << "k" << k_ << " cta_group::" << cta_group_
           << " tmem_cols=" << tmem_cols_ << " " << Type::scalar_name(in_dtype_) << "]";
    }

private:
    uint32_t m_, n_, k_;
    ScalarType in_dtype_, acc_dtype_;
    uint32_t cta_group_;
    uint32_t tmem_cols_;
};

// Asynchronous global-to-shared memory copy instruction (cp.async).
class CpAsyncOp : public Op {
public:
    explicit CpAsyncOp(uint32_t bytes = 16, uint32_t stage = 0) : bytes_(bytes), stage_(stage) {}
    const char* op_name() const override { return "nvgpu.cp_async"; }
    uint32_t bytes() const { return bytes_; }
    uint32_t stage() const { return stage_; }

    void print_extra(std::ostream& os) const override {
        os << " [bytes=" << bytes_ << ", stage=" << stage_ << "]";
    }

private:
    uint32_t bytes_;
    uint32_t stage_;
};

// Hopper/Blackwell Tensor Memory Accelerator bulk 2D transfer with optional cluster multicast.
class TMALoadOp : public Op {
public:
    TMALoadOp(std::string tensor_map = "tma_desc", uint32_t tile_rows = 128, uint32_t tile_cols = 64,
              uint32_t stage = 0, uint32_t multicast_mask = 0, uint32_t swizzle_bytes = 128)
        : tensor_map_(std::move(tensor_map)), tile_rows_(tile_rows), tile_cols_(tile_cols),
          stage_(stage), multicast_mask_(multicast_mask), swizzle_bytes_(swizzle_bytes) {}

    const char* op_name() const override { return "nvgpu.tma_load"; }
    const std::string& tensor_map() const { return tensor_map_; }
    uint32_t tile_rows() const { return tile_rows_; }
    uint32_t tile_cols() const { return tile_cols_; }
    uint32_t stage() const { return stage_; }
    uint32_t multicast_mask() const { return multicast_mask_; }
    uint32_t swizzle_bytes() const { return swizzle_bytes_; }

    void print_extra(std::ostream& os) const override {
        os << " @" << tensor_map_ << " [" << tile_rows_ << "x" << tile_cols_
           << ", stage=" << stage_ << ", swizzle=" << swizzle_bytes_ << "B"
           << (multicast_mask_ ? ", multicast" : "") << "]";
    }

private:
    std::string tensor_map_;
    uint32_t tile_rows_, tile_cols_, stage_, multicast_mask_, swizzle_bytes_;
};

} // namespace atlas::ir::nvidia
