#pragma once
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <vector>
#include "ir/core/ir_node.h"
#include "ir/gpu/address_space.h"

namespace atlas::ir::gpu {

// 3D hardware parallel execution dimension for grid, cluster, and block indexing.
enum class Dimension : uint8_t { kX = 0, kY = 1, kZ = 2 };

inline const char* dim_name(Dimension d) {
    return d == Dimension::kX ? "x" : (d == Dimension::kY ? "y" : "z");
}

// Physical memory buffer descriptor produced by bufferization from value-semantic tensors.
struct MemRefDescriptor {
    std::string symbol_name;
    ScalarType element_type = ScalarType::kFP16;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    AddressSpace space = AddressSpace::kGlobal;
    uint32_t alignment_bytes = 16;
    uint64_t offset_bytes = 0;
    uint32_t swizzle_bits = 0;
};

// Allocates a typed buffer in Global, Shared/LDS, Register, or Blackwell TMEM space.
class AllocOp : public Op {
public:
    AllocOp(Value* result, MemRefDescriptor desc) : desc_(std::move(desc)) {
        if (result) results_ = {result};
    }

    const char* op_name() const override { return "gpu.alloc"; }
    const MemRefDescriptor& desc() const { return desc_; }
    MemRefDescriptor& mutable_desc() { return desc_; }

    void print_extra(std::ostream& os) const override {
        os << " @" << desc_.symbol_name << " space=" << address_space_name(desc_.space)
           << " elem=" << Type::scalar_name(desc_.element_type)
           << " align=" << desc_.alignment_bytes << " offset=" << desc_.offset_bytes;
    }

private:
    MemRefDescriptor desc_;
};

// Queries the current thread block or workgroup index along X, Y, or Z.
class BlockIdxOp : public Op {
public:
    explicit BlockIdxOp(Dimension dim, Value* res = nullptr) : dim_(dim) {
        if (res) results_ = {res};
    }
    const char* op_name() const override { return "gpu.block_id"; }
    Dimension dim() const { return dim_; }
    void print_extra(std::ostream& os) const override { os << "." << dim_name(dim_); }
private:
    Dimension dim_;
};

// Queries the current thread index within a block or workgroup along X, Y, or Z.
class ThreadIdxOp : public Op {
public:
    explicit ThreadIdxOp(Dimension dim, Value* res = nullptr) : dim_(dim) {
        if (res) results_ = {res};
    }
    const char* op_name() const override { return "gpu.thread_id"; }
    Dimension dim() const { return dim_; }
    void print_extra(std::ostream& os) const override { os << "." << dim_name(dim_); }
private:
    Dimension dim_;
};

// Queries the warp or 64-lane wavefront index within a block.
class WarpIdxOp : public Op {
public:
    explicit WarpIdxOp(Value* res = nullptr) {
        if (res) results_ = {res};
    }
    const char* op_name() const override { return "gpu.warp_id"; }
};

// Synchronizes threads across a CTA/workgroup or tracks an asynchronous mbarrier phase.
class BarrierOp : public Op {
public:
    explicit BarrierOp(bool is_async_mbarrier = false, uint32_t stage_id = 0)
        : is_async_mbarrier_(is_async_mbarrier), stage_id_(stage_id) {}

    const char* op_name() const override { return "gpu.barrier"; }
    bool is_async_mbarrier() const { return is_async_mbarrier_; }
    uint32_t stage_id() const { return stage_id_; }

    void print_extra(std::ostream& os) const override {
        os << (is_async_mbarrier_ ? " [mbarrier stage=" + std::to_string(stage_id_) + "]" : " [cta]");
    }

private:
    bool is_async_mbarrier_;
    uint32_t stage_id_;
};

// Vendor-neutral tiled matrix multiply-accumulate lowered to WGMMA, TCGen05, or MFMA.
class TiledMmaOp : public Op {
public:
    TiledMmaOp(Value* a_tile, Value* b_tile, Value* acc_tile,
               uint32_t tile_m, uint32_t tile_n, uint32_t tile_k,
               ScalarType in_dtype, ScalarType acc_dtype)
        : tile_m_(tile_m), tile_n_(tile_n), tile_k_(tile_k),
          in_dtype_(in_dtype), acc_dtype_(acc_dtype) {
        operands_ = {a_tile, b_tile, acc_tile};
        results_ = {acc_tile};
    }

    const char* op_name() const override { return "gpu.tiled_mma"; }
    uint32_t tile_m() const { return tile_m_; }
    uint32_t tile_n() const { return tile_n_; }
    uint32_t tile_k() const { return tile_k_; }
    ScalarType in_dtype() const { return in_dtype_; }
    ScalarType acc_dtype() const { return acc_dtype_; }

    void print_extra(std::ostream& os) const override {
        os << " [" << tile_m_ << "x" << tile_n_ << "x" << tile_k_
           << " " << Type::scalar_name(in_dtype_) << "->" << Type::scalar_name(acc_dtype_) << "]";
    }

private:
    uint32_t tile_m_, tile_n_, tile_k_;
    ScalarType in_dtype_, acc_dtype_;
};

// Vendor-neutral tile copy between memory hierarchy spaces lowered to TMA or GlobalToLDS.
class TileCopyOp : public Op {
public:
    TileCopyOp(Value* src, Value* dst, AddressSpace src_space, AddressSpace dst_space,
               uint32_t rows, uint32_t cols, uint32_t stage = 0, bool is_async = true)
        : src_space_(src_space), dst_space_(dst_space), rows_(rows), cols_(cols),
          stage_(stage), is_async_(is_async) {
        if (src) operands_ = {src};
        if (dst) results_ = {dst};
    }

    const char* op_name() const override { return "gpu.tile_copy"; }
    AddressSpace src_space() const { return src_space_; }
    AddressSpace dst_space() const { return dst_space_; }
    uint32_t rows() const { return rows_; }
    uint32_t cols() const { return cols_; }
    uint32_t stage() const { return stage_; }
    bool is_async() const { return is_async_; }

    void print_extra(std::ostream& os) const override {
        os << " " << address_space_name(src_space_) << "->" << address_space_name(dst_space_)
           << " [" << rows_ << "x" << cols_ << ", stage=" << stage_ << "]";
    }

private:
    AddressSpace src_space_, dst_space_;
    uint32_t rows_, cols_, stage_;
    bool is_async_;
};

} // namespace atlas::ir::gpu
