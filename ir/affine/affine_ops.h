#pragma once
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include "ir/affine/affine_map.h"
#include "ir/core/ir_node.h"

namespace atlas::ir::affine {

// Structured polyhedral loop with affine bounds, step, axis tag, and body region.
class AffineForOp : public Op {
public:
    AffineForOp(int64_t lb, int64_t ub, int64_t step, std::string axis_name = "i", bool is_parallel = true)
        : lb_(lb), ub_(ub), step_(step), axis_name_(std::move(axis_name)),
          is_parallel_(is_parallel), body_(std::make_unique<Region>()) {}

    const char* op_name() const override { return "affine.for"; }
    std::vector<Region*> nested_regions() const override { return {body_.get()}; }

    Region* body() const { return body_.get(); }
    int64_t lower_bound() const { return lb_; }
    int64_t upper_bound() const { return ub_; }
    int64_t step() const { return step_; }
    void set_bounds(int64_t lb, int64_t ub, int64_t step) { lb_ = lb; ub_ = ub; step_ = step; }
    const std::string& axis_name() const { return axis_name_; }
    bool is_parallel() const { return is_parallel_; }
    void set_parallel(bool parallel) { is_parallel_ = parallel; }
    uint32_t unroll_factor() const { return unroll_factor_; }
    void set_unroll_factor(uint32_t factor) { unroll_factor_ = factor; }

    void print_extra(std::ostream& os) const override {
        os << " %" << axis_name_ << " = " << lb_ << " to " << ub_ << " step " << step_
           << (is_parallel_ ? " [parallel]" : " [reduction]");
        if (unroll_factor_ > 1) os << " [unroll=" << unroll_factor_ << "]";
    }

private:
    int64_t lb_, ub_, step_;
    std::string axis_name_;
    bool is_parallel_;
    uint32_t unroll_factor_ = 1;
    std::unique_ptr<Region> body_;
};

// Structured affine conditional branch guarding boundary tiles and epilogue stores.
class AffineIfOp : public Op {
public:
    explicit AffineIfOp(std::string condition = "")
        : condition_(std::move(condition)), then_region_(std::make_unique<Region>()) {}

    const char* op_name() const override { return "affine.if"; }
    std::vector<Region*> nested_regions() const override { return {then_region_.get()}; }
    Region* then_region() const { return then_region_.get(); }
    const std::string& condition() const { return condition_; }

    void print_extra(std::ostream& os) const override {
        if (!condition_.empty()) os << " (" << condition_ << ")";
    }

private:
    std::string condition_;
    std::unique_ptr<Region> then_region_;
};

// Reads a scalar or vector element from a buffer using an affine index mapping.
class AffineLoadOp : public Op {
public:
    AffineLoadOp() = default;

    AffineLoadOp(Value* buffer, Value* result, AffineMap map, uint32_t vector_width = 1)
        : map_(std::move(map)), vector_width_(vector_width) {
        operands_ = {buffer};
        results_ = {result};
    }

    const char* op_name() const override { return "affine.load"; }
    const AffineMap& index_map() const { return map_; }
    void set_index_map(AffineMap map) { map_ = std::move(map); }
    uint32_t vector_width() const { return vector_width_; }
    void set_vector_width(uint32_t w) { vector_width_ = w; }

    void print_extra(std::ostream& os) const override {
        os << " map=" << map_.to_string();
        if (vector_width_ > 1) os << " vec=" << vector_width_;
    }

private:
    AffineMap map_;
    uint32_t vector_width_ = 1;
};

// Writes a scalar or vector element into a buffer using an affine index mapping.
class AffineStoreOp : public Op {
public:
    AffineStoreOp() = default;

    AffineStoreOp(Value* value, Value* buffer, AffineMap map, uint32_t vector_width = 1)
        : map_(std::move(map)), vector_width_(vector_width) {
        operands_ = {value, buffer};
        results_ = {};
    }

    const char* op_name() const override { return "affine.store"; }
    const AffineMap& index_map() const { return map_; }
    void set_index_map(AffineMap map) { map_ = std::move(map); }
    uint32_t vector_width() const { return vector_width_; }
    void set_vector_width(uint32_t w) { vector_width_ = w; }

    void print_extra(std::ostream& os) const override {
        os << " map=" << map_.to_string();
        if (vector_width_ > 1) os << " vec=" << vector_width_;
    }

private:
    AffineMap map_;
    uint32_t vector_width_ = 1;
};

} // namespace atlas::ir::affine
