#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "ir/affine/affine_expr.h"

namespace atlas::ir::affine {

// Maps loop iteration coordinates and symbolic parameters to physical buffer indices.
class AffineMap {
public:
    AffineMap() = default;

    AffineMap(unsigned num_dims, unsigned num_symbols, std::vector<AffineExpr> results)
        : num_dims_(num_dims), num_symbols_(num_symbols), results_(std::move(results)) {}

    unsigned num_dims() const { return num_dims_; }
    unsigned num_symbols() const { return num_symbols_; }
    const std::vector<AffineExpr>& results() const { return results_; }

    // Evaluates all output index expressions at the given loop point.
    std::vector<int64_t> evaluate(const std::vector<int64_t>& dims,
                                  const std::vector<int64_t>& syms = {}) const {
        std::vector<int64_t> out;
        out.reserve(results_.size());
        for (const auto& expr : results_) out.push_back(expr.evaluate(dims, syms));
        return out;
    }

    // Returns the simplified equivalent of this map with folded constants.
    AffineMap simplify() const {
        std::vector<AffineExpr> simplified;
        simplified.reserve(results_.size());
        for (const auto& e : results_) simplified.push_back(e.simplify());
        return AffineMap(num_dims_, num_symbols_, std::move(simplified));
    }

    // Constructs a standard 2D row-major linear offset map: d0 * stride + d1.
    static AffineMap make_row_major_2d(int64_t leading_dim) {
        auto expr = AffineExpr::add(AffineExpr::mul(AffineExpr::dim(0), AffineExpr::constant(leading_dim)),
                                    AffineExpr::dim(1));
        return AffineMap(2, 0, {expr});
    }

    // Constructs an XOR-swizzled 2D shared-memory/LDS layout to eliminate bank conflicts.
    static AffineMap make_swizzled_2d(int64_t leading_dim, uint32_t swizzle_bits, uint32_t vec_shift = 3) {
        int64_t swizzle_mod = int64_t{1} << swizzle_bits;
        int64_t vec_elems = int64_t{1} << vec_shift;
        auto row_phase = AffineExpr::mod(AffineExpr::dim(0), swizzle_mod);
        auto col_vec = AffineExpr::floor_div(AffineExpr::dim(1), vec_elems);
        auto col_rem = AffineExpr::mod(AffineExpr::dim(1), vec_elems);
        auto swizzled_col = AffineExpr::add(
            AffineExpr::mul(AffineExpr::bit_xor(col_vec, row_phase), AffineExpr::constant(vec_elems)),
            col_rem);
        auto linear = AffineExpr::add(
            AffineExpr::mul(AffineExpr::dim(0), AffineExpr::constant(leading_dim)), swizzled_col);
        return AffineMap(2, 0, {linear});
    }

    std::string to_string() const {
        std::string out = "(";
        for (unsigned i = 0; i < num_dims_; ++i) {
            if (i > 0) out += ", ";
            out += "d" + std::to_string(i);
        }
        out += ")";
        if (num_symbols_ > 0) {
            out += "[";
            for (unsigned i = 0; i < num_symbols_; ++i) {
                if (i > 0) out += ", ";
                out += "s" + std::to_string(i);
            }
            out += "]";
        }
        out += " -> (";
        for (size_t i = 0; i < results_.size(); ++i) {
            if (i > 0) out += ", ";
            out += results_[i].to_string();
        }
        out += ")";
        return out;
    }

private:
    unsigned num_dims_ = 0;
    unsigned num_symbols_ = 0;
    std::vector<AffineExpr> results_;
};

} // namespace atlas::ir::affine
