#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace atlas::ir::affine {

// Node kinds supported in polyhedral affine index expressions.
enum class AffineExprKind : uint8_t {
    kDim = 0,
    kSymbol,
    kConstant,
    kAdd,
    kMul,
    kFloorDiv,
    kMod,
    kXor,
};

// Immutable recursive expression tree representing affine or swizzled memory index formulas.
class AffineExpr {
public:
    explicit AffineExpr(AffineExprKind kind, int64_t val = 0)
        : kind_(kind), val_(val) {}

    AffineExpr(AffineExprKind kind, std::shared_ptr<AffineExpr> lhs, std::shared_ptr<AffineExpr> rhs)
        : kind_(kind), lhs_(std::move(lhs)), rhs_(std::move(rhs)) {}

    static AffineExpr dim(int64_t idx) { return AffineExpr(AffineExprKind::kDim, idx); }
    static AffineExpr symbol(int64_t idx) { return AffineExpr(AffineExprKind::kSymbol, idx); }
    static AffineExpr constant(int64_t c) { return AffineExpr(AffineExprKind::kConstant, c); }

    static AffineExpr add(const AffineExpr& a, const AffineExpr& b) {
        return AffineExpr(AffineExprKind::kAdd, std::make_shared<AffineExpr>(a), std::make_shared<AffineExpr>(b)).simplify();
    }

    static AffineExpr mul(const AffineExpr& a, const AffineExpr& b) {
        return AffineExpr(AffineExprKind::kMul, std::make_shared<AffineExpr>(a), std::make_shared<AffineExpr>(b)).simplify();
    }

    static AffineExpr floor_div(const AffineExpr& a, int64_t divisor) {
        return AffineExpr(AffineExprKind::kFloorDiv, std::make_shared<AffineExpr>(a),
                          std::make_shared<AffineExpr>(constant(divisor))).simplify();
    }

    static AffineExpr mod(const AffineExpr& a, int64_t modulus) {
        return AffineExpr(AffineExprKind::kMod, std::make_shared<AffineExpr>(a),
                          std::make_shared<AffineExpr>(constant(modulus))).simplify();
    }

    // Builds an XOR swizzle index expression for shared memory and LDS bank conflict avoidance.
    static AffineExpr bit_xor(const AffineExpr& a, const AffineExpr& b) {
        return AffineExpr(AffineExprKind::kXor, std::make_shared<AffineExpr>(a), std::make_shared<AffineExpr>(b)).simplify();
    }

    AffineExprKind kind() const { return kind_; }
    int64_t value() const { return val_; }
    const AffineExpr* lhs() const { return lhs_.get(); }
    const AffineExpr* rhs() const { return rhs_.get(); }

    // Evaluates the expression for concrete loop dimension and symbol values.
    int64_t evaluate(const std::vector<int64_t>& dims, const std::vector<int64_t>& syms = {}) const {
        switch (kind_) {
            case AffineExprKind::kDim:
                return (val_ >= 0 && static_cast<size_t>(val_) < dims.size()) ? dims[static_cast<size_t>(val_)] : 0;
            case AffineExprKind::kSymbol:
                return (val_ >= 0 && static_cast<size_t>(val_) < syms.size()) ? syms[static_cast<size_t>(val_)] : 0;
            case AffineExprKind::kConstant:
                return val_;
            case AffineExprKind::kAdd:
                return lhs_->evaluate(dims, syms) + rhs_->evaluate(dims, syms);
            case AffineExprKind::kMul:
                return lhs_->evaluate(dims, syms) * rhs_->evaluate(dims, syms);
            case AffineExprKind::kFloorDiv: {
                int64_t denom = rhs_->evaluate(dims, syms);
                if (denom == 0) return 0;
                int64_t num = lhs_->evaluate(dims, syms);
                int64_t q = num / denom;
                int64_t r = num % denom;
                return (r != 0 && ((num < 0) != (denom < 0))) ? (q - 1) : q;
            }
            case AffineExprKind::kMod: {
                int64_t denom = rhs_->evaluate(dims, syms);
                if (denom == 0) return 0;
                int64_t num = lhs_->evaluate(dims, syms);
                int64_t r = num % denom;
                return (r < 0) ? (r + std::abs(denom)) : r;
            }
            case AffineExprKind::kXor:
                return lhs_->evaluate(dims, syms) ^ rhs_->evaluate(dims, syms);
        }
        return 0;
    }

    // Applies constant folding and algebraic identities to normalize index trees.
    AffineExpr simplify() const {
        if (!lhs_ || !rhs_) return *this;
        AffineExpr l = lhs_->simplify();
        AffineExpr r = rhs_->simplify();
        if (l.kind_ == AffineExprKind::kConstant && r.kind_ == AffineExprKind::kConstant) {
            return constant(AffineExpr(kind_, std::make_shared<AffineExpr>(l),
                                       std::make_shared<AffineExpr>(r)).evaluate({}));
        }
        if (kind_ == AffineExprKind::kAdd) {
            if (l.kind_ == AffineExprKind::kConstant && l.val_ == 0) return r;
            if (r.kind_ == AffineExprKind::kConstant && r.val_ == 0) return l;
        }
        if (kind_ == AffineExprKind::kMul) {
            if ((l.kind_ == AffineExprKind::kConstant && l.val_ == 0) ||
                (r.kind_ == AffineExprKind::kConstant && r.val_ == 0)) return constant(0);
            if (l.kind_ == AffineExprKind::kConstant && l.val_ == 1) return r;
            if (r.kind_ == AffineExprKind::kConstant && r.val_ == 1) return l;
        }
        if (kind_ == AffineExprKind::kFloorDiv && r.kind_ == AffineExprKind::kConstant && r.val_ == 1) return l;
        if (kind_ == AffineExprKind::kXor) {
            if (l.kind_ == AffineExprKind::kConstant && l.val_ == 0) return r;
            if (r.kind_ == AffineExprKind::kConstant && r.val_ == 0) return l;
        }
        return AffineExpr(kind_, std::make_shared<AffineExpr>(l), std::make_shared<AffineExpr>(r));
    }

    std::string to_string() const {
        switch (kind_) {
            case AffineExprKind::kDim: return "d" + std::to_string(val_);
            case AffineExprKind::kSymbol: return "s" + std::to_string(val_);
            case AffineExprKind::kConstant: return std::to_string(val_);
            case AffineExprKind::kAdd: return "(" + lhs_->to_string() + " + " + rhs_->to_string() + ")";
            case AffineExprKind::kMul: return "(" + lhs_->to_string() + " * " + rhs_->to_string() + ")";
            case AffineExprKind::kFloorDiv: return "(" + lhs_->to_string() + " floordiv " + rhs_->to_string() + ")";
            case AffineExprKind::kMod: return "(" + lhs_->to_string() + " mod " + rhs_->to_string() + ")";
            case AffineExprKind::kXor: return "(" + lhs_->to_string() + " ^ " + rhs_->to_string() + ")";
        }
        return "";
    }

private:
    AffineExprKind kind_;
    int64_t val_ = 0;
    std::shared_ptr<AffineExpr> lhs_;
    std::shared_ptr<AffineExpr> rhs_;
};

} // namespace atlas::ir::affine
