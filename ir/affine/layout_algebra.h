#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "ir/affine/affine_expr.h"
#include "ir/affine/affine_map.h"

namespace atlas::ir::affine {

// ============================================================================
// Upstream References & Attribution (adapted to C++17 runtime compiler IR):
//   1. NVIDIA CUTLASS 3.x (CuTe), BSD-3-Clause License:
//      - include/cute/swizzle.hpp (Swizzle<BBits, MBase, SShift>, yyy_msk/zzz_msk,
//        abs(SShift) >= BBits, signed shift handling)
//      - include/cute/layout.hpp & media/docs/cpp/cute/02_layout_algebra.md
//        (colexicographic coalesce, complement, composition, logical_divide, cosize)
//      - include/cute/atom/mma_traits_sm90_gmma.hpp
//        (Layout_K_{INTER,SW32,SW64,SW128}_Atom_Bits: Swizzle<{0,1,2,3}, 4, 3> in bytes)
//   2. OpenAI Triton, MIT License:
//      - include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td
//        (SwizzledSharedEncodingAttr: vec/perPhase/maxPhase/order;
//         NVMMASharedEncodingAttr: swizzlingByteWidth in {0, 32, 64, 128})
//      - include/triton/Tools/LinearLayout.h
//        (GF(2) XOR-linear basis map representation for layout verification)
// ============================================================================

namespace detail {

constexpr bool is_power_of_two(uint64_t v) { return v != 0 && (v & (v - 1u)) == 0; }

constexpr uint32_t floor_log2(uint64_t v) {
    uint32_t r = 0;
    while (v > 1u) {
        v >>= 1u;
        ++r;
    }
    return r;
}

constexpr uint64_t floor_pow2(uint64_t v) {
    if (v == 0) return 0;
    return uint64_t{1} << floor_log2(v);
}

constexpr uint64_t ceil_pow2(uint64_t v) {
    if (v <= 1u) return 1u;
    return is_power_of_two(v) ? v : (uint64_t{1} << (floor_log2(v) + 1u));
}

constexpr uint64_t mask_bits(uint32_t width) {
    if (width == 0) return 0u;
    if (width >= 64u) return std::numeric_limits<uint64_t>::max();
    return (uint64_t{1} << width) - 1u;
}

constexpr uint64_t mask_up_to_msb(uint64_t v) {
    if (v == 0) return 0u;
    return mask_bits(floor_log2(v) + 1u);
}

inline int64_t checked_mul_i64(int64_t a, int64_t b, const char* ctx) {
    if (a == 0 || b == 0) return 0;
    if (a == -1 && b == std::numeric_limits<int64_t>::min()) {
        throw std::overflow_error(std::string(ctx) + ": int64 multiplication overflow");
    }
    if (b == -1 && a == std::numeric_limits<int64_t>::min()) {
        throw std::overflow_error(std::string(ctx) + ": int64 multiplication overflow");
    }
    const int64_t max_v = std::numeric_limits<int64_t>::max();
    const int64_t min_v = std::numeric_limits<int64_t>::min();
    if (a > 0) {
        if (b > 0 && a > max_v / b) throw std::overflow_error(std::string(ctx) + ": int64 multiplication overflow");
        if (b < 0 && b < min_v / a) throw std::overflow_error(std::string(ctx) + ": int64 multiplication overflow");
    } else {
        if (b > 0 && a < min_v / b) throw std::overflow_error(std::string(ctx) + ": int64 multiplication overflow");
        if (b < 0 && a < max_v / b) throw std::overflow_error(std::string(ctx) + ": int64 multiplication overflow");
    }
    return a * b;
}

} // namespace detail

// Lightweight GF(2) binary linear map L: F_2^in_bits -> F_2^out_bits.
// Adapted from Triton's LinearLayout (include/triton/Tools/LinearLayout.h):
//   bases[i] = L(2^i), and L(x) = XOR_{bit i set in x} bases[i].
// Used by ATLAS-GlassBox to audit bijectivity and involution of XOR swizzles.
struct Gf2LinearMap {
    uint32_t in_bits = 0;
    uint32_t out_bits = 0;
    std::vector<uint64_t> bases;

    static Gf2LinearMap identity(uint32_t n_bits) {
        if (n_bits > 64u) throw std::invalid_argument("Gf2LinearMap supports at most 64 bits");
        Gf2LinearMap m;
        m.in_bits = n_bits;
        m.out_bits = n_bits;
        m.bases.resize(n_bits);
        for (uint32_t i = 0; i < n_bits; ++i) m.bases[i] = uint64_t{1} << i;
        return m;
    }

    uint64_t apply(uint64_t x) const {
        uint64_t out = 0;
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(in_bits, bases.size()));
        for (uint32_t i = 0; i < n; ++i) {
            if ((x >> i) & 1u) out ^= bases[i];
        }
        return out & detail::mask_bits(out_bits);
    }

    // Returns (*this o inner)(x) = this->apply(inner.apply(x)).
    Gf2LinearMap compose(const Gf2LinearMap& inner) const {
        if (inner.out_bits != in_bits) {
            throw std::invalid_argument("Gf2LinearMap::compose dimension mismatch");
        }
        Gf2LinearMap out;
        out.in_bits = inner.in_bits;
        out.out_bits = out_bits;
        out.bases.resize(inner.in_bits, 0u);
        for (uint32_t i = 0; i < inner.in_bits; ++i) {
            out.bases[i] = apply(inner.bases[i]);
        }
        return out;
    }

    // Computes matrix rank over GF(2) via XOR Gaussian elimination.
    uint32_t rank_gf2() const {
        std::vector<uint64_t> pivots;
        pivots.reserve(std::min(in_bits, out_bits));
        const uint64_t mask = detail::mask_bits(out_bits);
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(in_bits, bases.size()));
        for (uint32_t i = 0; i < n; ++i) {
            uint64_t v = bases[i] & mask;
            for (uint64_t p : pivots) {
                if ((v ^ p) < v) v ^= p;
            }
            if (v != 0) {
                for (uint64_t& p : pivots) {
                    if ((p ^ v) < p) p ^= v;
                }
                pivots.push_back(v);
                std::sort(pivots.rbegin(), pivots.rend());
            }
        }
        return static_cast<uint32_t>(pivots.size());
    }

    bool is_injective() const { return bases.size() == in_bits && rank_gf2() == in_bits; }
    bool is_surjective() const { return bases.size() == in_bits && rank_gf2() == out_bits; }
    bool is_bijective() const { return in_bits == out_bits && is_injective(); }

    bool is_identity() const {
        if (in_bits != out_bits || bases.size() != in_bits) return false;
        for (uint32_t i = 0; i < in_bits; ++i) {
            if (bases[i] != (uint64_t{1} << i)) return false;
        }
        return true;
    }

    bool is_involution() const { return in_bits == out_bits && compose(*this).is_identity(); }

    bool operator==(const Gf2LinearMap& o) const {
        return in_bits == o.in_bits && out_bits == o.out_bits && bases == o.bases;
    }
    bool operator!=(const Gf2LinearMap& o) const { return !(*this == o); }
};

// Hardware-native shared memory swizzle atom granularity (in bytes).
// Matches both Triton NVMMASharedEncodingAttr::swizzlingByteWidth and CUTLASS 3.x
// GMMA/UMMA byte-unit atoms: Swizzle<{0,1,2,3}, 4, 3> (16B = 2^4B vector chunks).
enum class NvmmaSwizzleMode : uint32_t {
    kNone = 0,
    kSwizzle32B = 32,
    kSwizzle64B = 64,
    kSwizzle128B = 128,
};

inline uint32_t nvmma_swizzle_bits(NvmmaSwizzleMode mode) {
    switch (mode) {
        case NvmmaSwizzleMode::kSwizzle32B: return 1u;
        case NvmmaSwizzleMode::kSwizzle64B: return 2u;
        case NvmmaSwizzleMode::kSwizzle128B: return 3u;
        case NvmmaSwizzleMode::kNone:
        default: return 0u;
    }
}

inline NvmmaSwizzleMode select_nvmma_swizzle_mode(int64_t leading_dim_bytes,
                                                  uint32_t max_swizzle_bytes = 128u) {
    if (leading_dim_bytes <= 0) return NvmmaSwizzleMode::kNone;
    for (uint32_t cand : {128u, 64u, 32u}) {
        if (cand <= max_swizzle_bytes && leading_dim_bytes >= static_cast<int64_t>(cand) &&
            (leading_dim_bytes % static_cast<int64_t>(cand)) == 0) {
            return static_cast<NvmmaSwizzleMode>(cand);
        }
    }
    return NvmmaSwizzleMode::kNone;
}

// Runtime adaptation of CUTLASS 3.x CuTe Swizzle<BBits, MBase, SShift>
// (include/cute/swizzle.hpp). Defaults to identity Swizzle<0, 0, 0> so default-
// constructed TensorLayout instances never silently activate swizzling.
//   bit_msk = (1 << bits) - 1
//   yyy_msk = bit_msk << (base + max(0, shift))
//   zzz_msk = bit_msk << (base + max(0, -shift))
//   apply(x) = x ^ shiftr(x & yyy_msk, shift)   (left-shift when shift < 0)
struct SwizzleDescriptor {
    uint32_t bits = 0;
    uint32_t base = 0;
    int32_t shift = 0;

    static constexpr SwizzleDescriptor identity() { return {0u, 0u, 0}; }

    // Converts a CUTLASS GMMA/UMMA or Triton NVMMAShared swizzle mode (byte-level
    // Swizzle<B, 4, 3>) into element-level offsets via upcast by elem_bytes.
    static SwizzleDescriptor from_nvmma_mode(NvmmaSwizzleMode mode, uint32_t elem_bytes) {
        if (!detail::is_power_of_two(elem_bytes) || elem_bytes > 16u) {
            throw std::invalid_argument("elem_bytes must be a power of two in [1, 16]");
        }
        const uint32_t b = nvmma_swizzle_bits(mode);
        if (b == 0u) return identity();
        const uint32_t m = 4u - detail::floor_log2(elem_bytes); // 16B / elem_bytes = 2^m elems
        return {b, m, 3};
    }

    constexpr bool is_identity() const { return bits == 0u; }

    constexpr uint64_t abs_shift() const {
        return shift >= 0 ? static_cast<uint64_t>(shift)
                          : static_cast<uint64_t>(-static_cast<int64_t>(shift));
    }

    constexpr bool has_safe_bit_range() const {
        if (bits == 0u) return true;
        // Restrict to <= 63 bits so shifts never invoke UB and offsets fit in int64_t.
        return bits < 63u && (static_cast<uint64_t>(base) + abs_shift() + bits) <= 63u;
    }

    // Mirrors CuTe's static_assert(abs(SShift) >= BBits) guaranteeing disjoint yyy/zzz
    // bitfields and self-inverse (involution) behavior apply(apply(x)) == x.
    constexpr bool is_valid() const {
        if (bits == 0u) return true;
        return has_safe_bit_range() && abs_shift() >= bits;
    }

    constexpr bool is_involution() const { return is_valid(); }

    constexpr uint64_t bit_mask() const {
        return (bits == 0u || bits >= 64u) ? 0u : ((uint64_t{1} << bits) - 1u);
    }

    constexpr uint32_t src_shift_pos() const {
        return base + (shift > 0 ? static_cast<uint32_t>(shift) : 0u);
    }

    constexpr uint32_t dst_shift_pos() const {
        return base + (shift < 0 ? static_cast<uint32_t>(abs_shift()) : 0u);
    }

    constexpr uint64_t yyy_mask() const {
        return has_safe_bit_range() ? (bit_mask() << src_shift_pos()) : 0u;
    }

    constexpr uint64_t zzz_mask() const {
        return has_safe_bit_range() ? (bit_mask() << dst_shift_pos()) : 0u;
    }

    // Minimum power-of-two chunk size (in elements) closed under XOR permutation of zzz bits.
    constexpr uint64_t closed_block_span() const {
        if (bits == 0u) return 1u;
        return has_safe_bit_range() ? (uint64_t{1} << (dst_shift_pos() + bits)) : 0u;
    }

    // Full repeating period span (in elements) covering both yyy and zzz bitfields.
    constexpr uint64_t period_span() const {
        if (bits == 0u) return 1u;
        return has_safe_bit_range() ? (uint64_t{1} << (base + abs_shift() + bits)) : 0u;
    }

    // Applies bit-level XOR swizzle to a linear element offset.
    uint64_t apply(uint64_t offset) const {
        if (bits == 0u) return offset;
        if (!is_valid()) {
            throw std::invalid_argument("Invalid SwizzleDescriptor: " + to_string());
        }
        return apply_raw(offset);
    }

    // Builds the exact GF(2) basis matrix on [0, num_bits) for audit/verification.
    // Intentionally allows abs(shift) < bits when within 63 bits so callers can verify
    // bijectivity vs non-involution on misconfigured swizzles.
    Gf2LinearMap to_gf2_map(uint32_t num_bits) const {
        if (num_bits > 63u) throw std::invalid_argument("num_bits must be <= 63");
        if (!has_safe_bit_range()) {
            throw std::invalid_argument("SwizzleDescriptor bit range exceeds 63 bits");
        }
        if (bits > 0u && (static_cast<uint64_t>(base) + abs_shift() + bits) > num_bits) {
            throw std::invalid_argument("num_bits must cover base + abs(shift) + bits");
        }
        Gf2LinearMap m;
        m.in_bits = num_bits;
        m.out_bits = num_bits;
        m.bases.resize(num_bits);
        for (uint32_t i = 0; i < num_bits; ++i) {
            m.bases[i] = apply_raw(uint64_t{1} << i);
        }
        return m;
    }

    // Computes a safe upper bound on max_{0 <= x <= max_linear} apply(x).
    // For shift >= 0 (the standard SMEM/LDS case), this is provably exact over the prefix
    // [0, max_linear] via O(base + bits) greedy MSB maximization.
    uint64_t max_swizzled_offset(uint64_t max_linear) const {
        if (bits == 0u) return max_linear;
        if (!is_valid()) {
            throw std::invalid_argument("Invalid SwizzleDescriptor: " + to_string());
        }
        if (shift >= 0) {
            const uint32_t low_width = base + bits;
            const uint64_t low_mask = detail::mask_bits(low_width);
            const uint64_t x_hi = max_linear & ~low_mask;
            const uint64_t rem = max_linear & low_mask;
            const uint64_t y_val = (x_hi & yyy_mask()) >> static_cast<uint32_t>(shift);
            uint64_t r = 0;
            bool tight = true;
            for (int bit = static_cast<int>(low_width) - 1; bit >= 0; --bit) {
                const uint64_t b = uint64_t{1} << static_cast<uint32_t>(bit);
                const uint64_t want_r = (~y_val) & b;
                if (!tight) {
                    r |= want_r;
                } else {
                    const uint64_t rem_bit = rem & b;
                    if (want_r != 0u) {
                        if (rem_bit != 0u) r |= b;
                    } else if (rem_bit != 0u) {
                        tight = false;
                    }
                }
            }
            return x_hi | (r ^ y_val);
        }
        const uint64_t reach = detail::mask_up_to_msb(max_linear);
        const uint64_t active_y = reach & yyy_mask();
        if (active_y == 0u) return max_linear;
        return reach | (active_y << static_cast<uint32_t>(abs_shift()));
    }

    // Lowers the XOR swizzle onto an integer AffineExpr for polyhedral IR integration.
    AffineExpr apply_to_affine(const AffineExpr& linear_offset) const {
        if (bits == 0u) return linear_offset;
        if (!is_valid()) {
            throw std::invalid_argument("Invalid SwizzleDescriptor: " + to_string());
        }
        const int64_t src_div = int64_t{1} << src_shift_pos();
        const int64_t mod_val = int64_t{1} << bits;
        const int64_t dst_mul = int64_t{1} << dst_shift_pos();
        auto y_bits = AffineExpr::mod(AffineExpr::floor_div(linear_offset, src_div), mod_val);
        auto shifted = AffineExpr::mul(y_bits, AffineExpr::constant(dst_mul));
        return AffineExpr::bit_xor(linear_offset, shifted);
    }

    std::string to_string() const {
        return "Swizzle<" + std::to_string(bits) + "," + std::to_string(base) + "," +
               std::to_string(shift) + ">";
    }

    bool operator==(const SwizzleDescriptor& o) const {
        return bits == o.bits && base == o.base && shift == o.shift;
    }
    bool operator!=(const SwizzleDescriptor& o) const { return !(*this == o); }

private:
    uint64_t apply_raw(uint64_t offset) const {
        const uint64_t y = offset & (bit_mask() << src_shift_pos());
        if (shift >= 0) {
            return offset ^ (y >> static_cast<uint32_t>(shift));
        }
        return offset ^ (y << static_cast<uint32_t>(abs_shift()));
    }
};

// Runtime adaptation of Triton's #ttg.swizzled_shared<vec, perPhase, maxPhase, order>
// (include/triton/Dialect/TritonGPU/IR/TritonGPUAttrDefs.td).
//   phase = (row / per_phase) % max_phase
//   out_col = ((col / vec) ^ phase) * vec + (col % vec)
// Note: Triton also defines an optional multi-block blockNo XOR fold for rows past
// perPhase * maxPhase; ATLAS uses the single-phase form so it converts cleanly to
// CuTe Swizzle<B, M, S> on power-of-two leading dimensions while staying safe on
// narrow rows (per_phase > 1 prevents out_col from spilling across row boundaries).
struct TritonSwizzleSpec {
    uint32_t vec = 1;
    uint32_t per_phase = 1;
    uint32_t max_phase = 1;
    std::vector<uint32_t> order = {1u, 0u}; // fastest-varying dim first

    bool is_valid() const {
        return detail::is_power_of_two(vec) && detail::is_power_of_two(per_phase) &&
               detail::is_power_of_two(max_phase) && order.size() >= 2u;
    }

    uint32_t swizzle_bits() const { return detail::floor_log2(max_phase); }

    uint64_t min_row_elems() const {
        return static_cast<uint64_t>(vec) * static_cast<uint64_t>(max_phase);
    }

    // Ensures XOR-permuted columns never bleed into adjacent rows.
    bool is_compatible_with_row(int64_t leading_dim_elems) const {
        if (!is_valid() || leading_dim_elems <= 0) return false;
        const uint64_t ld = static_cast<uint64_t>(leading_dim_elems);
        return ld >= min_row_elems() && (ld % min_row_elems()) == 0u;
    }

    // Derives the exact conflict-free (vec, per_phase, max_phase) for a 2D tile row.
    // Automatically scales per_phase up when row_bytes < bank_line_bytes (e.g., 32B/64B
    // tiles on CDNA1 BF16 block_k=16 or A100/CDNA2 FP16 block_k=32).
    static TritonSwizzleSpec from_tile(int64_t leading_dim_elems,
                                       uint32_t elem_bytes,
                                       uint32_t num_banks = 32u,
                                       uint32_t bank_width_bytes = 4u,
                                       uint32_t vec_bytes = 16u,
                                       uint32_t max_swizzle_bits = 3u) {
        if (leading_dim_elems <= 0 || elem_bytes == 0u || num_banks == 0u || bank_width_bytes == 0u) {
            return {};
        }
        const uint32_t eff_elem = std::max(1u, elem_bytes);
        uint32_t v = static_cast<uint32_t>(detail::floor_pow2(std::max<uint32_t>(1u, vec_bytes / eff_elem)));
        const uint64_t ld = static_cast<uint64_t>(leading_dim_elems);
        if (v > ld) v = static_cast<uint32_t>(std::max<uint64_t>(1u, detail::floor_pow2(ld)));
        while (v > 1u && (ld % v) != 0u) v >>= 1u;

        const uint64_t row_bytes = ld * eff_elem;
        const uint64_t line_bytes = static_cast<uint64_t>(num_banks) * bank_width_bytes;
        const uint64_t eff_vec_bytes = static_cast<uint64_t>(v) * eff_elem;
        const uint32_t per_p = (row_bytes >= line_bytes)
            ? 1u
            : static_cast<uint32_t>(std::max<uint64_t>(1u, detail::ceil_pow2((line_bytes + row_bytes - 1u) / row_bytes)));

        const uint32_t hw_cap_bits = (line_bytes > eff_vec_bytes)
            ? detail::floor_log2(line_bytes / std::max<uint64_t>(1u, eff_vec_bytes))
            : 0u;
        uint32_t max_p = uint32_t{1} << std::min(max_swizzle_bits, hw_cap_bits);
        while (max_p > 1u && (ld < static_cast<uint64_t>(v) * max_p ||
                              (ld % (static_cast<uint64_t>(v) * max_p)) != 0u)) {
            max_p >>= 1u;
        }
        return {v, per_p, max_p, {1u, 0u}};
    }

    // Converts a Triton NVMMASharedEncodingAttr / CUTLASS GMMA atom width into Triton swizzle params.
    static TritonSwizzleSpec from_nvmma_mode(NvmmaSwizzleMode mode, uint32_t elem_bytes) {
        if (!detail::is_power_of_two(elem_bytes) || elem_bytes > 16u) {
            throw std::invalid_argument("elem_bytes must be a power of two in [1, 16]");
        }
        const uint32_t v = 16u / elem_bytes;
        const uint32_t b = nvmma_swizzle_bits(mode);
        const uint32_t max_p = uint32_t{1} << b;
        const uint32_t per_p = uint32_t{1} << (3u - b); // 128B / swizzlingByteWidth
        return {v, per_p, max_p, {1u, 0u}};
    }

    // Converts to an exact equivalent CuTe Swizzle<B, M, S> for power-of-two leading_dim_elems.
    SwizzleDescriptor to_cute_swizzle(int64_t leading_dim_elems) const {
        if (!is_compatible_with_row(leading_dim_elems)) {
            throw std::invalid_argument("TritonSwizzleSpec is incompatible with leading_dim_elems");
        }
        const uint64_t ld = static_cast<uint64_t>(leading_dim_elems);
        if (!detail::is_power_of_two(ld)) {
            throw std::invalid_argument("CuTe Swizzle<B,M,S> requires a power-of-two leading_dim");
        }
        const uint32_t b = detail::floor_log2(max_phase);
        if (b == 0u) return SwizzleDescriptor::identity();
        const uint32_t m = detail::floor_log2(vec);
        const int32_t s = static_cast<int32_t>(detail::floor_log2(ld) + detail::floor_log2(per_phase)) -
                          static_cast<int32_t>(m);
        SwizzleDescriptor desc{b, m, s};
        if (!desc.is_valid()) {
            throw std::invalid_argument("Resulting SwizzleDescriptor violates CuTe validity constraints");
        }
        return desc;
    }

    // Builds an explicit 2D AffineMap (works for any leading_dim multiple of vec * max_phase).
    AffineMap to_affine_map(int64_t leading_dim_elems) const {
        if (!is_compatible_with_row(leading_dim_elems)) {
            throw std::invalid_argument("TritonSwizzleSpec is incompatible with leading_dim_elems");
        }
        if (max_phase == 1u) return AffineMap::make_row_major_2d(leading_dim_elems);
        auto row_group = (per_phase == 1u)
            ? AffineExpr::dim(0)
            : AffineExpr::floor_div(AffineExpr::dim(0), static_cast<int64_t>(per_phase));
        auto phase = AffineExpr::mod(row_group, static_cast<int64_t>(max_phase));
        auto col_vec = AffineExpr::floor_div(AffineExpr::dim(1), static_cast<int64_t>(vec));
        auto col_rem = AffineExpr::mod(AffineExpr::dim(1), static_cast<int64_t>(vec));
        auto swizzled_col = AffineExpr::add(
            AffineExpr::mul(AffineExpr::bit_xor(col_vec, phase), AffineExpr::constant(static_cast<int64_t>(vec))),
            col_rem);
        auto linear = AffineExpr::add(
            AffineExpr::mul(AffineExpr::dim(0), AffineExpr::constant(leading_dim_elems)), swizzled_col);
        return AffineMap(2, 0, {linear});
    }

    std::string to_string() const {
        return "#ttg.swizzled_shared<vec=" + std::to_string(vec) +
               ", perPhase=" + std::to_string(per_phase) +
               ", maxPhase=" + std::to_string(max_phase) + ">";
    }
};

// Runtime CuTe-inspired flat (Shape, Stride, Swizzle) layout.
// Note: Unlike CUTLASS 3.x compile-time nested IntTuple layouts, ATLAS stores flat
// runtime vectors to fit a dynamic C++17 compiler IR. Core algebra (coalesce,
// complement, composition, logical_divide) follows CUTLASS CuTe's colexicographic
// 1D-coordinate convention: index i = sum_k c_k * prod_{j < k} shape[j].
class TensorLayout {
public:
    TensorLayout() = default;

    TensorLayout(std::vector<int64_t> shape, std::vector<int64_t> stride,
                 SwizzleDescriptor swizzle = SwizzleDescriptor::identity())
        : shape_(std::move(shape)), stride_(std::move(stride)), swizzle_(swizzle) {
        if (shape_.size() != stride_.size()) {
            throw std::invalid_argument("TensorLayout shape and stride rank mismatch");
        }
        for (int64_t s : shape_) {
            if (s < 0) throw std::invalid_argument("TensorLayout shape dimensions must be non-negative");
        }
        if (!swizzle_.is_valid()) {
            throw std::invalid_argument("TensorLayout requires a valid SwizzleDescriptor");
        }
    }

    static TensorLayout make_row_major(std::vector<int64_t> shape,
                                       SwizzleDescriptor swz = SwizzleDescriptor::identity()) {
        std::vector<int64_t> stride(shape.size(), 1);
        for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
            stride[static_cast<size_t>(i)] = detail::checked_mul_i64(
                stride[static_cast<size_t>(i + 1)], shape[static_cast<size_t>(i + 1)], "make_row_major");
        }
        return TensorLayout(std::move(shape), std::move(stride), swz);
    }

    static TensorLayout make_col_major(std::vector<int64_t> shape,
                                       SwizzleDescriptor swz = SwizzleDescriptor::identity()) {
        std::vector<int64_t> stride(shape.size(), 1);
        for (size_t i = 1; i < shape.size(); ++i) {
            stride[i] = detail::checked_mul_i64(stride[i - 1], shape[i - 1], "make_col_major");
        }
        return TensorLayout(std::move(shape), std::move(stride), swz);
    }

    static TensorLayout make_identity(std::vector<int64_t> shape) {
        return make_col_major(std::move(shape), SwizzleDescriptor::identity());
    }

    // Mirrors CUTLASS 3.x GMMA/UMMA shared-memory swizzle atom layouts (8 rows x atom_width).
    static TensorLayout make_nvmma_smem_atom(NvmmaSwizzleMode mode, uint32_t elem_bytes,
                                             bool k_major = true) {
        auto swz = SwizzleDescriptor::from_nvmma_mode(mode, elem_bytes);
        const uint32_t atom_bytes = (mode == NvmmaSwizzleMode::kNone) ? 16u : static_cast<uint32_t>(mode);
        const int64_t atom_elems = static_cast<int64_t>(atom_bytes / elem_bytes);
        if (k_major) {
            return make_row_major({8, atom_elems}, swz);
        }
        return make_col_major({atom_elems, 8}, swz);
    }

    const std::vector<int64_t>& shape() const { return shape_; }
    const std::vector<int64_t>& stride() const { return stride_; }
    const SwizzleDescriptor& swizzle() const { return swizzle_; }
    size_t rank() const { return shape_.size(); }

    TensorLayout without_swizzle() const { return TensorLayout(shape_, stride_, SwizzleDescriptor::identity()); }
    TensorLayout with_swizzle(SwizzleDescriptor swz) const { return TensorLayout(shape_, stride_, swz); }

    bool is_empty() const { return size() == 0; }

    int64_t size() const {
        if (shape_.empty()) return 0;
        int64_t prod = 1;
        for (int64_t s : shape_) {
            if (s == 0) return 0;
            prod = detail::checked_mul_i64(prod, s, "TensorLayout::size");
        }
        return prod;
    }

    int64_t min_linear_offset() const {
        if (is_empty()) return 0;
        int64_t min_idx = 0;
        for (size_t i = 0; i < shape_.size(); ++i) {
            if (shape_[i] > 1 && stride_[i] < 0) {
                min_idx += detail::checked_mul_i64(shape_[i] - 1, stride_[i], "min_linear_offset");
            }
        }
        return min_idx;
    }

    int64_t max_linear_offset() const {
        if (is_empty()) return 0;
        int64_t max_idx = 0;
        for (size_t i = 0; i < shape_.size(); ++i) {
            if (shape_[i] > 1 && stride_[i] > 0) {
                max_idx += detail::checked_mul_i64(shape_[i] - 1, stride_[i], "max_linear_offset");
            }
        }
        return max_idx;
    }

    // Returns flat buffer span required to cover all mapped physical offsets.
    // Accounts for empty/zero-size dimensions, negative strides, and swizzle expansion
    // (never underestimates when an unaligned tile is XOR-swizzled).
    int64_t cosize() const {
        if (is_empty()) return 0;
        const int64_t min_idx = min_linear_offset();
        const int64_t max_idx = max_linear_offset();
        if (swizzle_.is_identity()) {
            return (max_idx - min_idx) + 1;
        }
        if (min_idx < 0) {
            throw std::invalid_argument("Swizzled TensorLayout cannot have negative linear offsets");
        }
        const uint64_t swz_max = swizzle_.max_swizzled_offset(static_cast<uint64_t>(max_idx));
        return static_cast<int64_t>(swz_max) + 1;
    }

    // Returns true iff the unswizzled layout is a bijection onto [0, size() - 1],
    // regardless of mode permutation (row-major, col-major, or transposed).
    bool is_contiguous() const {
        if (is_empty()) return true;
        std::vector<std::pair<int64_t, int64_t>> modes; // (stride, shape)
        for (size_t i = 0; i < shape_.size(); ++i) {
            if (shape_[i] == 1) continue;
            if (stride_[i] <= 0) return false;
            modes.emplace_back(stride_[i], shape_[i]);
        }
        std::sort(modes.begin(), modes.end());
        int64_t expected = 1;
        for (const auto& [st, sh] : modes) {
            if (st != expected) return false;
            expected = detail::checked_mul_i64(expected, sh, "is_contiguous");
        }
        return true;
    }

    // Unpacks a 1D index in CuTe colexicographic order (mode 0 is fastest-varying).
    std::vector<int64_t> idx2crd_1d(int64_t idx) const {
        if (idx < 0 || idx >= size()) {
            throw std::out_of_range("idx2crd_1d index out of range");
        }
        std::vector<int64_t> coords(shape_.size(), 0);
        int64_t rem = idx;
        for (size_t i = 0; i < shape_.size(); ++i) {
            coords[i] = rem % shape_[i];
            rem /= shape_[i];
        }
        return coords;
    }

    // Maps multi-dimensional coordinates to a signed unswizzled linear offset.
    int64_t crd2linear(const std::vector<int64_t>& coords, bool check_bounds = false) const {
        if (coords.size() != stride_.size()) {
            throw std::invalid_argument("crd2idx coordinate rank mismatch");
        }
        int64_t offset = 0;
        for (size_t i = 0; i < coords.size(); ++i) {
            if (check_bounds && (coords[i] < 0 || coords[i] >= shape_[i])) {
                throw std::out_of_range("crd2idx coordinate out of bounds");
            }
            offset += detail::checked_mul_i64(coords[i], stride_[i], "crd2linear");
        }
        return offset;
    }

    // Maps multi-dimensional logical coordinates to a physical (optionally swizzled) offset.
    uint64_t crd2idx(const std::vector<int64_t>& coords, bool check_bounds = false) const {
        const int64_t offset = crd2linear(coords, check_bounds);
        if (offset < 0) {
            throw std::out_of_range("crd2idx produced negative offset");
        }
        return swizzle_.apply(static_cast<uint64_t>(offset));
    }

    // Maps a 1D colexicographic coordinate to a physical (optionally swizzled) offset.
    uint64_t crd2idx_1d(int64_t idx) const { return crd2idx(idx2crd_1d(idx), false); }

    // Strict CuTe coalesce (media/docs/cpp/cute/02_layout_algebra.md):
    // Simplifies modes while preserving L.crd2idx_1d(i) for all 0 <= i < L.size().
    // Merges adjacent (s0, d0), (s1, d1) ONLY when d1 == s0 * d0 (colexicographic).
    // Row-major (M, N):(N, 1) is intentionally NOT fused into (M*N):1; use
    // coalesce_row_major() for lexicographic merging or is_contiguous() for span checks.
    TensorLayout coalesce() const {
        if (shape_.empty()) return *this;
        if (is_empty()) return TensorLayout({0}, {0}, swizzle_);
        std::vector<int64_t> out_sh;
        std::vector<int64_t> out_st;
        for (size_t i = 0; i < shape_.size(); ++i) {
            if (shape_[i] == 1) continue;
            if (!out_sh.empty() &&
                detail::checked_mul_i64(out_st.back(), out_sh.back(), "coalesce") == stride_[i]) {
                out_sh.back() = detail::checked_mul_i64(out_sh.back(), shape_[i], "coalesce");
            } else {
                out_sh.push_back(shape_[i]);
                out_st.push_back(stride_[i]);
            }
        }
        if (out_sh.empty()) return TensorLayout({1}, {0}, swizzle_);
        return TensorLayout(std::move(out_sh), std::move(out_st), swizzle_);
    }

    // Explicit lexicographic (row-major) coalesce preserving C-order 1D indexing.
    // Merges adjacent (s0, d0), (s1, d1) ONLY when d0 == s1 * d1.
    TensorLayout coalesce_row_major() const {
        if (shape_.empty()) return *this;
        if (is_empty()) return TensorLayout({0}, {0}, swizzle_);
        std::vector<int64_t> out_sh;
        std::vector<int64_t> out_st;
        for (size_t i = shape_.size(); i-- > 0;) {
            if (shape_[i] == 1) continue;
            if (!out_sh.empty() &&
                detail::checked_mul_i64(out_st.back(), out_sh.back(), "coalesce_row_major") == stride_[i]) {
                out_sh.back() = detail::checked_mul_i64(out_sh.back(), shape_[i], "coalesce_row_major");
            } else {
                out_sh.push_back(shape_[i]);
                out_st.push_back(stride_[i]);
            }
        }
        if (out_sh.empty()) return TensorLayout({1}, {0}, swizzle_);
        std::reverse(out_sh.begin(), out_sh.end());
        std::reverse(out_st.begin(), out_st.end());
        return TensorLayout(std::move(out_sh), std::move(out_st), swizzle_);
    }

    // CuTe complement(A, cotarget): returns the ordered stride layout filling the gaps
    // left by *this up to at least cotarget elements.
    TensorLayout complement(int64_t cotarget) const {
        if (cotarget <= 0) return TensorLayout({0}, {0});
        std::vector<std::pair<int64_t, int64_t>> modes; // (stride, shape)
        for (size_t i = 0; i < shape_.size(); ++i) {
            if (stride_[i] < 0) {
                throw std::invalid_argument("complement requires non-negative strides");
            }
            if (shape_[i] <= 1 || stride_[i] == 0) continue;
            modes.emplace_back(stride_[i], shape_[i]);
        }
        std::sort(modes.begin(), modes.end());
        std::vector<int64_t> out_sh;
        std::vector<int64_t> out_st;
        int64_t curr_stride = 1;
        for (const auto& [st, sh] : modes) {
            if (st < curr_stride || (st % curr_stride) != 0) {
                throw std::invalid_argument("complement: layout modes overlap or are not divisible");
            }
            const int64_t gap = st / curr_stride;
            if (gap > 1) {
                out_sh.push_back(gap);
                out_st.push_back(curr_stride);
            }
            curr_stride = detail::checked_mul_i64(sh, st, "complement");
        }
        const int64_t rest = (cotarget + curr_stride - 1) / curr_stride;
        if (rest > 1) {
            out_sh.push_back(rest);
            out_st.push_back(curr_stride);
        }
        if (out_sh.empty()) return TensorLayout({1}, {curr_stride});
        return TensorLayout(std::move(out_sh), std::move(out_st));
    }

    // CuTe functional composition (A o B)(i) = A(B(i)) in colexicographic 1D order.
    // Only outer layout A may carry a non-identity swizzle (mirroring CuTe ComposedLayout).
    static TensorLayout composition(const TensorLayout& a, const TensorLayout& b) {
        if (!b.swizzle_.is_identity()) {
            throw std::invalid_argument("composition: inner layout B cannot carry a swizzle");
        }
        if (a.shape_.empty() || b.shape_.empty()) return TensorLayout();
        if (b.is_empty()) return TensorLayout({0}, {0}, a.swizzle_);
        if (a.is_empty()) {
            throw std::invalid_argument("composition: outer layout A is empty while B is non-empty");
        }

        const TensorLayout ac = a.without_swizzle().coalesce();
        std::vector<int64_t> out_sh;
        std::vector<int64_t> out_st;

        for (size_t bi = 0; bi < b.rank(); ++bi) {
            int64_t r_s = b.shape_[bi];
            int64_t r_d = b.stride_[bi];
            if (r_d < 0) {
                throw std::invalid_argument("composition: inner layout B requires non-negative strides");
            }
            if (r_s == 1) {
                out_sh.push_back(1);
                out_st.push_back(0);
                continue;
            }
            if (r_d == 0) {
                out_sh.push_back(r_s);
                out_st.push_back(0);
                continue;
            }
            bool done = false;
            for (size_t ai = 0; ai + 1 < ac.rank(); ++ai) {
                const int64_t a_s = ac.shape_[ai];
                const int64_t a_d = ac.stride_[ai];
                int64_t next_a_s = 1;
                int64_t next_r_d = 1;
                if ((a_s % r_d) == 0) {
                    next_a_s = a_s / r_d;
                    next_r_d = 1;
                } else if ((r_d % a_s) == 0) {
                    next_a_s = 1;
                    next_r_d = r_d / a_s;
                } else {
                    throw std::invalid_argument(
                        "composition: stride of B is not compatible (divisible) with shape of A");
                }
                if (next_a_s > 1) {
                    const int64_t take = std::min(r_s, next_a_s);
                    if (r_s > next_a_s && (r_s % next_a_s) != 0) {
                        throw std::invalid_argument(
                            "composition: shape of B is not divisible across mode boundary of A");
                    }
                    out_sh.push_back(take);
                    out_st.push_back(detail::checked_mul_i64(a_d, r_d, "composition"));
                    r_s /= take;
                    if (r_s == 1) {
                        done = true;
                        break;
                    }
                }
                r_d = next_r_d;
            }
            if (!done) {
                const int64_t a_d = ac.stride_.back();
                out_sh.push_back(r_s);
                out_st.push_back(detail::checked_mul_i64(a_d, r_d, "composition"));
            }
        }
        return TensorLayout(std::move(out_sh), std::move(out_st), a.swizzle_);
    }

    // Concatenates two layouts' modes side by side (CuTe make_layout(a, b)).
    static TensorLayout concat(const TensorLayout& a, const TensorLayout& b) {
        std::vector<int64_t> sh = a.shape_;
        std::vector<int64_t> st = a.stride_;
        sh.insert(sh.end(), b.shape_.begin(), b.shape_.end());
        st.insert(st.end(), b.stride_.begin(), b.stride_.end());
        return TensorLayout(std::move(sh), std::move(st), a.swizzle_);
    }

    // CuTe logical_divide(L, T) = composition(L, concat(T, complement(T, size(coalesce(L))))).
    TensorLayout logical_divide(const TensorLayout& tiler) const {
        if (!tiler.swizzle_.is_identity()) {
            throw std::invalid_argument("logical_divide: tiler cannot carry a swizzle");
        }
        if (shape_.empty()) return *this;
        const TensorLayout comp = tiler.complement(coalesce().size());
        return composition(*this, concat(tiler, comp));
    }

    // Splits `mode` into (tile_size, ceil(shape[mode] / tile_size)).
    // Rejects non-divisible extents unless allow_padding == true (caller must predicate tail).
    TensorLayout logical_divide_mode(size_t mode, int64_t tile_size, bool allow_padding = false) const {
        if (mode >= shape_.size()) throw std::out_of_range("logical_divide_mode: mode out of range");
        if (tile_size <= 0) throw std::invalid_argument("logical_divide_mode: tile_size must be positive");
        if (!allow_padding && (shape_[mode] % tile_size) != 0) {
            throw std::invalid_argument(
                "logical_divide_mode: mode extent is not divisible by tile_size (pass allow_padding=true)");
        }
        const int64_t outer = (shape_[mode] + tile_size - 1) / tile_size;
        std::vector<int64_t> sh;
        std::vector<int64_t> st;
        sh.reserve(shape_.size() + 1);
        st.reserve(stride_.size() + 1);
        for (size_t i = 0; i < shape_.size(); ++i) {
            if (i == mode) {
                sh.push_back(tile_size);
                sh.push_back(outer);
                st.push_back(stride_[i]);
                st.push_back(detail::checked_mul_i64(stride_[i], tile_size, "logical_divide_mode"));
            } else {
                sh.push_back(shape_[i]);
                st.push_back(stride_[i]);
            }
        }
        return TensorLayout(std::move(sh), std::move(st), swizzle_);
    }

    // Splits mode 0 into (tile_size, outer_tiles). Backward-compatible wrapper.
    TensorLayout logical_divide_mode0(int64_t tile_size, bool allow_padding = false) const {
        if (shape_.empty()) return *this;
        return logical_divide_mode(0, tile_size, allow_padding);
    }

    // Multi-mode tiling mirroring CuTe zipped_divide: emits all inner tile modes first,
    // followed by all outer tile-coordinate modes.
    TensorLayout zipped_divide(const std::vector<int64_t>& tile_shape, bool allow_padding = false) const {
        if (tile_shape.size() != shape_.size()) {
            throw std::invalid_argument("zipped_divide: tile_shape rank mismatch");
        }
        std::vector<int64_t> inner_sh, inner_st, outer_sh, outer_st;
        inner_sh.reserve(shape_.size());
        inner_st.reserve(shape_.size());
        outer_sh.reserve(shape_.size());
        outer_st.reserve(shape_.size());
        for (size_t i = 0; i < shape_.size(); ++i) {
            if (tile_shape[i] <= 0) {
                throw std::invalid_argument("zipped_divide: tile_shape extents must be positive");
            }
            if (!allow_padding && (shape_[i] % tile_shape[i]) != 0) {
                throw std::invalid_argument("zipped_divide: extent not divisible by tile_shape");
            }
            inner_sh.push_back(tile_shape[i]);
            inner_st.push_back(stride_[i]);
            outer_sh.push_back((shape_[i] + tile_shape[i] - 1) / tile_shape[i]);
            outer_st.push_back(detail::checked_mul_i64(stride_[i], tile_shape[i], "zipped_divide"));
        }
        inner_sh.insert(inner_sh.end(), outer_sh.begin(), outer_sh.end());
        inner_st.insert(inner_st.end(), outer_st.begin(), outer_st.end());
        return TensorLayout(std::move(inner_sh), std::move(inner_st), swizzle_);
    }

    // Bridges this layout (including XOR swizzle) into an AffineMap for IR passes and
    // bank-conflict analysis.
    AffineMap to_affine_map() const {
        AffineExpr linear = AffineExpr::constant(0);
        for (size_t i = 0; i < stride_.size(); ++i) {
            auto term = AffineExpr::mul(AffineExpr::dim(static_cast<int64_t>(i)),
                                        AffineExpr::constant(stride_[i]));
            linear = AffineExpr::add(linear, term);
        }
        return AffineMap(static_cast<unsigned>(rank()), 0u, {swizzle_.apply_to_affine(linear)});
    }

    std::string to_string() const {
        auto fmt = [](const std::vector<int64_t>& v) {
            std::string s = "(";
            for (size_t i = 0; i < v.size(); ++i) {
                if (i > 0) s += ",";
                s += std::to_string(v[i]);
            }
            return s + ")";
        };
        std::string out = fmt(shape_) + ":" + fmt(stride_);
        if (!swizzle_.is_identity()) out = swizzle_.to_string() + " o " + out;
        return out;
    }

    bool operator==(const TensorLayout& o) const {
        return shape_ == o.shape_ && stride_ == o.stride_ && swizzle_ == o.swizzle_;
    }
    bool operator!=(const TensorLayout& o) const { return !(*this == o); }

private:
    std::vector<int64_t> shape_;
    std::vector<int64_t> stride_;
    SwizzleDescriptor swizzle_; // defaults to identity Swizzle<0,0,0>
};

} // namespace atlas::ir::affine
