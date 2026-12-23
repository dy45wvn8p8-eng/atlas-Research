#include <cassert>
#include <set>
#include <stdexcept>
#include <vector>
#include "ir/affine/affine_expr.h"
#include "ir/affine/affine_map.h"
#include "ir/affine/layout_algebra.h"
#include "ir/tensor/epilogue_tree.h"

namespace {

template <typename Fn>
void expect_throws_invalid(Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

template <typename Fn>
void expect_throws_oor(Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::out_of_range&) {
        threw = true;
    }
    assert(threw);
}

} // namespace

int main() {
    using namespace atlas::ir;
    using namespace atlas::ir::affine;

    // 1. Verify algebraic constant folding and identity elimination.
    auto simplified = AffineExpr::add(
        AffineExpr::mul(AffineExpr::dim(0), AffineExpr::constant(1)),
        AffineExpr::constant(0));
    assert(simplified.kind() == AffineExprKind::kDim && simplified.value() == 0);

    auto row_map = AffineMap::make_row_major_2d(64);
    assert(row_map.evaluate({3, 12})[0] == 3 * 64 + 12);

    // 2. Verify SwizzleDescriptor defaults, signed shifts, validation, and involution.
    {
        SwizzleDescriptor def;
        assert(def.is_identity() && def.bits == 0 && def.base == 0 && def.shift == 0);
        TensorLayout default_layout;
        assert(default_layout.swizzle().is_identity());

        SwizzleDescriptor swz_pos{3, 3, 3};
        assert(swz_pos.is_valid() && swz_pos.is_involution());
        assert(swz_pos.period_span() == 512 && swz_pos.closed_block_span() == 64);
        for (uint64_t x = 0; x < 1024; ++x) {
            assert(swz_pos.apply(swz_pos.apply(x)) == x);
        }

        // Negative shift (CuTe left-shift swizzle): XORs bits [3..4] into [6..7].
        SwizzleDescriptor swz_neg{2, 3, -3};
        assert(swz_neg.is_valid() && swz_neg.is_involution());
        assert(swz_neg.apply(8) == (8u ^ 64u));
        for (uint64_t x = 0; x < 512; ++x) {
            assert(swz_neg.apply(swz_neg.apply(x)) == x);
        }

        // Overlapping bitfields (abs(shift) < bits) violate CuTe involution invariant.
        SwizzleDescriptor overlap{3, 3, 1};
        assert(!overlap.is_valid());
        expect_throws_invalid([&] { (void)overlap.apply(16); });

        // Yet GF(2) audit (adapted from Triton LinearLayout) proves overlap is still bijective
        // (upper-triangular over F_2) while failing the involution check!
        auto gf2_overlap = overlap.to_gf2_map(8);
        assert(gf2_overlap.is_bijective() && !gf2_overlap.is_involution());
        auto gf2_pos = swz_pos.to_gf2_map(10);
        assert(gf2_pos.is_bijective() && gf2_pos.is_involution());
        assert(gf2_pos.apply(0x148) == swz_pos.apply(0x148));

        // Large shifts must fail safely instead of invoking UB.
        SwizzleDescriptor huge{64, 0, 64};
        assert(!huge.is_valid() && !huge.has_safe_bit_range());
        SwizzleDescriptor over63{4, 30, 30};
        assert(!over63.is_valid());
        expect_throws_invalid([&] { (void)over63.apply(0); });

        // Verify exact max_swizzled_offset across non-aligned boundaries against brute force.
        for (const auto& s : std::vector<SwizzleDescriptor>{{3, 3, 3}, {2, 3, 3}, {1, 3, 3}, {2, 3, 4}}) {
            uint64_t brute = 0;
            for (uint64_t m = 0; m < 600; ++m) {
                brute = std::max(brute, s.apply(m));
                assert(s.max_swizzled_offset(m) == brute);
            }
        }
        // Negative shift bound must never underestimate.
        uint64_t brute_neg = 0;
        for (uint64_t m = 0; m < 300; ++m) {
            brute_neg = std::max(brute_neg, swz_neg.apply(m));
            assert(swz_neg.max_swizzled_offset(m) >= brute_neg);
        }
        assert(swz_neg.max_swizzled_offset(7) == 7);
        assert(swz_neg.max_swizzled_offset(255) == 255);
    }

    // 3. Verify TritonSwizzleSpec <-> NvmmaSwizzleMode <-> SwizzleDescriptor <-> AffineMap equivalence
    //    across all 7 ATLAS tile geometries (including narrow 32B/64B rows).
    {
        struct Case {
            int64_t ld;
            uint32_t elem_bytes;
            uint32_t expect_vec;
            uint32_t expect_per_phase;
            uint32_t expect_max_phase;
            SwizzleDescriptor expect_swz;
        };
        const std::vector<Case> cases = {
            {16, 2, 8, 4, 2, {1, 3, 3}},  // CDNA1 BF16 32B (SW32)
            {32, 2, 8, 2, 4, {2, 3, 3}},  // A100/CDNA2/CDNA3 FP16 64B (SW64)
            {64, 2, 8, 1, 8, {3, 3, 3}},  // H100/H200/B200 FP16 128B (SW128)
            {128, 2, 8, 1, 8, {3, 3, 4}}, // Wide FP16 256B
            {64, 1, 16, 2, 4, {2, 4, 3}}, // CDNA3 FP8 64B (SW64)
            {128, 1, 16, 1, 8, {3, 4, 3}},// H100/B200 FP8 128B (SW128)
            {32, 4, 4, 1, 8, {3, 2, 3}},  // FP32 128B (SW128)
        };
        for (const auto& c : cases) {
            auto spec = TritonSwizzleSpec::from_tile(c.ld, c.elem_bytes);
            assert(spec.vec == c.expect_vec);
            assert(spec.per_phase == c.expect_per_phase);
            assert(spec.max_phase == c.expect_max_phase);
            assert(spec.is_compatible_with_row(c.ld));
            auto cute_swz = spec.to_cute_swizzle(c.ld);
            assert(cute_swz == c.expect_swz);

            auto layout = TensorLayout::make_row_major({16, c.ld}, cute_swz);
            auto triton_map = spec.to_affine_map(c.ld);
            auto layout_map = layout.to_affine_map();
            for (int64_t r = 0; r < 16; ++r) {
                std::set<int64_t> row_slots;
                for (int64_t col = 0; col < c.ld; ++col) {
                    int64_t idx_t = triton_map.evaluate({r, col})[0];
                    int64_t idx_l = static_cast<int64_t>(layout.crd2idx({r, col}, true));
                    int64_t idx_a = layout_map.evaluate({r, col})[0];
                    assert(idx_t == idx_l && idx_l == idx_a);
                    // Must NEVER spill into another row!
                    assert(idx_t >= r * c.ld && idx_t < (r + 1) * c.ld);
                    row_slots.insert(idx_t);
                }
                assert(static_cast<int64_t>(row_slots.size()) == c.ld);
            }
            // Verify 8-row 128-bit phase hits all 32 distinct banks (1-way conflict-free).
            std::set<int64_t> banks;
            for (int64_t r = 0; r < 8; ++r) {
                int64_t idx = triton_map.evaluate({r, 0})[0];
                int64_t base_word = (idx * static_cast<int64_t>(c.elem_bytes)) / 4;
                for (int64_t w = 0; w < 4; ++w) banks.insert((base_word + w) % 32);
            }
            assert(banks.size() == 32);
        }

        // Verify NVMMAShared / CUTLASS GMMA byte-atom conversion.
        assert(select_nvmma_swizzle_mode(128) == NvmmaSwizzleMode::kSwizzle128B);
        assert(select_nvmma_swizzle_mode(64) == NvmmaSwizzleMode::kSwizzle64B);
        assert(select_nvmma_swizzle_mode(32) == NvmmaSwizzleMode::kSwizzle32B);
        assert(select_nvmma_swizzle_mode(16) == NvmmaSwizzleMode::kNone);
        assert(SwizzleDescriptor::from_nvmma_mode(NvmmaSwizzleMode::kSwizzle128B, 2) == (SwizzleDescriptor{3, 3, 3}));
        assert(SwizzleDescriptor::from_nvmma_mode(NvmmaSwizzleMode::kSwizzle64B, 2) == (SwizzleDescriptor{2, 3, 3}));
        assert(SwizzleDescriptor::from_nvmma_mode(NvmmaSwizzleMode::kSwizzle32B, 2) == (SwizzleDescriptor{1, 3, 3}));
        auto atom = TensorLayout::make_nvmma_smem_atom(NvmmaSwizzleMode::kSwizzle128B, 2);
        assert(atom.shape() == (std::vector<int64_t>{8, 64}) && atom.swizzle() == (SwizzleDescriptor{3, 3, 3}));
    }

    // 4. Verify strict CuTe TensorLayout coalesce, coalesce_row_major, is_contiguous, cosize, validation.
    {
        auto row = TensorLayout::make_row_major({128, 64}, SwizzleDescriptor{3, 3, 3});
        assert(row.size() == 128 * 64 && row.cosize() == 128 * 64);
        assert(row.is_contiguous());
        // Strict CuTe coalesce preserves colexicographic 1D mapping -> row-major stays rank 2!
        auto row_c = row.coalesce();
        assert(row_c.rank() == 2 && row_c.shape() == (std::vector<int64_t>{128, 64}));
        // Explicit row-major coalesce merges row-major modes into rank 1.
        auto row_rm_c = row.coalesce_row_major();
        assert(row_rm_c.rank() == 1 && row_rm_c.size() == 128 * 64);

        // Col-major merges to rank 1 under strict CuTe coalesce.
        auto col = TensorLayout::make_col_major({128, 64});
        auto col_c = col.coalesce();
        assert(col_c.rank() == 1 && col_c.size() == 128 * 64 && col_c.stride()[0] == 1);

        // Mixed 3D layout must NOT merge across incompatible directions.
        TensorLayout mixed({2, 3, 4}, {3, 1, 6});
        assert(mixed.is_contiguous());
        auto mixed_c = mixed.coalesce();
        assert(mixed_c.rank() == 3);
        for (int64_t i = 0; i < mixed.size(); ++i) {
            assert(mixed.crd2idx_1d(i) == mixed_c.crd2idx_1d(i));
        }

        // Adjacent stride-0 broadcast modes fuse, matching CuTe.
        TensorLayout bcast({4, 1, 3}, {0, 99, 0});
        assert(bcast.coalesce() == TensorLayout({12}, {0}));
        assert(TensorLayout({1, 1}, {5, 1}).coalesce() == TensorLayout({1}, {0}));

        // Zero-size and negative-stride cosize.
        assert(TensorLayout({0, 64}, {64, 1}).size() == 0);
        assert(TensorLayout({0, 64}, {64, 1}).cosize() == 0);
        assert(TensorLayout({0, 64}, {64, 1}).coalesce() == TensorLayout({0}, {0}));
        assert(TensorLayout({4}, {-2}).cosize() == 7); // offsets 0, -2, -4, -6 -> span 7

        // Unaligned swizzled layout cosize must include swizzle expansion.
        TensorLayout unaligned({72}, {1}, SwizzleDescriptor{3, 3, 3}); // linear 0..71, apply(71) = 79
        assert(unaligned.cosize() == 80);
        for (int64_t i = 0; i < 72; ++i) {
            assert(static_cast<int64_t>(unaligned.crd2idx({i}, true)) < unaligned.cosize());
        }

        // Rank mismatch & out-of-bounds validation.
        expect_throws_invalid([] { TensorLayout({4, 4}, {4}); });
        expect_throws_invalid([] { TensorLayout({-1, 4}, {4, 1}); });
        expect_throws_invalid([&] { (void)row.crd2idx({0}); });
        expect_throws_oor([&] { (void)row.crd2idx({128, 0}, true); });
        expect_throws_oor([] { (void)TensorLayout({4}, {-1}).crd2idx({1}); });
    }

    // 5. Verify CuTe complement, composition, logical_divide, and zipped_divide.
    {
        // Canonical examples from CUTLASS media/docs/cpp/cute/02_layout_algebra.md.
        assert(TensorLayout({4}, {1}).complement(24) == TensorLayout({6}, {4}));
        assert(TensorLayout({6}, {4}).complement(24) == TensorLayout({4}, {1}));
        assert(TensorLayout({4}, {2}).complement(24) == TensorLayout({2, 3}, {1, 8}));
        assert(TensorLayout({4}, {1}).complement(10) == TensorLayout({3}, {4}));

        TensorLayout a({6, 2}, {8, 2});
        TensorLayout b({4, 3}, {3, 1});
        TensorLayout ab = TensorLayout::composition(a, b);
        assert(ab == TensorLayout({2, 2, 3}, {24, 2, 8}));
        for (int64_t i = 0; i < b.size(); ++i) {
            int64_t bi = static_cast<int64_t>(b.crd2idx_1d(i));
            assert(ab.crd2idx_1d(i) == a.crd2idx_1d(bi));
        }

        // Swizzle allowed on outer A only, rejected on inner B.
        TensorLayout a_swz = TensorLayout::make_col_major({64, 8}, SwizzleDescriptor{3, 3, 3});
        TensorLayout ab_swz = TensorLayout::composition(a_swz, TensorLayout({8, 64}, {64, 1}));
        for (int64_t i = 0; i < 512; ++i) {
            assert(ab_swz.crd2idx_1d(i) == a_swz.crd2idx_1d(static_cast<int64_t>((i % 8) * 64 + (i / 8))));
        }
        expect_throws_invalid([&] {
            (void)TensorLayout::composition(a, TensorLayout({4}, {1}, SwizzleDescriptor{1, 1, 1}));
        });
        expect_throws_invalid([] {
            (void)TensorLayout::composition(TensorLayout({4, 6}, {6, 1}), TensorLayout({8}, {3}));
        });

        // logical_divide (CuTe tiler) & mode-specific divide with strict divisibility.
        auto row = TensorLayout::make_row_major({128, 64}, SwizzleDescriptor{3, 3, 3});
        auto tiled0 = row.logical_divide_mode0(32);
        assert(tiled0.shape() == (std::vector<int64_t>{32, 4, 64}));
        assert(tiled0.stride() == (std::vector<int64_t>{64, 2048, 1}));
        expect_throws_invalid([&] { (void)row.logical_divide_mode(0, 30); });
        auto padded = row.logical_divide_mode(0, 30, /*allow_padding=*/true);
        assert(padded.shape() == (std::vector<int64_t>{30, 5, 64}));

        auto tiled1 = row.logical_divide_mode(1, 16);
        assert(tiled1.shape() == (std::vector<int64_t>{128, 16, 4}));

        auto zipped = row.zipped_divide({32, 16});
        assert(zipped.shape() == (std::vector<int64_t>{32, 16, 4, 4}));
        assert(zipped.crd2idx({5, 7, 2, 3}, true) == row.crd2idx({2 * 32 + 5, 3 * 16 + 7}, true));

        TensorLayout div = TensorLayout({4, 2, 3}, {2, 1, 8}).logical_divide(TensorLayout({4}, {2}));
        assert(div.size() == 24);
    }

    // 6. Verify EVT scalar evaluation for BiasReLU + collective signal flag.
    auto evt = tensor::EpilogueVisitorTree::from_epilogue(tensor::EpilogueKind::kBiasReLU, 1.0, 0.0, true);
    assert(evt.has_collective_signal());
    assert(evt.evaluate_scalar(-2.0, 0.0, 0.5) == 0.0);
    assert(evt.evaluate_scalar(2.0, 0.0, 0.5) == 2.5);
    return 0;
}
