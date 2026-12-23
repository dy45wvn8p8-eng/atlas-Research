#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include "compiler/optimization/pass_manager.h"
#include "ir/affine/affine_ops.h"
#include "ir/gpu/gpu_ops.h"

namespace atlas::compiler::analysis {

// Evaluates worst-case bank conflict ways for a 128-bit ldmatrix/ds_read_b128 8-row warp phase.
BankConflictReport analyze_bank_conflicts(const ir::affine::AffineMap& map,
                                          uint32_t elem_bytes,
                                          uint32_t num_banks,
                                          uint32_t bank_width_bytes,
                                          uint32_t sample_lanes) {
    BankConflictReport report;
    if (map.results().empty() || num_banks == 0 || bank_width_bytes == 0) return report;

    // An 8-thread 128-bit transaction issues 8 * 4 = 32 words simultaneously across 32 banks.
    const uint32_t words_per_thread = 16u / bank_width_bytes;
    const uint32_t phase_threads = std::min(sample_lanes, std::max(1u, num_banks / std::max(1u, words_per_thread)));
    std::unordered_map<uint32_t, std::unordered_set<uint64_t>> bank_to_words;

    for (uint32_t t = 0; t < phase_threads; ++t) {
        auto idx = map.evaluate({static_cast<int64_t>(t), 0});
        uint64_t base_byte = static_cast<uint64_t>(std::max<int64_t>(0, idx[0])) * std::max(1u, elem_bytes);
        uint64_t base_word = base_byte / bank_width_bytes;
        for (uint32_t w = 0; w < words_per_thread; ++w) {
            uint64_t word = base_word + w;
            uint32_t bank = static_cast<uint32_t>(word % num_banks);
            bank_to_words[bank].insert(word);
        }
    }

    uint32_t max_ways = 1;
    for (const auto& kv : bank_to_words) {
        max_ways = std::max(max_ways, static_cast<uint32_t>(kv.second.size()));
    }
    report.baseline_conflict_ways = max_ways;
    report.swizzled_conflict_ways = max_ways;
    report.conflict_free = (max_ways <= 1);
    return report;
}

// Scans shared/LDS affine loads in a region and returns the maximum detected bank conflict factor.
uint32_t detect_bank_conflicts(const ir::Region& region) {
    uint32_t worst = 1;
    for (const auto& op : region.ops()) {
        if (auto* load = dynamic_cast<const ir::affine::AffineLoadOp*>(op.get())) {
            if (load->has_attr("shared_access")) {
                uint32_t elem_bytes = static_cast<uint32_t>(load->get_attr_or<int64_t>("elem_bytes", 2));
                auto r = analyze_bank_conflicts(load->index_map(), elem_bytes);
                worst = std::max(worst, r.baseline_conflict_ways);
            }
        }
        for (const ir::Region* child : op->nested_regions()) {
            if (child) worst = std::max(worst, detect_bank_conflicts(*child));
        }
    }
    return worst;
}

} // namespace atlas::compiler::analysis
