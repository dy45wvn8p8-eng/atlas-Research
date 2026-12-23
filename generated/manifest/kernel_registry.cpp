#include <algorithm>
#include <cmath>
#include "generated/manifest/kernel_registry.h"

namespace atlas::generated {

KernelLibrary::KernelLibrary() {
    entries_.reserve(12000);
    register_a100_kernels(entries_);
    register_h100_kernels(entries_);
    register_h200_kernels(entries_);
    register_b200_kernels(entries_);
    register_cdna1_kernels(entries_);
    register_cdna2_kernels(entries_);
    register_cdna3_kernels(entries_);
}

const KernelLibrary& KernelLibrary::instance() {
    static const KernelLibrary lib;
    return lib;
}

std::vector<const GeneratedKernelEntry*> KernelLibrary::query(const std::string& target,
                                                              const std::string& dtype,
                                                              const std::string& epilogue,
                                                              const std::string& sharding) const {
    std::vector<const GeneratedKernelEntry*> out;
    for (const auto& e : entries_) {
        if (!target.empty() && target != e.target) continue;
        if (!dtype.empty() && dtype != e.dtype) continue;
        if (!epilogue.empty() && epilogue != e.epilogue) continue;
        if (!sharding.empty() && sharding != e.sharding) continue;
        out.push_back(&e);
    }
    return out;
}

// Heuristic selector ranking materialized GEMM kernels by tile coverage and pipeline depth.
const GeneratedKernelEntry* KernelLibrary::select_best(const std::string& target,
                                                       const std::string& dtype,
                                                       const std::string& layout,
                                                       const std::string& epilogue,
                                                       const std::string& sharding,
                                                       int64_t m, int64_t n, int64_t k) const {
    const GeneratedKernelEntry* best = nullptr;
    double best_score = -1e18;
    for (const auto& e : entries_) {
        if (target != e.target) continue;
        if (!dtype.empty() && dtype != e.dtype) continue;
        if (!layout.empty() && layout != e.layout) continue;
        if (!epilogue.empty() && epilogue != e.epilogue) continue;
        if (!sharding.empty() && sharding != e.sharding) continue;

        double tile_area = static_cast<double>(e.block_m) * e.block_n;
        double pad_penalty = static_cast<double>((m % e.block_m) + (n % e.block_n)) * 0.05;
        double k_bonus = (k >= e.block_k * 4) ? static_cast<double>(e.block_k) * 8.0 : 0.0;
        double score = tile_area + k_bonus + static_cast<double>(e.stages) * 512.0 - pad_penalty;
        if (score > best_score) {
            best_score = score;
            best = &e;
        }
    }
    return best;
}

} // namespace atlas::generated
