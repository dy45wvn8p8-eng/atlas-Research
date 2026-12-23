#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace atlas::generated {

// Static metadata describing one materialized GEMM kernel specialization in generated/.
struct GeneratedKernelEntry {
    const char* name;
    const char* target;
    const char* arch;
    const char* vendor;
    const char* dtype;
    const char* layout;
    const char* epilogue;
    const char* scheduler;
    const char* sharding;
    uint16_t block_m;
    uint16_t block_n;
    uint16_t block_k;
    uint8_t stages;
    uint8_t swizzle_bits;
    uint8_t cluster_m;
    uint8_t split_k;
    uint32_t smem_bytes;
    uint32_t tmem_bytes;
    const char* source_path;
};

// Queryable catalog of all materialized multi-target GEMM kernel instantiations.
class KernelLibrary {
public:
    static const KernelLibrary& instance();

    size_t total_kernels() const { return entries_.size(); }
    const std::vector<GeneratedKernelEntry>& all_entries() const { return entries_; }

    // Filters materialized kernels matching target, dtype, epilogue, and optional sharding.
    std::vector<const GeneratedKernelEntry*> query(const std::string& target,
                                                   const std::string& dtype = "",
                                                   const std::string& epilogue = "",
                                                   const std::string& sharding = "") const;

    // Selects the best-fit materialized kernel for a given problem geometry and target.
    const GeneratedKernelEntry* select_best(const std::string& target,
                                            const std::string& dtype,
                                            const std::string& layout,
                                            const std::string& epilogue,
                                            const std::string& sharding,
                                            int64_t m, int64_t n, int64_t k) const;

private:
    KernelLibrary();
    std::vector<GeneratedKernelEntry> entries_;
};

// Per-target shard registration hooks populated by generated/manifest/registry_*.cpp.
void register_a100_kernels(std::vector<GeneratedKernelEntry>& out);
void register_h100_kernels(std::vector<GeneratedKernelEntry>& out);
void register_h200_kernels(std::vector<GeneratedKernelEntry>& out);
void register_b200_kernels(std::vector<GeneratedKernelEntry>& out);
void register_cdna1_kernels(std::vector<GeneratedKernelEntry>& out);
void register_cdna2_kernels(std::vector<GeneratedKernelEntry>& out);
void register_cdna3_kernels(std::vector<GeneratedKernelEntry>& out);

} // namespace atlas::generated
