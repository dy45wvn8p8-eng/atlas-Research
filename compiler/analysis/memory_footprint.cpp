#include <algorithm>
#include "compiler/optimization/pass_manager.h"
#include "ir/gpu/gpu_ops.h"

namespace atlas::compiler::analysis {

// Computes static shared/LDS memory, TMEM, register pressure, and occupancy for a GEMM tile.
MemoryFootprintReport estimate_memory_footprint(const ir::tensor::GemmSpec& spec,
                                                const scheduling::GemmSchedule& sched,
                                                const backends::TargetInfo& target) {
    MemoryFootprintReport report;
    const uint32_t elem_bytes = std::max<uint32_t>(1u, ir::Type{spec.input_dtype, 1}.byte_size());
    // Targets without native FP8 Tensor/Matrix Cores (A100, CDNA1, CDNA2) upcast FP8 to FP16 on chip.
    const uint32_t staged_bytes =
        (!target.supports_native_fp8 && elem_bytes == 1) ? 2u : elem_bytes;

    const size_t tile_a_bytes = static_cast<size_t>(sched.block_m) * sched.block_k * staged_bytes;
    const size_t tile_b_bytes = static_cast<size_t>(sched.block_n) * sched.block_k * staged_bytes;
    const size_t stage_bytes = ((tile_a_bytes + tile_b_bytes + 127u) / 128u) * 128u;
    const size_t mbarrier_bytes =
        sched.use_tma ? (((static_cast<size_t>(sched.pipeline_stages) * 64u + 127u) / 128u) * 128u) : 0u;

    report.shared_mem_bytes = stage_bytes * std::max(1u, sched.pipeline_stages) + mbarrier_bytes;

    // Blackwell tcgen05 offloads FP32 accumulators from VGPR/registers into dedicated TMEM.
    if (sched.use_tmem && target.tensor_memory_bytes_per_sm > 0) {
        report.tmem_bytes = static_cast<size_t>(sched.block_m) * sched.block_n * 4u;
        report.registers_per_thread = 128;
    } else {
        uint32_t acc_elems_per_thread =
            (sched.block_m * sched.block_n) / std::max(1u, sched.threads_per_block);
        uint32_t consumer_threads = sched.warp_specialized && sched.threads_per_block > 128
                                        ? (sched.threads_per_block - 128)
                                        : sched.threads_per_block;
        acc_elems_per_thread = (sched.block_m * sched.block_n) / std::max(1u, consumer_threads);
        report.registers_per_thread = acc_elems_per_thread + 48;
    }

    const bool smem_ok = report.shared_mem_bytes <= target.max_shared_mem_per_block;
    const bool tmem_ok = report.tmem_bytes <= target.tensor_memory_bytes_per_sm;
    const bool regs_ok = report.registers_per_thread <= target.max_registers_per_thread;
    const bool threads_ok = sched.threads_per_block <= target.max_threads_per_block;
    report.fits_hardware = smem_ok && tmem_ok && regs_ok && threads_ok;

    if (!report.fits_hardware || report.shared_mem_bytes == 0) {
        report.active_blocks_per_cu = 0;
        report.occupancy_ratio = 0.0;
        return report;
    }

    uint32_t blocks_by_smem = static_cast<uint32_t>(target.max_shared_mem_per_block / report.shared_mem_bytes);
    uint32_t blocks_by_regs = target.registers_per_cu /
                              std::max(1u, report.registers_per_thread * sched.threads_per_block);
    uint32_t blocks_by_threads = (target.max_threads_per_block * 2u) / std::max(1u, sched.threads_per_block);
    report.active_blocks_per_cu = std::max(1u, std::min({blocks_by_smem, blocks_by_regs, blocks_by_threads}));
    report.occupancy_ratio = std::min(
        1.0, static_cast<double>(report.active_blocks_per_cu * sched.threads_per_block) /
                 static_cast<double>(target.max_threads_per_block * 2u));
    return report;
}

// Sums shared/LDS bytes across all gpu.alloc operations inside an IR region.
size_t estimate_shared_memory_bytes(const ir::Region& region) {
    size_t total = 0;
    for (const auto& op : region.ops()) {
        if (auto* alloc = dynamic_cast<const ir::gpu::AllocOp*>(op.get())) {
            if (alloc->desc().space == ir::gpu::AddressSpace::kShared) {
                size_t elems = 1;
                for (int64_t d : alloc->desc().shape) elems *= static_cast<size_t>(std::max<int64_t>(1, d));
                total += elems * ir::Type{alloc->desc().element_type, 1}.byte_size();
            }
        }
        for (const ir::Region* child : op->nested_regions()) {
            if (child) total += estimate_shared_memory_bytes(*child);
        }
    }
    return total;
}

} // namespace atlas::compiler::analysis
