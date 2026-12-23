#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "backends/common/target_info.h"
#include "compiler/scheduling/schedule_tree.h"
#include "ir/affine/affine_map.h"
#include "ir/affine/affine_ops.h"
#include "ir/core/context.h"
#include "ir/core/ir_node.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::compiler::analysis {

// Result of loop dependence legality checks across M, N, and K axes.
struct DependenceReport {
    bool m_parallel = true;
    bool n_parallel = true;
    bool k_reduction_carried = true;
    bool tiling_legal = true;
    bool epilogue_fusion_legal = true;
    std::vector<std::string> diagnostics;
};

// Static on-chip resource footprint and occupancy estimate for a tiled GEMM block.
struct MemoryFootprintReport {
    size_t shared_mem_bytes = 0;
    size_t tmem_bytes = 0;
    uint32_t registers_per_thread = 0;
    uint32_t active_blocks_per_cu = 0;
    double occupancy_ratio = 0.0;
    bool fits_hardware = false;
};

// Bank conflict factor report comparing baseline vs swizzled shared/LDS access maps.
struct BankConflictReport {
    uint32_t baseline_conflict_ways = 1;
    uint32_t swizzled_conflict_ways = 1;
    bool conflict_free = true;
};

// Live range interval [start_op, end_op] for a single allocated buffer.
struct BufferLiveInterval {
    std::string buffer_name;
    size_t start_op = 0;
    size_t end_op = 0;
    size_t size_bytes = 0;
    bool is_shared = false;
};

DependenceReport analyze_loop_dependences(const ir::Region& region);
MemoryFootprintReport estimate_memory_footprint(const ir::tensor::GemmSpec& spec,
                                                const scheduling::GemmSchedule& sched,
                                                const backends::TargetInfo& target);
size_t estimate_shared_memory_bytes(const ir::Region& region);
BankConflictReport analyze_bank_conflicts(const ir::affine::AffineMap& map,
                                          uint32_t elem_bytes,
                                          uint32_t num_banks = 32,
                                          uint32_t bank_width_bytes = 4,
                                          uint32_t sample_lanes = 32);
uint32_t detect_bank_conflicts(const ir::Region& region);
std::vector<BufferLiveInterval> analyze_buffer_liveness(const ir::Region& region);

} // namespace atlas::compiler::analysis

namespace atlas::compiler::optimization {

// Shared compilation state threaded across middle-end analysis, transform, and bufferization passes.
struct CompileContext {
    ir::IRContext* ir_ctx = nullptr;
    backends::TargetInfo target;
    ir::tensor::GemmSpec gemm_spec;
    scheduling::ScheduleTree schedule_tree;
    analysis::DependenceReport dependence;
    analysis::MemoryFootprintReport footprint;
    analysis::BankConflictReport bank_conflicts;
    std::vector<analysis::BufferLiveInterval> liveness;
    size_t total_dynamic_shared_bytes = 0;
    std::vector<std::string> executed_passes;
};

// Extensible abstract base class for all middle-end IR passes.
class Pass {
public:
    virtual ~Pass() = default;
    virtual const char* name() const = 0;
    virtual void run(ir::Region& region) = 0;
    virtual void run_with_context(ir::Region& region, CompileContext& ctx) {
        (void)ctx;
        run(region);
    }
};

// Executes an ordered pipeline of compiler passes while recording pass telemetry.
class PassManager {
public:
    void add_pass(std::unique_ptr<Pass> pass) { passes_.push_back(std::move(pass)); }

    void run(ir::Region& region) {
        for (auto& pass : passes_) pass->run(region);
    }

    void run(ir::Region& region, CompileContext& ctx) {
        for (auto& pass : passes_) {
            pass->run_with_context(region, ctx);
            ctx.executed_passes.push_back(pass->name());
        }
    }

    size_t pass_count() const { return passes_.size(); }

private:
    std::vector<std::unique_ptr<Pass>> passes_;
};

// Builds the standard GEMM middle-end optimization pipeline from Tensor IR to GPU IR.
PassManager build_gemm_pass_pipeline();

// Standalone transformation, optimization, and bufferization pass entry points.
void run_memory_coalescing(ir::Region& region, CompileContext* ctx = nullptr);
void run_shared_mem_promotion(ir::Region& region, CompileContext* ctx = nullptr);
void run_swizzling(ir::Region& region, CompileContext* ctx = nullptr);
void run_software_pipelining(ir::Region& region, CompileContext* ctx = nullptr);

} // namespace atlas::compiler::optimization

namespace atlas::compiler::transformation {

void tile_gemm_loops(ir::Region& region, optimization::CompileContext& ctx);
void tile_loop(ir::affine::AffineForOp& loop, int64_t tile_size);
void unroll_loops(ir::Region& region, uint32_t unroll_factor);
void fuse_gemm_epilogue(ir::Region& region, optimization::CompileContext* ctx = nullptr);
void vectorize_memory_ops(ir::Region& region, uint32_t vector_width);

} // namespace atlas::compiler::transformation

namespace atlas::compiler::bufferization {

void lower_tensor_to_memref(ir::Region& region, optimization::CompileContext* ctx = nullptr);
void run_inplace_analysis(ir::Region& region, optimization::CompileContext* ctx = nullptr);
size_t run_storage_rewrite(ir::Region& region, optimization::CompileContext* ctx = nullptr);

} // namespace atlas::compiler::bufferization
