#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "compiler/scheduling/tile_scheduler.h"
#include "ir/core/ir_node.h"
#include "ir/gpu/target_info.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::compiler::scheduling {

// Records a single scheduling primitive applied to a GEMM schedule tree.
struct ScheduleAction {
    std::string primitive_name;
    std::string target_axis;
    std::vector<int64_t> params;
    std::string tag;
};

// Concrete multi-level tiling, pipelining, and scale-out schedule for a GEMM kernel.
struct GemmSchedule {
    uint32_t block_m = 128;
    uint32_t block_n = 128;
    uint32_t block_k = 64;
    uint32_t warp_m = 64;
    uint32_t warp_n = 64;
    uint32_t mma_m = 64;
    uint32_t mma_n = 128;
    uint32_t mma_k = 16;
    uint32_t num_warps = 8;
    uint32_t threads_per_block = 256;
    uint32_t pipeline_stages = 3;
    uint32_t swizzle_bits = 3;
    uint32_t vector_width = 8;
    uint32_t unroll_k = 2;
    uint32_t cluster_m = 1;
    uint32_t cluster_n = 1;
    uint32_t split_k = 1;
    uint32_t world_size = 1;
    uint32_t persistent_ctas = 0;
    bool warp_specialized = false;
    bool use_cp_async = false;
    bool use_ldmatrix = false;
    bool use_tma = false;
    bool use_tcgen05 = false;
    bool use_tmem = false;
    bool use_lds_direct_load = false;
    bool requires_agpr_read = false;
    bool xcd_swizzle = false;
    bool fuse_epilogue = true;
    TileSchedulerKind scheduler_kind = TileSchedulerKind::kDataParallel;
    ir::tensor::GemmShardingKind sharding = ir::tensor::GemmShardingKind::kReplicated;
    std::vector<std::string> loop_order = {"m_outer", "n_outer", "k_outer", "m_inner", "n_inner", "k_inner"};
};

// Maintains the active GEMM schedule state and chronological transformation history.
class ScheduleTree {
public:
    ScheduleTree() = default;
    explicit ScheduleTree(GemmSchedule initial) : schedule_(std::move(initial)) {}

    void record_action(ScheduleAction action) { history_.push_back(std::move(action)); }
    const std::vector<ScheduleAction>& history() const { return history_; }
    const GemmSchedule& schedule() const { return schedule_; }
    GemmSchedule& mutable_schedule() { return schedule_; }

private:
    GemmSchedule schedule_;
    std::vector<ScheduleAction> history_;
};

// Scheduling primitives operating directly on the GEMM schedule tree.
void apply_split(ScheduleTree& tree, const std::string& axis, int64_t factor);
void apply_reorder(ScheduleTree& tree, const std::vector<std::string>& order);
void apply_fuse(ScheduleTree& tree, const std::string& producer, const std::string& consumer);
void apply_bind(ScheduleTree& tree, const std::string& axis, const std::string& thread_axis);
void apply_cache_read(ScheduleTree& tree, const std::string& buffer_name, const std::string& scope);
void apply_cache_write(ScheduleTree& tree, const std::string& buffer_name, const std::string& scope);
void apply_swizzle(ScheduleTree& tree, uint32_t swizzle_bits);
void apply_pipeline(ScheduleTree& tree, uint32_t stages);
void apply_split_k(ScheduleTree& tree, uint32_t split_k);
void apply_sharding(ScheduleTree& tree, ir::tensor::GemmShardingKind sharding, uint32_t world_size);

// Generates an architecture-calibrated initial GEMM schedule for A100/H100/H200/B200/CDNA1/2/3.
ScheduleTree generate_initial_gemm_schedule(const ir::tensor::GemmSpec& spec,
                                            const backends::TargetInfo& target);

// Recovers the active (potentially autotuned or user-overridden) GEMM schedule carried by a lowered IR Region.
GemmSchedule recover_schedule_from_region(const ir::Region& region,
                                          const ir::tensor::GemmSpec& spec,
                                          const backends::TargetInfo& target);

// Backward-compatible overload generating a default Hopper H100 GEMM schedule.
ScheduleTree generate_initial_schedule();

} // namespace atlas::compiler::scheduling
