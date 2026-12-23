#include <algorithm>
#include "compiler/scheduling/schedule_tree.h"

namespace atlas::compiler::scheduling {

// Applies a tile-factor split along M, N, or K and records the action in schedule history.
void apply_split(ScheduleTree& tree, const std::string& axis, int64_t factor) {
    if (factor <= 0) return;
    auto& s = tree.mutable_schedule();
    if (axis == "m" || axis == "M") s.block_m = static_cast<uint32_t>(factor);
    else if (axis == "n" || axis == "N") s.block_n = static_cast<uint32_t>(factor);
    else if (axis == "k" || axis == "K") s.block_k = static_cast<uint32_t>(factor);
    else if (axis == "warp_m") s.warp_m = static_cast<uint32_t>(factor);
    else if (axis == "warp_n") s.warp_n = static_cast<uint32_t>(factor);
    tree.record_action({"split", axis, {factor}, ""});
}

// Reorders the loop nest execution permutation inside the schedule tree.
void apply_reorder(ScheduleTree& tree, const std::vector<std::string>& order) {
    if (!order.empty()) tree.mutable_schedule().loop_order = order;
    tree.record_action({"reorder", "", {}, ""});
}

// Marks an epilogue consumer operation to be fused into the GEMM output store loop.
void apply_fuse(ScheduleTree& tree, const std::string& producer, const std::string& consumer) {
    tree.mutable_schedule().fuse_epilogue = true;
    tree.record_action({"fuse", producer, {}, consumer});
}

// Binds a tiled axis to a GPU parallel dimension (blockIdx, clusterIdx, warpIdx, threadIdx).
void apply_bind(ScheduleTree& tree, const std::string& axis, const std::string& thread_axis) {
    if (thread_axis == "clusterIdx.x") tree.mutable_schedule().cluster_m = std::max(tree.schedule().cluster_m, 2u);
    if (thread_axis == "clusterIdx.y") tree.mutable_schedule().cluster_n = std::max(tree.schedule().cluster_n, 2u);
    tree.record_action({"bind", axis, {}, thread_axis});
}

// Stages read-only A or B tiles into shared memory/LDS or direct DMA buffers.
void apply_cache_read(ScheduleTree& tree, const std::string& buffer_name, const std::string& scope) {
    if (scope == "tma") tree.mutable_schedule().use_tma = true;
    if (scope == "lds_direct") tree.mutable_schedule().use_lds_direct_load = true;
    tree.record_action({"cache_read", buffer_name, {}, scope});
}

// Stages accumulator writes into registers, shared memory, or Blackwell TMEM.
void apply_cache_write(ScheduleTree& tree, const std::string& buffer_name, const std::string& scope) {
    if (scope == "tmem") tree.mutable_schedule().use_tmem = true;
    tree.record_action({"cache_write", buffer_name, {}, scope});
}

// Configures XOR swizzle bit-width for shared memory and LDS bank conflict avoidance.
void apply_swizzle(ScheduleTree& tree, uint32_t swizzle_bits) {
    tree.mutable_schedule().swizzle_bits = swizzle_bits;
    tree.record_action({"swizzle", "shared", {static_cast<int64_t>(swizzle_bits)}, ""});
}

// Enables multi-stage asynchronous software pipelining along the K reduction loop.
void apply_pipeline(ScheduleTree& tree, uint32_t stages) {
    tree.mutable_schedule().pipeline_stages = std::max(1u, stages);
    tree.record_action({"pipeline", "k", {static_cast<int64_t>(stages)}, ""});
}

// Enables intra-GPU or multi-GPU Split-K parallelization for tall/skinny or deep-K GEMMs.
void apply_split_k(ScheduleTree& tree, uint32_t split_k) {
    tree.mutable_schedule().split_k = std::max(1u, split_k);
    tree.record_action({"split_k", "k", {static_cast<int64_t>(split_k)}, ""});
}

// Configures multi-GPU tensor sharding for distributed GEMM scale-out.
void apply_sharding(ScheduleTree& tree, ir::tensor::GemmShardingKind sharding, uint32_t world_size) {
    tree.mutable_schedule().sharding = sharding;
    tree.mutable_schedule().world_size = std::max(1u, world_size);
    tree.record_action({"shard", ir::tensor::sharding_name(sharding), {static_cast<int64_t>(world_size)}, ""});
}

} // namespace atlas::compiler::scheduling
