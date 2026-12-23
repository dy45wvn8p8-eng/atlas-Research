#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "backends/common/target_info.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::runtime::distributed {

// Collective reduction operator for distributed GEMM partial accumulations.
enum class ReduceOp : uint8_t { kSum = 0, kMax = 1 };

// Scale-out execution plan describing per-rank GEMM shard shapes and collective traffic.
struct DistributedGemmPlan {
    uint32_t world_size = 1;
    ir::tensor::GemmShardingKind sharding = ir::tensor::GemmShardingKind::kReplicated;
    int64_t local_m = 0;
    int64_t local_n = 0;
    int64_t local_k = 0;
    std::string collective_op = "none";
    size_t comm_bytes_per_rank = 0;
    double estimated_comm_us = 0.0;
    double comm_overlap_ratio = 0.0;
};

// Abstract interface for multi-GPU collective communication backends (NCCL / RCCL).
class Communicator {
public:
    virtual ~Communicator() = default;
    virtual int rank() const = 0;
    virtual int world_size() const = 0;
    virtual const char* backend_name() const = 0;
    virtual double link_bandwidth_gbps() const = 0;
    virtual void all_reduce(const void* sendbuf, void* recvbuf, size_t count, void* stream) = 0;
    virtual void all_gather(const void* sendbuf, void* recvbuf, size_t send_count, void* stream) = 0;
    virtual void reduce_scatter(const void* sendbuf, void* recvbuf, size_t recv_count, void* stream) = 0;
};

// Computes per-rank shard dimensions and Ring/NVLS/xGMI collective cost for distributed GEMM.
inline DistributedGemmPlan plan_distributed_gemm(const ir::tensor::GemmSpec& spec,
                                                 const backends::TargetInfo& target) {
    DistributedGemmPlan plan;
    plan.world_size = std::max(1u, spec.world_size);
    plan.sharding = spec.sharding;
    plan.local_m = spec.m;
    plan.local_n = spec.n;
    plan.local_k = spec.k;
    if (plan.world_size <= 1 || spec.sharding == ir::tensor::GemmShardingKind::kReplicated) {
        return plan;
    }

    const size_t out_bytes = std::max<size_t>(1u, ir::Type{spec.output_dtype, 1}.byte_size());
    const size_t in_bytes = std::max<size_t>(1u, ir::Type{spec.input_dtype, 1}.byte_size());
    const double p = static_cast<double>(plan.world_size);
    const double bw_gbps = std::max(100.0, target.interconnect_bandwidth_gbps);

    switch (spec.sharding) {
        case ir::tensor::GemmShardingKind::kRowParallel:
        case ir::tensor::GemmShardingKind::kSplitK:
            // Shard K across ranks and fuse ring/NVLS AllReduce on output [M, N].
            plan.local_k = (spec.k + plan.world_size - 1) / plan.world_size;
            plan.collective_op = "all_reduce";
            plan.comm_bytes_per_rank = static_cast<size_t>(spec.m * spec.n) * out_bytes;
            plan.estimated_comm_us = (2.0 * (p - 1.0) / p) *
                                     (static_cast<double>(plan.comm_bytes_per_rank) / (bw_gbps * 1e3));
            break;
        case ir::tensor::GemmShardingKind::kColumnParallel:
            // Shard N across ranks and AllGather output shards into [M, N].
            plan.local_n = (spec.n + plan.world_size - 1) / plan.world_size;
            plan.collective_op = "all_gather";
            plan.comm_bytes_per_rank = static_cast<size_t>(spec.m * spec.n) * out_bytes;
            plan.estimated_comm_us = ((p - 1.0) / p) *
                                     (static_cast<double>(plan.comm_bytes_per_rank) / (bw_gbps * 1e3));
            break;
        case ir::tensor::GemmShardingKind::kSumma2D: {
            // 2D mesh P_r x P_c broadcasts A along rows and B along columns.
            uint32_t side = 1;
            while ((side + 1) * (side + 1) <= plan.world_size) ++side;
            plan.local_m = (spec.m + side - 1) / side;
            plan.local_n = (spec.n + side - 1) / side;
            plan.local_k = (spec.k + side - 1) / side;
            plan.collective_op = "all_gather_2d";
            plan.comm_bytes_per_rank = static_cast<size_t>(plan.local_m * spec.k + spec.k * plan.local_n) * in_bytes;
            plan.estimated_comm_us = static_cast<double>(plan.comm_bytes_per_rank) / (bw_gbps * 1e3);
            break;
        }
        case ir::tensor::GemmShardingKind::kFusedAllGatherGemm:
            // Flux-style tile-overlapped AllGather(A) + GEMM hides peer copies behind compute waves.
            plan.local_n = (spec.n + plan.world_size - 1) / plan.world_size;
            plan.collective_op = "fused_all_gather_gemm";
            plan.comm_bytes_per_rank = static_cast<size_t>(spec.m * spec.k) * in_bytes;
            plan.estimated_comm_us = ((p - 1.0) / p) *
                                     (static_cast<double>(plan.comm_bytes_per_rank) / (bw_gbps * 1e3));
            plan.comm_overlap_ratio = 0.72;
            break;
        case ir::tensor::GemmShardingKind::kFusedGemmReduceScatter:
            // Flux-style tile-overlapped GEMM + ReduceScatter pipelines epilogue stores into NVLink/xGMI.
            plan.local_k = (spec.k + plan.world_size - 1) / plan.world_size;
            plan.collective_op = "fused_gemm_reduce_scatter";
            plan.comm_bytes_per_rank = static_cast<size_t>(spec.m * spec.n) * out_bytes;
            plan.estimated_comm_us = ((p - 1.0) / p) *
                                     (static_cast<double>(plan.comm_bytes_per_rank) / (bw_gbps * 1e3));
            plan.comm_overlap_ratio = 0.75;
            break;
        default:
            break;
    }
    return plan;
}

// Creates multi-rank NCCL (NVLink 4/5) or RCCL (xGMI) communicator groups.
std::vector<std::unique_ptr<Communicator>> create_nccl_communicator_group(int num_ranks, double nvlink_gbps = 900.0);
std::vector<std::unique_ptr<Communicator>> create_rccl_communicator_group(int num_ranks, double xgmi_gbps = 896.0);
void init_nccl_communicator(int num_ranks, const int* device_ids);
void init_rccl_communicator(int num_ranks, const int* device_ids);

// Intra-node P2P access and IPC handle management over NVLink / xGMI.
bool enable_peer_access(int src_device, int peer_device);
bool is_peer_access_enabled(int src_device, int peer_device);
void export_ipc_memory_handle(void* dev_ptr, void* out_ipc_handle);
void* import_ipc_memory_handle(const void* ipc_handle);

} // namespace atlas::runtime::distributed
