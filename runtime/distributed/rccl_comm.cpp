#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>
#include "runtime/distributed/communicator.h"

namespace atlas::runtime::distributed {

namespace {

// Shared collective rendezvous state coordinating multi-rank AMD RCCL xGMI collectives.
struct RcclGroupState {
    int world_size = 1;
    double xgmi_gbps = 896.0;
    std::mutex mu;
    std::vector<std::vector<float>> staged_inputs;
    std::vector<float*> target_outputs;
    int arrived = 0;

    RcclGroupState(int n, double bw) : world_size(n), xgmi_gbps(bw) {
        staged_inputs.resize(static_cast<size_t>(n));
        target_outputs.assign(static_cast<size_t>(n), nullptr);
    }
};

// AMD RCCL communicator calibrated for CDNA2 (400 GB/s xGMI) and CDNA3 (896 GB/s xGMI).
class RcclCommunicator : public Communicator {
public:
    RcclCommunicator(int rank, std::shared_ptr<RcclGroupState> state)
        : rank_(rank), state_(std::move(state)) {}

    int rank() const override { return rank_; }
    int world_size() const override { return state_->world_size; }
    const char* backend_name() const override { return "RCCL"; }
    double link_bandwidth_gbps() const override { return state_->xgmi_gbps; }

    void all_reduce(const void* sendbuf, void* recvbuf, size_t count, void* stream) override {
        (void)stream;
        if (!sendbuf || !recvbuf || count == 0) return;
        std::lock_guard<std::mutex> lock(state_->mu);
        const auto* src = static_cast<const float*>(sendbuf);
        state_->staged_inputs[static_cast<size_t>(rank_)].assign(src, src + count);
        state_->target_outputs[static_cast<size_t>(rank_)] = static_cast<float*>(recvbuf);
        ++state_->arrived;

        if (state_->arrived == state_->world_size) {
            std::vector<float> reduced(count, 0.0f);
            for (int r = 0; r < state_->world_size; ++r) {
                const auto& buf = state_->staged_inputs[static_cast<size_t>(r)];
                for (size_t i = 0; i < count; ++i) reduced[i] += buf[i];
            }
            for (int r = 0; r < state_->world_size; ++r) {
                if (state_->target_outputs[static_cast<size_t>(r)]) {
                    std::memcpy(state_->target_outputs[static_cast<size_t>(r)],
                                reduced.data(), count * sizeof(float));
                }
            }
            state_->arrived = 0;
        }
    }

    void all_gather(const void* sendbuf, void* recvbuf, size_t send_count, void* stream) override {
        (void)stream;
        if (!sendbuf || !recvbuf || send_count == 0) return;
        std::lock_guard<std::mutex> lock(state_->mu);
        const auto* src = static_cast<const float*>(sendbuf);
        state_->staged_inputs[static_cast<size_t>(rank_)].assign(src, src + send_count);
        state_->target_outputs[static_cast<size_t>(rank_)] = static_cast<float*>(recvbuf);
        ++state_->arrived;

        if (state_->arrived == state_->world_size) {
            for (int dst_rank = 0; dst_rank < state_->world_size; ++dst_rank) {
                float* dst = state_->target_outputs[static_cast<size_t>(dst_rank)];
                if (!dst) continue;
                for (int src_rank = 0; src_rank < state_->world_size; ++src_rank) {
                    const auto& shard = state_->staged_inputs[static_cast<size_t>(src_rank)];
                    std::memcpy(dst + static_cast<size_t>(src_rank) * send_count,
                                shard.data(), send_count * sizeof(float));
                }
            }
            state_->arrived = 0;
        }
    }

    void reduce_scatter(const void* sendbuf, void* recvbuf, size_t recv_count, void* stream) override {
        (void)stream;
        if (!sendbuf || !recvbuf || recv_count == 0) return;
        const size_t total = recv_count * static_cast<size_t>(state_->world_size);
        std::lock_guard<std::mutex> lock(state_->mu);
        const auto* src = static_cast<const float*>(sendbuf);
        state_->staged_inputs[static_cast<size_t>(rank_)].assign(src, src + total);
        state_->target_outputs[static_cast<size_t>(rank_)] = static_cast<float*>(recvbuf);
        ++state_->arrived;

        if (state_->arrived == state_->world_size) {
            for (int r = 0; r < state_->world_size; ++r) {
                float* dst = state_->target_outputs[static_cast<size_t>(r)];
                if (!dst) continue;
                std::fill(dst, dst + recv_count, 0.0f);
                const size_t off = static_cast<size_t>(r) * recv_count;
                for (int src_rank = 0; src_rank < state_->world_size; ++src_rank) {
                    const auto& buf = state_->staged_inputs[static_cast<size_t>(src_rank)];
                    for (size_t i = 0; i < recv_count; ++i) dst[i] += buf[off + i];
                }
            }
            state_->arrived = 0;
        }
    }

private:
    int rank_;
    std::shared_ptr<RcclGroupState> state_;
};

int g_rccl_ranks = 1;

} // namespace

std::vector<std::unique_ptr<Communicator>> create_rccl_communicator_group(int num_ranks, double xgmi_gbps) {
    int n = std::max(1, num_ranks);
    auto state = std::make_shared<RcclGroupState>(n, xgmi_gbps);
    std::vector<std::unique_ptr<Communicator>> group;
    group.reserve(static_cast<size_t>(n));
    for (int r = 0; r < n; ++r) group.push_back(std::make_unique<RcclCommunicator>(r, state));
    return group;
}

void init_rccl_communicator(int num_ranks, const int* device_ids) {
    (void)device_ids;
    g_rccl_ranks = std::max(1, num_ranks);
}

} // namespace atlas::runtime::distributed
