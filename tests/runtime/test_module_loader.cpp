#include <cassert>
#include <cmath>
#include <vector>
#include "backends/common/backend_interface.h"
#include "runtime/device/device_api.h"
#include "runtime/distributed/communicator.h"

int main() {
    using namespace atlas::runtime;
    using namespace atlas::runtime::distributed;

    // Verify module loading, metadata parsing, symbol lookup, and kernel launch.
    auto b200 = atlas::backends::resolve_target_info("b200");
    auto bin = atlas::backends::nvidia::compile_cuda_with_nvrtc("// dummy b200", b200.arch_name);
    auto mod = load_binary_module(bin);
    assert(mod.loaded && mod.metadata.arch == "sm_100a");
    void* sym = get_kernel_symbol(mod, mod.metadata.symbol_name);
    assert(sym != nullptr);
    assert(launch_gpu_kernel(sym, 32, 32, 1, 256, 1, 1, 229376, nullptr, nullptr));
    assert(total_kernel_launches() >= 1);

    // Verify distributed Row-Parallel GEMM planning across 8x B200 GPUs (NVLink 5.0).
    atlas::ir::tensor::GemmSpec spec;
    spec.m = 4096; spec.n = 4096; spec.k = 8192;
    spec.sharding = atlas::ir::tensor::GemmShardingKind::kRowParallel;
    spec.world_size = 8;
    auto plan = plan_distributed_gemm(spec, b200);
    assert(plan.local_k == 1024 && plan.collective_op == "all_reduce" && plan.estimated_comm_us > 0.0);

    // Verify 4-rank NCCL AllReduce numerical summation across partial GEMM outputs.
    auto nccl = create_nccl_communicator_group(4, 1800.0);
    std::vector<std::vector<float>> partials(4, std::vector<float>(8));
    std::vector<std::vector<float>> reduced(4, std::vector<float>(8, 0.0f));
    for (int r = 0; r < 4; ++r) {
        for (size_t i = 0; i < 8; ++i) partials[r][i] = static_cast<float>(r + 1);
    }
    for (int r = 0; r < 4; ++r) {
        nccl[r]->all_reduce(partials[r].data(), reduced[r].data(), 8, nullptr);
    }
    for (int r = 0; r < 4; ++r) {
        assert(std::abs(reduced[r][0] - 10.0f) < 1e-5f);
    }

    // Verify 4-rank RCCL AllGather across MI300X xGMI ranks and P2P IPC handle roundtrip.
    auto rccl = create_rccl_communicator_group(4, 896.0);
    std::vector<std::vector<float>> shards(4, std::vector<float>(2));
    std::vector<std::vector<float>> gathered(4, std::vector<float>(8, 0.0f));
    for (int r = 0; r < 4; ++r) {
        shards[r] = {static_cast<float>(r * 10), static_cast<float>(r * 10 + 1)};
    }
    for (int r = 0; r < 4; ++r) {
        rccl[r]->all_gather(shards[r].data(), gathered[r].data(), 2, nullptr);
    }
    assert(gathered[0][6] == 30.0f && gathered[3][7] == 31.0f);

    assert(enable_peer_access(0, 1) && is_peer_access_enabled(0, 1));
    uint8_t ipc_buf[64] = {};
    int dummy_val = 7;
    export_ipc_memory_handle(&dummy_val, ipc_buf);
    assert(import_ipc_memory_handle(ipc_buf) == &dummy_val);
    return 0;
}
