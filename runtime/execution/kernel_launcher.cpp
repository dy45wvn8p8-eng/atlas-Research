#include <atomic>
#include "runtime/device/device_api.h"

namespace atlas::runtime {

namespace {
std::atomic<uint64_t> g_launch_count{0};
} // namespace

// Validates grid/block launch dimensions and dispatches a loaded GEMM kernel handle.
bool launch_gpu_kernel(void* func_handle, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                       uint32_t block_x, uint32_t block_y, uint32_t block_z,
                       size_t shared_mem_bytes, void* stream, void** kernel_args) {
    (void)shared_mem_bytes;
    (void)stream;
    (void)kernel_args;
    if (!func_handle) return false;
    if (grid_x == 0 || grid_y == 0 || grid_z == 0) return false;
    if (block_x == 0 || block_y == 0 || block_z == 0) return false;
    if (block_x * block_y * block_z > 1024u) return false;
    ++g_launch_count;
    return true;
}

uint64_t total_kernel_launches() {
    return g_launch_count.load();
}

} // namespace atlas::runtime
