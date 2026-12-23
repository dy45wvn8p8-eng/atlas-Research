#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace atlas::runtime {

// Static metadata describing a physical or simulated GPU device.
struct DeviceProperties {
    int device_id = 0;
    std::string name;
    std::string arch_name;
    uint32_t compute_units = 0;
    size_t total_memory_bytes = 0;
};

// Abstract interface for managing GPU device contexts, queries, and synchronization.
class DeviceAPI {
public:
    virtual ~DeviceAPI() = default;
    virtual void set_device(int device_id) = 0;
    virtual int current_device() const = 0;
    virtual int device_count() const = 0;
    virtual void synchronize_device() = 0;
    virtual size_t total_memory(int device_id) const = 0;
    virtual DeviceProperties properties(int device_id) const = 0;
};

// Factory helpers for NVIDIA CUDA and AMD HIP device drivers.
std::unique_ptr<DeviceAPI> create_cuda_device(int simulated_devices = 8, const std::string& arch = "sm_90a");
std::unique_ptr<DeviceAPI> create_hip_device(int simulated_devices = 8, const std::string& arch = "gfx942");
void init_cuda_device(int device_id);
void init_hip_device(int device_id);

// Parsed kernel metadata extracted from compiled CUBIN/HSACO/ATLAS binary modules.
struct KernelMetadata {
    std::string vendor;
    std::string arch;
    std::string format;
    std::string symbol_name;
    uint32_t registers_per_thread = 0;
    size_t shared_mem_bytes = 0;
    size_t payload_bytes = 0;
    bool valid = false;
};

// Represents an in-memory loaded binary module with resolved kernel entry handles.
struct LoadedModule {
    uint64_t module_id = 0;
    KernelMetadata metadata;
    std::vector<uint8_t> raw_binary;
    bool loaded = false;
};

// 3D grid, block, and cluster launch configuration for dispatching a compiled GEMM kernel.
struct LaunchConfig {
    uint32_t grid_x = 1, grid_y = 1, grid_z = 1;
    uint32_t block_x = 256, block_y = 1, block_z = 1;
    uint32_t cluster_x = 1, cluster_y = 1, cluster_z = 1;
    size_t shared_mem_bytes = 0;
    void* stream = nullptr;
};

// Module loading, metadata parsing, stream, graph, and kernel launch runtime APIs.
KernelMetadata parse_kernel_metadata(const std::vector<uint8_t>& binary);
LoadedModule load_binary_module(const std::vector<uint8_t>& binary);
void* get_kernel_symbol(const LoadedModule& module, const std::string& symbol_name);

void* create_execution_stream(int device_id = 0);
void destroy_execution_stream(void* stream);
void synchronize_stream(void* stream);
void* create_event();
void record_event(void* event, void* stream);
void stream_wait_event(void* stream, void* event);
void destroy_event(void* event);

bool launch_gpu_kernel(void* func_handle, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                       uint32_t block_x, uint32_t block_y, uint32_t block_z,
                       size_t shared_mem_bytes, void* stream, void** kernel_args);
uint64_t total_kernel_launches();

void begin_graph_capture(void* stream);
void* end_graph_capture(void* stream);
bool replay_captured_graph(void* graph_handle, void* stream);
void destroy_captured_graph(void* graph_handle);

} // namespace atlas::runtime
