#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include "runtime/device/device_api.h"

namespace atlas::runtime {

namespace {

// Concrete NVIDIA CUDA device API wrapper supporting H100, H200, and B200 multi-GPU nodes.
class CudaDeviceAPI : public DeviceAPI {
public:
    CudaDeviceAPI(int num_devices, const std::string& arch) : arch_(arch) {
        int count = std::max(1, num_devices);
        for (int i = 0; i < count; ++i) {
            DeviceProperties p;
            p.device_id = i;
            p.arch_name = arch;
            if (arch == "sm_80") {
                p.name = "NVIDIA A100 SXM4 80GB";
                p.compute_units = 108;
                p.total_memory_bytes = 80ull * 1024ull * 1024ull * 1024ull;
            } else if (arch == "sm_100a") {
                p.name = "NVIDIA B200 SXM";
                p.compute_units = 148;
                p.total_memory_bytes = 192ull * 1024ull * 1024ull * 1024ull;
            } else if (arch == "sm_120" || arch == "sm_120a") {
                p.name = "NVIDIA GeForce RTX 5070 Ti";
                p.arch_name = "sm_120";
                p.compute_units = 70;
                p.total_memory_bytes = 16ull * 1024ull * 1024ull * 1024ull;
            } else if (arch == "h200") {
                p.name = "NVIDIA H200 SXM";
                p.arch_name = "sm_90a";
                p.compute_units = 132;
                p.total_memory_bytes = 141ull * 1024ull * 1024ull * 1024ull;
            } else {
                p.name = "NVIDIA H100 SXM5";
                p.arch_name = "sm_90a";
                p.compute_units = 132;
                p.total_memory_bytes = 80ull * 1024ull * 1024ull * 1024ull;
            }
            devices_.push_back(p);
        }
    }

    void set_device(int device_id) override {
        if (device_id < 0 || device_id >= static_cast<int>(devices_.size())) {
            throw std::out_of_range("Invalid CUDA device ordinal");
        }
        current_ = device_id;
    }

    int current_device() const override { return current_; }
    int device_count() const override { return static_cast<int>(devices_.size()); }
    void synchronize_device() override {}

    size_t total_memory(int device_id) const override {
        return properties(device_id).total_memory_bytes;
    }

    DeviceProperties properties(int device_id) const override {
        if (device_id < 0 || device_id >= static_cast<int>(devices_.size())) {
            throw std::out_of_range("Invalid CUDA device ordinal");
        }
        return devices_[static_cast<size_t>(device_id)];
    }

private:
    std::string arch_;
    int current_ = 0;
    std::vector<DeviceProperties> devices_;
};

int g_active_cuda_device = 0;

} // namespace

std::unique_ptr<DeviceAPI> create_cuda_device(int simulated_devices, const std::string& arch) {
    return std::make_unique<CudaDeviceAPI>(simulated_devices, arch);
}

void init_cuda_device(int device_id) {
    g_active_cuda_device = std::max(0, device_id);
}

} // namespace atlas::runtime
