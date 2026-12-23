#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include "runtime/device/device_api.h"

namespace atlas::runtime {

namespace {

// Concrete AMD HIP device API wrapper supporting CDNA2 (MI250X) and CDNA3 (MI300X) nodes.
class HipDeviceAPI : public DeviceAPI {
public:
    HipDeviceAPI(int num_devices, const std::string& arch) : arch_(arch) {
        int count = std::max(1, num_devices);
        for (int i = 0; i < count; ++i) {
            DeviceProperties p;
            p.device_id = i;
            p.arch_name = arch;
            if (arch == "gfx908") {
                p.name = "AMD Instinct MI100 (CDNA1)";
                p.compute_units = 120;
                p.total_memory_bytes = 32ull * 1024ull * 1024ull * 1024ull;
            } else if (arch == "gfx90a") {
                p.name = "AMD Instinct MI250X (CDNA2)";
                p.compute_units = 110;
                p.total_memory_bytes = 64ull * 1024ull * 1024ull * 1024ull;
            } else {
                p.name = "AMD Instinct MI300X (CDNA3)";
                p.arch_name = "gfx942";
                p.compute_units = 304;
                p.total_memory_bytes = 192ull * 1024ull * 1024ull * 1024ull;
            }
            devices_.push_back(p);
        }
    }

    void set_device(int device_id) override {
        if (device_id < 0 || device_id >= static_cast<int>(devices_.size())) {
            throw std::out_of_range("Invalid HIP device ordinal");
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
            throw std::out_of_range("Invalid HIP device ordinal");
        }
        return devices_[static_cast<size_t>(device_id)];
    }

private:
    std::string arch_;
    int current_ = 0;
    std::vector<DeviceProperties> devices_;
};

int g_active_hip_device = 0;

} // namespace

std::unique_ptr<DeviceAPI> create_hip_device(int simulated_devices, const std::string& arch) {
    return std::make_unique<HipDeviceAPI>(simulated_devices, arch);
}

void init_hip_device(int device_id) {
    g_active_hip_device = std::max(0, device_id);
}

} // namespace atlas::runtime
