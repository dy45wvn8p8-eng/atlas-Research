#pragma once
#include <cstdint>

namespace atlas::ir::gpu {

// Physical GPU memory hierarchy spaces including Blackwell Tensor Memory (TMEM).
enum class AddressSpace : uint8_t {
    kGlobal = 0,
    kShared = 1,
    kLocal = 2,
    kConstant = 3,
    kTensorMemory = 4,
};

inline const char* address_space_name(AddressSpace space) {
    switch (space) {
        case AddressSpace::kGlobal: return "global";
        case AddressSpace::kShared: return "shared";
        case AddressSpace::kLocal: return "local";
        case AddressSpace::kConstant: return "constant";
        case AddressSpace::kTensorMemory: return "tmem";
    }
    return "unknown";
}

} // namespace atlas::ir::gpu
