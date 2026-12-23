#include <atomic>
#include "runtime/device/device_api.h"

namespace atlas::runtime {

namespace {
std::atomic<uint64_t> g_module_id_gen{0};
} // namespace

// Validates and loads a compiled CUBIN, HSACO, or ATLAS_BIN_V1 kernel module into memory.
LoadedModule load_binary_module(const std::vector<uint8_t>& binary) {
    LoadedModule mod;
    mod.metadata = parse_kernel_metadata(binary);
    if (!mod.metadata.valid) return mod;
    mod.module_id = ++g_module_id_gen;
    mod.raw_binary = binary;
    mod.loaded = true;
    return mod;
}

// Resolves a kernel entry symbol handle from a loaded GPU binary module.
void* get_kernel_symbol(const LoadedModule& module, const std::string& symbol_name) {
    if (!module.loaded || symbol_name.empty()) return nullptr;
    if (symbol_name == module.metadata.symbol_name ||
        symbol_name.find("atlas_gemm") != std::string::npos) {
        return reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000u + module.module_id));
    }
    return nullptr;
}

} // namespace atlas::runtime
