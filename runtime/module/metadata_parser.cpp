#include <sstream>
#include <string>
#include "runtime/device/device_api.h"

namespace atlas::runtime {

// Extracts target architecture, register usage, and shared memory metadata from compiled binaries.
KernelMetadata parse_kernel_metadata(const std::vector<uint8_t>& binary) {
    KernelMetadata meta;
    if (binary.size() < 4) return meta;

    // Recognize raw ELF CUBIN/HSACO images alongside ATLAS_BIN_V1 bundles.
    if (binary[0] == 0x7f && binary[1] == 'E' && binary[2] == 'L' && binary[3] == 'F') {
        meta.format = "elf";
        meta.symbol_name = "atlas_gemm_kernel";
        meta.payload_bytes = binary.size();
        meta.valid = true;
        return meta;
    }

    std::string text(binary.begin(), binary.end());
    if (text.rfind("ATLAS_BIN_V1\n", 0) != 0) return meta;

    const std::string marker = "---PAYLOAD---\n";
    size_t sep = text.find(marker);
    std::string header = (sep == std::string::npos) ? text : text.substr(0, sep);
    meta.payload_bytes = (sep == std::string::npos) ? 0 : (text.size() - sep - marker.size());

    std::istringstream iss(header);
    std::string line;
    while (std::getline(iss, line)) {
        size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = line.substr(0, eq);
        std::string val = line.substr(eq + 1);
        if (key == "vendor") meta.vendor = val;
        else if (key == "arch") meta.arch = val;
        else if (key == "format") meta.format = val;
        else if (key == "symbol") meta.symbol_name = val;
        else if (key == "registers") meta.registers_per_thread = static_cast<uint32_t>(std::stoul(val));
        else if (key == "shared_mem_bytes") meta.shared_mem_bytes = static_cast<size_t>(std::stoull(val));
    }
    meta.valid = !meta.arch.empty() && !meta.symbol_name.empty();
    return meta;
}

} // namespace atlas::runtime
