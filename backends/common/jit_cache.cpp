#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include "backends/common/backend_interface.h"

namespace atlas::backends {

namespace {

// Resolves persistent binary cache directory with environment override.
std::filesystem::path cache_dir_path() {
    if (const char* env_dir = std::getenv("ATLAS_CACHE_DIR")) {
        if (env_dir[0] != '\0') return std::filesystem::path(env_dir);
    }
    return std::filesystem::temp_directory_path() / "atlas_jit_cache";
}

// Computes a deterministic 64-bit FNV-1a digest for source + architecture cache keys.
uint64_t fnv1a_64(const std::string& data) {
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : data) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ull;
    }
    return hash;
}

} // namespace

// Derives a content-addressed cache key combining target architecture and source digest.
std::string compute_jit_cache_key(const std::string& source, const std::string& arch_name) {
    uint64_t h1 = fnv1a_64(arch_name + "::" + source);
    uint64_t h2 = fnv1a_64(source + "::len=" + std::to_string(source.size()));
    std::ostringstream oss;
    oss << arch_name << "_" << std::hex << std::setw(16) << std::setfill('0') << h1
        << std::setw(16) << std::setfill('0') << h2;
    return oss.str();
}

// Loads a cached compiled binary blob from disk, returning empty on cache miss.
std::vector<uint8_t> lookup_jit_cache(const std::string& cache_key) {
    if (cache_key.empty()) return {};
    std::filesystem::path file_path = cache_dir_path() / (cache_key + ".atlasbin");
    std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return {};
    std::streamsize sz = ifs.tellg();
    if (sz <= 0) return {};
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return {};
    return buf;
}

// Persists a compiled GPU binary artifact into the local cache directory.
void store_jit_cache(const std::string& cache_key, const std::vector<uint8_t>& binary) {
    if (cache_key.empty() || binary.empty()) return;
    std::error_code ec;
    std::filesystem::path dir = cache_dir_path();
    std::filesystem::create_directories(dir, ec);
    if (ec) return;
    std::filesystem::path tmp = dir / (cache_key + ".tmp");
    std::filesystem::path dst = dir / (cache_key + ".atlasbin");
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return;
    ofs.write(reinterpret_cast<const char*>(binary.data()), static_cast<std::streamsize>(binary.size()));
    ofs.close();
    std::filesystem::rename(tmp, dst, ec);
}

} // namespace atlas::backends
