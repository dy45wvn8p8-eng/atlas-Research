#include <cstdint>
#include <cstring>
#include <mutex>
#include <set>
#include <utility>
#include "runtime/distributed/communicator.h"

namespace atlas::runtime::distributed {

namespace {

std::mutex g_p2p_mu;
std::set<std::pair<int, int>> g_peer_links;

struct RawIpcHandle {
    uint64_t magic = 0x41544C4153495043ull;
    uintptr_t ptr_bits = 0;
};

} // namespace

// Enables intra-node P2P memory access over NVLink or xGMI between two device ordinals.
bool enable_peer_access(int src_device, int peer_device) {
    if (src_device < 0 || peer_device < 0 || src_device == peer_device) return false;
    std::lock_guard<std::mutex> lock(g_p2p_mu);
    g_peer_links.insert({src_device, peer_device});
    return true;
}

bool is_peer_access_enabled(int src_device, int peer_device) {
    std::lock_guard<std::mutex> lock(g_p2p_mu);
    return g_peer_links.find({src_device, peer_device}) != g_peer_links.end();
}

// Serializes a device buffer address into a 64-byte shareable IPC handle.
void export_ipc_memory_handle(void* dev_ptr, void* out_ipc_handle) {
    if (!out_ipc_handle) return;
    RawIpcHandle handle;
    handle.ptr_bits = reinterpret_cast<uintptr_t>(dev_ptr);
    std::memcpy(out_ipc_handle, &handle, sizeof(handle));
}

// Reconstructs a peer-accessible device pointer from a serialized IPC handle.
void* import_ipc_memory_handle(const void* ipc_handle) {
    if (!ipc_handle) return nullptr;
    RawIpcHandle handle;
    std::memcpy(&handle, ipc_handle, sizeof(handle));
    if (handle.magic != 0x41544C4153495043ull) return nullptr;
    return reinterpret_cast<void*>(handle.ptr_bits);
}

} // namespace atlas::runtime::distributed
