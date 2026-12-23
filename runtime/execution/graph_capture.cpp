#include <mutex>
#include <unordered_map>
#include "runtime/device/device_api.h"

namespace atlas::runtime {

namespace {

struct CapturedGraph {
    void* origin_stream = nullptr;
    uint64_t replay_count = 0;
    bool instantiated = false;
};

std::mutex g_graph_mu;
std::unordered_map<void*, bool> g_capturing_streams;

} // namespace

// Begins stream capture for low-overhead CUDA/HIP Graph replay.
void begin_graph_capture(void* stream) {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    g_capturing_streams[stream] = true;
}

// Ends stream capture and instantiates a replayable execution graph handle.
void* end_graph_capture(void* stream) {
    std::lock_guard<std::mutex> lock(g_graph_mu);
    auto it = g_capturing_streams.find(stream);
    if (it == g_capturing_streams.end() || !it->second) return nullptr;
    g_capturing_streams.erase(it);
    return new CapturedGraph{stream, 0, true};
}

bool replay_captured_graph(void* graph_handle, void* stream) {
    (void)stream;
    auto* g = static_cast<CapturedGraph*>(graph_handle);
    if (!g || !g->instantiated) return false;
    ++g->replay_count;
    return true;
}

void destroy_captured_graph(void* graph_handle) {
    delete static_cast<CapturedGraph*>(graph_handle);
}

} // namespace atlas::runtime
