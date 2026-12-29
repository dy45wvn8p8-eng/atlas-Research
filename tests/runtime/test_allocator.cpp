#include <cassert>
#include <cstdint>
#include <vector>
#include "runtime/device/device_api.h"
#include "runtime/memory/allocator.h"

int main() {
    using namespace atlas::runtime;

    // Verify CUDA and HIP DeviceAPI abstractions.
    auto cuda_dev = create_cuda_device(2, "sm_100a");
    assert(cuda_dev->device_count() == 2);
    cuda_dev->set_device(1);
    assert(cuda_dev->current_device() == 1);
    assert(cuda_dev->properties(1).arch_name == "sm_100a");
    assert(cuda_dev->total_memory(1) == 192ull * 1024ull * 1024ull * 1024ull);

    auto sm120_dev = create_cuda_device(1, "sm_120");
    assert(sm120_dev->properties(0).arch_name == "sm_120");
    assert(sm120_dev->properties(0).compute_units == 70);
    assert(sm120_dev->total_memory(0) == 16ull * 1024ull * 1024ull * 1024ull);

    auto hip_dev = create_hip_device(2, "gfx942");
    assert(hip_dev->device_count() == 2);
    hip_dev->set_device(1);
    assert(hip_dev->current_device() == 1);
    assert(hip_dev->properties(1).arch_name == "gfx942");
    assert(hip_dev->total_memory(1) == 192ull * 1024ull * 1024ull * 1024ull);

    // Verify CachingAllocator 256B alignment and free-list block reuse.
    auto alloc = create_caching_allocator();
    void* p1 = alloc->allocate(4096, 256);
    assert(p1 != nullptr);
    assert((reinterpret_cast<uintptr_t>(p1) % 256u) == 0);
    alloc->deallocate(p1);

    void* p2 = alloc->allocate(4096, 256);
    assert(p2 == p1);
    auto st = alloc->stats();
    assert(st.cache_hits == 1 && st.cache_misses == 1);
    alloc->deallocate(p2);

    // Verify TensorBuffer host upload, peer copy, and host readback.
    TensorBuffer buf_a(*alloc, {4, 4}, sizeof(float), 0);
    TensorBuffer buf_b(*alloc, {4, 4}, sizeof(float), 1);
    std::vector<float> host_in(16, 3.25f);
    std::vector<float> host_out(16, 0.0f);
    buf_a.copy_from_host(host_in.data(), host_in.size() * sizeof(float));
    buf_b.copy_from_peer(buf_a);
    buf_b.copy_to_host(host_out.data(), host_out.size() * sizeof(float));
    assert(host_out[0] == 3.25f && host_out[15] == 3.25f);

    // Verify stream, event sync, and graph capture/replay lifecycle.
    void* stream = create_execution_stream(0);
    void* ev = create_event();
    record_event(ev, stream);
    stream_wait_event(stream, ev);
    begin_graph_capture(stream);
    void* graph = end_graph_capture(stream);
    assert(graph != nullptr);
    assert(replay_captured_graph(graph, stream));
    destroy_captured_graph(graph);
    destroy_event(ev);
    destroy_execution_stream(stream);
    return 0;
}
