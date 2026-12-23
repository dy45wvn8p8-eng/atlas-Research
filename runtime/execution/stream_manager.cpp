#include <atomic>
#include <cstdint>
#include "runtime/device/device_api.h"

namespace atlas::runtime {

namespace {

struct StreamHandle {
    uint64_t id = 0;
    int device_id = 0;
    uint64_t completed_ops = 0;
};

struct EventHandle {
    uint64_t id = 0;
    uint64_t recorded_seq = 0;
    bool recorded = false;
};

std::atomic<uint64_t> g_stream_counter{0};
std::atomic<uint64_t> g_event_counter{0};

} // namespace

// Creates an asynchronous GPU execution stream bound to a device ordinal.
void* create_execution_stream(int device_id) {
    return new StreamHandle{++g_stream_counter, device_id, 0};
}

void destroy_execution_stream(void* stream) {
    delete static_cast<StreamHandle*>(stream);
}

void synchronize_stream(void* stream) {
    if (auto* s = static_cast<StreamHandle*>(stream)) ++s->completed_ops;
}

void* create_event() {
    return new EventHandle{++g_event_counter, 0, false};
}

void record_event(void* event, void* stream) {
    auto* ev = static_cast<EventHandle*>(event);
    auto* st = static_cast<StreamHandle*>(stream);
    if (!ev) return;
    ev->recorded = true;
    ev->recorded_seq = st ? ++st->completed_ops : 1;
}

void stream_wait_event(void* stream, void* event) {
    auto* ev = static_cast<EventHandle*>(event);
    auto* st = static_cast<StreamHandle*>(stream);
    if (ev && st && ev->recorded) {
        if (st->completed_ops < ev->recorded_seq) st->completed_ops = ev->recorded_seq;
    }
}

void destroy_event(void* event) {
    delete static_cast<EventHandle*>(event);
}

} // namespace atlas::runtime
