#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>
#include "runtime/memory/allocator.h"

namespace atlas::runtime {

namespace {

// Thread-safe caching pool reusing aligned allocations by size class to avoid OS malloc overhead.
class CachingAllocator : public Allocator {
public:
    ~CachingAllocator() override {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto& kv : free_pools_) {
            for (void* p : kv.second) std::free(p);
        }
        for (auto& kv : active_sizes_) {
            std::free(kv.first);
        }
    }

    void* allocate(size_t num_bytes, size_t alignment) override {
        if (num_bytes == 0) return nullptr;
        size_t align = std::max<size_t>(256u, alignment);
        // Round allocation requests up to multiples of alignment to improve pool reuse.
        size_t bucket = ((num_bytes + align - 1) / align) * align;

        std::lock_guard<std::mutex> lock(mu_);
        auto it = free_pools_.lower_bound(bucket);
        if (it != free_pools_.end() && !it->second.empty() && it->first <= bucket * 2) {
            void* ptr = it->second.back();
            it->second.pop_back();
            size_t actual_sz = it->first;
            if (it->second.empty()) free_pools_.erase(it);
            active_sizes_[ptr] = actual_sz;
            stats_.allocated_bytes += actual_sz;
            stats_.peak_allocated_bytes = std::max(stats_.peak_allocated_bytes, stats_.allocated_bytes);
            ++stats_.cache_hits;
            return ptr;
        }

        void* ptr = nullptr;
        if (posix_memalign(&ptr, align, bucket) != 0 || !ptr) return nullptr;
        active_sizes_[ptr] = bucket;
        stats_.allocated_bytes += bucket;
        stats_.reserved_bytes += bucket;
        stats_.peak_allocated_bytes = std::max(stats_.peak_allocated_bytes, stats_.allocated_bytes);
        ++stats_.cache_misses;
        return ptr;
    }

    void deallocate(void* ptr) override {
        if (!ptr) return;
        std::lock_guard<std::mutex> lock(mu_);
        auto it = active_sizes_.find(ptr);
        if (it == active_sizes_.end()) return;
        size_t sz = it->second;
        active_sizes_.erase(it);
        stats_.allocated_bytes = (stats_.allocated_bytes >= sz) ? (stats_.allocated_bytes - sz) : 0;
        free_pools_[sz].push_back(ptr);
    }

    AllocatorStats stats() const override {
        std::lock_guard<std::mutex> lock(mu_);
        return stats_;
    }

private:
    mutable std::mutex mu_;
    std::map<size_t, std::vector<void*>> free_pools_;
    std::unordered_map<void*, size_t> active_sizes_;
    AllocatorStats stats_;
};

} // namespace

std::unique_ptr<Allocator> create_caching_allocator() {
    return std::make_unique<CachingAllocator>();
}

} // namespace atlas::runtime
