#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace atlas::runtime {

// Allocation telemetry tracked by the caching memory pool.
struct AllocatorStats {
    size_t allocated_bytes = 0;
    size_t reserved_bytes = 0;
    size_t peak_allocated_bytes = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
};

// Abstract memory allocator interface for device HBM and pinned host buffers.
class Allocator {
public:
    virtual ~Allocator() = default;
    virtual void* allocate(size_t num_bytes, size_t alignment = 256) = 0;
    virtual void deallocate(void* ptr) = 0;
    virtual AllocatorStats stats() const = 0;
};

// Creates a thread-safe size-classed caching memory pool allocator.
std::unique_ptr<Allocator> create_caching_allocator();

// Runtime handle for a typed multi-dimensional tensor buffer backed by an Allocator.
class TensorBuffer {
public:
    TensorBuffer(Allocator& allocator, std::vector<int64_t> shape, size_t elem_bytes, int device_id = 0);
    ~TensorBuffer();

    TensorBuffer(const TensorBuffer&) = delete;
    TensorBuffer& operator=(const TensorBuffer&) = delete;
    TensorBuffer(TensorBuffer&& other) noexcept;
    TensorBuffer& operator=(TensorBuffer&& other) noexcept;

    void* data() const { return data_; }
    size_t byte_size() const { return byte_size_; }
    size_t elem_bytes() const { return elem_bytes_; }
    int device_id() const { return device_id_; }
    const std::vector<int64_t>& shape() const { return shape_; }

    // Copies bytes between host memory and this buffer.
    void copy_from_host(const void* src, size_t bytes);
    void copy_to_host(void* dst, size_t bytes) const;
    void copy_from_peer(const TensorBuffer& peer);

private:
    Allocator* allocator_ = nullptr;
    void* data_ = nullptr;
    size_t byte_size_ = 0;
    size_t elem_bytes_ = 0;
    int device_id_ = 0;
    std::vector<int64_t> shape_;
};

} // namespace atlas::runtime
