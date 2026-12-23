#include <algorithm>
#include <cstring>
#include <numeric>
#include "runtime/memory/allocator.h"

namespace atlas::runtime {

TensorBuffer::TensorBuffer(Allocator& allocator, std::vector<int64_t> shape, size_t elem_bytes, int device_id)
    : allocator_(&allocator), elem_bytes_(std::max<size_t>(1u, elem_bytes)),
      device_id_(device_id), shape_(std::move(shape)) {
    size_t elems = shape_.empty() ? 0 : 1;
    for (int64_t d : shape_) elems *= static_cast<size_t>(std::max<int64_t>(0, d));
    byte_size_ = elems * elem_bytes_;
    if (byte_size_ > 0) data_ = allocator_->allocate(byte_size_, 256);
}

TensorBuffer::~TensorBuffer() {
    if (allocator_ && data_) allocator_->deallocate(data_);
}

TensorBuffer::TensorBuffer(TensorBuffer&& other) noexcept
    : allocator_(other.allocator_), data_(other.data_), byte_size_(other.byte_size_),
      elem_bytes_(other.elem_bytes_), device_id_(other.device_id_), shape_(std::move(other.shape_)) {
    other.data_ = nullptr;
    other.byte_size_ = 0;
}

TensorBuffer& TensorBuffer::operator=(TensorBuffer&& other) noexcept {
    if (this != &other) {
        if (allocator_ && data_) allocator_->deallocate(data_);
        allocator_ = other.allocator_;
        data_ = other.data_;
        byte_size_ = other.byte_size_;
        elem_bytes_ = other.elem_bytes_;
        device_id_ = other.device_id_;
        shape_ = std::move(other.shape_);
        other.data_ = nullptr;
        other.byte_size_ = 0;
    }
    return *this;
}

void TensorBuffer::copy_from_host(const void* src, size_t bytes) {
    if (!src || !data_ || bytes == 0) return;
    std::memcpy(data_, src, std::min(bytes, byte_size_));
}

void TensorBuffer::copy_to_host(void* dst, size_t bytes) const {
    if (!dst || !data_ || bytes == 0) return;
    std::memcpy(dst, data_, std::min(bytes, byte_size_));
}

void TensorBuffer::copy_from_peer(const TensorBuffer& peer) {
    if (!data_ || !peer.data_) return;
    std::memcpy(data_, peer.data_, std::min(byte_size_, peer.byte_size_));
}

} // namespace atlas::runtime
