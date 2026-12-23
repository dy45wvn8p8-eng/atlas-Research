#pragma once
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>
#include "ir/core/type.h"

namespace atlas::ir::tensor {

// Memory layout convention for matrix operands in GEMM kernels.
enum class MatrixLayout : uint8_t { kRowMajor = 0, kColMajor = 1 };

// Immutable value-semantic tensor descriptor carrying shape, strides, and layout.
class TensorType {
public:
    TensorType(ScalarType element_type, std::vector<int64_t> shape,
               MatrixLayout layout = MatrixLayout::kRowMajor)
        : element_type_(element_type), shape_(std::move(shape)), layout_(layout) {
        compute_default_strides();
    }

    TensorType(ScalarType element_type, std::vector<int64_t> shape, std::vector<int64_t> strides,
               MatrixLayout layout = MatrixLayout::kRowMajor)
        : element_type_(element_type), shape_(std::move(shape)),
          strides_(std::move(strides)), layout_(layout) {}

    ScalarType element_type() const { return element_type_; }
    const std::vector<int64_t>& shape() const { return shape_; }
    const std::vector<int64_t>& strides() const { return strides_; }
    MatrixLayout layout() const { return layout_; }
    size_t rank() const { return shape_.size(); }

    // Returns total element count across all dimensions.
    int64_t num_elements() const {
        if (shape_.empty()) return 0;
        return std::accumulate(shape_.begin(), shape_.end(), int64_t{1}, std::multiplies<int64_t>());
    }

    // Returns total byte footprint required to materialize this tensor.
    int64_t byte_size() const {
        return num_elements() * static_cast<int64_t>(Type{element_type_, 1}.byte_size());
    }

    std::string to_string() const {
        std::string out = "tensor<";
        for (size_t i = 0; i < shape_.size(); ++i) {
            if (i > 0) out += "x";
            out += std::to_string(shape_[i]);
        }
        out += "x" + std::string(Type::scalar_name(element_type_)) + ">";
        return out;
    }

private:
    void compute_default_strides() {
        strides_.assign(shape_.size(), 1);
        if (shape_.size() < 2) return;
        if (layout_ == MatrixLayout::kRowMajor) {
            for (int i = static_cast<int>(shape_.size()) - 2; i >= 0; --i) {
                strides_[i] = strides_[i + 1] * shape_[i + 1];
            }
        } else {
            for (size_t i = 1; i < shape_.size(); ++i) {
                strides_[i] = strides_[i - 1] * shape_[i - 1];
            }
        }
    }

    ScalarType element_type_;
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    MatrixLayout layout_;
};

} // namespace atlas::ir::tensor
