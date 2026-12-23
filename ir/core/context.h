#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "ir/core/ir_node.h"

namespace atlas::ir {

// Owns SSA value lifetimes and allocates monotonically increasing unique IR node IDs.
class IRContext {
public:
    IRContext() = default;

    // Allocates an SSA value inside the context arena and assigns a unique ID.
    Value* create_value(Type type, Op* defining_op = nullptr, std::string name = "") {
        auto val = std::make_unique<Value>(type, defining_op, std::move(name));
        val->set_id(next_id());
        Value* ptr = val.get();
        values_.push_back(std::move(val));
        return ptr;
    }

    // Allocates a shaped tensor or buffer SSA value with explicit row-major default strides.
    Value* create_tensor_value(ScalarType scalar, std::vector<int64_t> shape,
                               std::string name = "", std::vector<int64_t> strides = {}) {
        Value* val = create_value(Type{scalar, 1}, nullptr, std::move(name));
        if (strides.empty() && !shape.empty()) {
            strides.resize(shape.size(), 1);
            for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
                strides[i] = strides[i + 1] * shape[i + 1];
            }
        }
        val->set_shape(std::move(shape));
        val->set_strides(std::move(strides));
        return val;
    }

    uint64_t next_id() { return ++counter_; }
    size_t value_count() const { return values_.size(); }

private:
    uint64_t counter_ = 0;
    std::vector<std::unique_ptr<Value>> values_;
};

} // namespace atlas::ir
