#pragma once
#include <memory>
#include <utility>
#include "ir/core/context.h"
#include "ir/core/ir_node.h"

namespace atlas::ir {

// Cursor-based helper that constructs IR operations and inserts them into the active region.
class IRBuilder {
public:
    explicit IRBuilder(IRContext& ctx) : ctx_(ctx) {}

    void set_insertion_region(Region* region) { current_region_ = region; }
    Region* insertion_region() const { return current_region_; }

    // Instantiates an operation, assigns a context ID, and links result defining pointers.
    template <typename OpT, typename... Args>
    OpT* create(Args&&... args) {
        auto op = std::make_unique<OpT>(std::forward<Args>(args)...);
        op->set_id(ctx_.next_id());
        OpT* ptr = op.get();
        for (Value* res : ptr->results()) {
            if (res && res->defining_op() == nullptr) res->set_defining_op(ptr);
        }
        if (current_region_) current_region_->append_op(std::move(op));
        return ptr;
    }

    IRContext& context() { return ctx_; }

private:
    IRContext& ctx_;
    Region* current_region_ = nullptr;
};

} // namespace atlas::ir
