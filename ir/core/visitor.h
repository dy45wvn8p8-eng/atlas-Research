#pragma once
#include "ir/core/ir_node.h"

namespace atlas::ir {

// Base visitor enabling pre-order and post-order traversal across all IR dialects.
class IRVisitor {
public:
    virtual ~IRVisitor() = default;

    // Recursively walks every operation and its nested regions in lexical order.
    virtual void visit_region(Region& region) {
        for (auto& op : region.mutable_ops()) {
            if (op) op->accept(*this);
        }
    }

    virtual void visit_op(Op& op) {
        for (Region* nested : op.nested_regions()) {
            if (nested) visit_region(*nested);
        }
    }
};

} // namespace atlas::ir
