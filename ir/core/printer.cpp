#include <algorithm>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>
#include "ir/core/ir_node.h"
#include "ir/core/visitor.h"

namespace atlas::ir {

// Key virtual method anchoring Op vtable/typeinfo in libatlas_ir.
void Op::accept(IRVisitor& visitor) {
    visitor.visit_op(*this);
}

namespace {

// Formats a typed attribute payload into a deterministic single-line representation.
void print_attr_value(const AttrValue& val, std::ostream& os) {
    if (auto* v = std::get_if<int64_t>(&val)) {
        os << *v;
    } else if (auto* v = std::get_if<double>(&val)) {
        os << *v;
    } else if (auto* v = std::get_if<bool>(&val)) {
        os << (*v ? "true" : "false");
    } else if (auto* v = std::get_if<std::string>(&val)) {
        os << "\"" << *v << "\"";
    } else if (auto* v = std::get_if<std::vector<int64_t>>(&val)) {
        os << "[";
        for (size_t i = 0; i < v->size(); ++i) {
            if (i > 0) os << ", ";
            os << (*v)[i];
        }
        os << "]";
    }
}

// Prints sorted attribute dictionary to guarantee reproducible IR dumps.
void print_attrs(const std::unordered_map<std::string, AttrValue>& attrs, std::ostream& os) {
    if (attrs.empty()) return;
    std::vector<std::string> keys;
    keys.reserve(attrs.size());
    for (const auto& kv : attrs) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    os << " {";
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i > 0) os << ", ";
        os << keys[i] << " = ";
        print_attr_value(attrs.at(keys[i]), os);
    }
    os << "}";
}

} // namespace

// Recursively dumps operations, SSA operands/results, attributes, and nested regions.
void print_region(const Region& region, std::ostream& os, int indent) {
    std::string pad(static_cast<size_t>(indent) * 2, ' ');
    if (indent == 0 && !region.attrs().empty()) {
        os << "// region";
        print_attrs(region.attrs(), os);
        os << "\n";
    }
    for (const auto& op : region.ops()) {
        os << pad;
        if (!op->results().empty()) {
            for (size_t i = 0; i < op->results().size(); ++i) {
                if (i > 0) os << ", ";
                os << (op->results()[i] ? op->results()[i]->ssa_name() : "%null");
            }
            os << " = ";
        }
        os << op->op_name();
        if (!op->operands().empty()) {
            os << "(";
            for (size_t i = 0; i < op->operands().size(); ++i) {
                if (i > 0) os << ", ";
                os << (op->operands()[i] ? op->operands()[i]->ssa_name() : "%null");
            }
            os << ")";
        }
        op->print_extra(os);
        print_attrs(op->attrs(), os);
        auto children = op->nested_regions();
        if (!children.empty()) {
            os << " {\n";
            for (const Region* child : children) {
                if (child) print_region(*child, os, indent + 1);
            }
            os << pad << "}\n";
        } else {
            os << "\n";
        }
    }
}

std::string region_to_string(const Region& region) {
    std::ostringstream oss;
    print_region(region, oss, 0);
    return oss.str();
}

} // namespace atlas::ir
