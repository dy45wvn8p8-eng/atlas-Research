#pragma once
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>
#include "ir/core/type.h"

namespace atlas::ir {

class Op;
class Region;
class IRVisitor;

// Extensible typed attribute payload attached to IR operations by passes.
using AttrValue = std::variant<int64_t, double, bool, std::string, std::vector<int64_t>>;

// Base class for all uniquely identified nodes in the ATLAS IR hierarchy.
class IRNode {
public:
    virtual ~IRNode() = default;
    uint64_t id() const { return id_; }
    void set_id(uint64_t id) { id_ = id; }
protected:
    uint64_t id_ = 0;
};

// SSA value carrying element type, optional shape metadata, and defining op link.
class Value : public IRNode {
public:
    explicit Value(Type type, Op* defining_op = nullptr, std::string name = "")
        : type_(type), defining_op_(defining_op), name_(std::move(name)) {}

    Type type() const { return type_; }
    Op* defining_op() const { return defining_op_; }
    void set_defining_op(Op* op) { defining_op_ = op; }
    const std::string& name() const { return name_; }
    void set_name(std::string name) { name_ = std::move(name); }
    const std::vector<int64_t>& shape() const { return shape_; }
    void set_shape(std::vector<int64_t> shape) { shape_ = std::move(shape); }
    const std::vector<int64_t>& strides() const { return strides_; }
    void set_strides(std::vector<int64_t> strides) { strides_ = std::move(strides); }

    std::string ssa_name() const {
        return name_.empty() ? ("%v" + std::to_string(id_)) : ("%" + name_);
    }
private:
    Type type_;
    Op* defining_op_;
    std::string name_;
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
};

// Abstract base class for all operations across tensor, affine, GPU, and vendor dialects.
class Op : public IRNode {
public:
    virtual ~Op() = default;
    virtual const char* op_name() const = 0;

    // Dispatches to the dialect-extensible IR visitor.
    virtual void accept(IRVisitor& visitor);

    // Returns child regions owned by structured ops such as loops and kernels.
    virtual std::vector<Region*> nested_regions() const { return {}; }

    // Prints operation-specific attributes in canonical textual IR form.
    virtual void print_extra(std::ostream& os) const { (void)os; }

    const std::vector<Value*>& operands() const { return operands_; }
    const std::vector<Value*>& results() const { return results_; }
    void set_operands(std::vector<Value*> ops) { operands_ = std::move(ops); }
    void set_results(std::vector<Value*> res) { results_ = std::move(res); }

    // Stores or queries pass-attached metadata attributes without changing op schemas.
    void set_attr(const std::string& key, AttrValue val) { attrs_[key] = std::move(val); }
    bool has_attr(const std::string& key) const { return attrs_.find(key) != attrs_.end(); }
    const std::unordered_map<std::string, AttrValue>& attrs() const { return attrs_; }

    template <typename T>
    T get_attr_or(const std::string& key, T fallback) const {
        auto it = attrs_.find(key);
        if (it == attrs_.end()) return fallback;
        if (auto* p = std::get_if<T>(&it->second)) return *p;
        return fallback;
    }

protected:
    std::vector<Value*> operands_;
    std::vector<Value*> results_;
    std::unordered_map<std::string, AttrValue> attrs_;
};

// Ordered sequence of IR operations forming a lexical scope or loop body.
class Region : public IRNode {
public:
    void append_op(std::unique_ptr<Op> op) { ops_.push_back(std::move(op)); }

    void insert_op(size_t index, std::unique_ptr<Op> op) {
        if (index >= ops_.size()) ops_.push_back(std::move(op));
        else ops_.insert(ops_.begin() + static_cast<std::ptrdiff_t>(index), std::move(op));
    }

    void clear() { ops_.clear(); }
    const std::vector<std::unique_ptr<Op>>& ops() const { return ops_; }
    std::vector<std::unique_ptr<Op>>& mutable_ops() { return ops_; }
    bool empty() const { return ops_.empty(); }
    size_t size() const { return ops_.size(); }

    // Stores region-level metadata such as target architecture or lowered kernel name.
    void set_attr(const std::string& key, AttrValue val) { attrs_[key] = std::move(val); }
    bool has_attr(const std::string& key) const { return attrs_.find(key) != attrs_.end(); }
    const std::unordered_map<std::string, AttrValue>& attrs() const { return attrs_; }

    template <typename T>
    T get_attr_or(const std::string& key, T fallback) const {
        auto it = attrs_.find(key);
        if (it == attrs_.end()) return fallback;
        if (auto* p = std::get_if<T>(&it->second)) return *p;
        return fallback;
    }

private:
    std::vector<std::unique_ptr<Op>> ops_;
    std::unordered_map<std::string, AttrValue> attrs_;
};

// Serializes an IR region and all nested regions into canonical textual IR.
void print_region(const Region& region, std::ostream& os, int indent = 0);
std::string region_to_string(const Region& region);

} // namespace atlas::ir
