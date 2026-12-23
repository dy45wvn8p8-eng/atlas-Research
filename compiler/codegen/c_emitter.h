#pragma once
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>
#include "backends/common/target_info.h"
#include "compiler/scheduling/schedule_tree.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::compiler::codegen {

// Base C/CUDA/HIP source emitter managing indentation levels and lexical scopes.
class CEmitter {
public:
    virtual ~CEmitter() = default;

    // RAII guard opening and closing a brace-delimited C++ scope block.
    class Scope {
    public:
        Scope(CEmitter& emitter, const std::string& header) : emitter_(emitter) {
            emitter_.emit_line(header + " {");
            emitter_.indent();
        }
        ~Scope() {
            emitter_.dedent();
            emitter_.emit_line("}");
        }
    private:
        CEmitter& emitter_;
    };

    void indent() { ++indent_level_; }
    void dedent() { if (indent_level_ > 0) --indent_level_; }

    void emit_line(const std::string& line = "") {
        if (!line.empty()) {
            emit_indent();
            stream_ << line;
        }
        stream_ << "\n";
    }

    void emit_raw(const std::string& text) { stream_ << text; }
    std::string str() const { return stream_.str(); }

protected:
    void emit_indent() { stream_ << std::string(static_cast<size_t>(indent_level_) * 4, ' '); }
    std::ostringstream stream_;
    int indent_level_ = 0;
};

// Describes a generated GPU kernel entry point and its launch configuration.
struct KernelSignature {
    std::string kernel_name;
    std::string declaration;
    uint32_t grid_x = 1;
    uint32_t grid_y = 1;
    uint32_t grid_z = 1;
    uint32_t block_x = 256;
    uint32_t cluster_x = 1;
    uint32_t cluster_y = 1;
    uint32_t min_blocks_per_cu = 1;
    size_t dynamic_shared_bytes = 0;
};

// Formats a CUDA or HIP GEMM kernel signature with launch bounds and TMA/pointer args.
KernelSignature build_gemm_kernel_signature(const std::string& kernel_name,
                                            const ir::tensor::GemmSpec& spec,
                                            const scheduling::GemmSchedule& sched,
                                            const backends::TargetInfo& target,
                                            size_t dynamic_shared_bytes);

// Generates a host-side C++ launcher stub with dynamic shared memory and collective hooks.
std::string generate_host_stub(const KernelSignature& sig,
                               const ir::tensor::GemmSpec& spec,
                               const backends::TargetInfo& target);

} // namespace atlas::compiler::codegen
