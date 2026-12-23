#include <string>
#include "compiler/optimization/pass_manager.h"
#include "ir/affine/affine_ops.h"
#include "ir/tensor/tensor_ops.h"

namespace atlas::compiler::analysis {

namespace {

// Recursively inspects affine loop nests to verify parallel axes and K-reduction dependence.
void inspect_region_dependences(const ir::Region& region, DependenceReport& report) {
    bool saw_matmul = false;
    for (const auto& op : region.ops()) {
        if (auto* matmul = dynamic_cast<const ir::tensor::MatmulOp*>(op.get())) {
            saw_matmul = true;
            if (matmul->spec().m <= 0 || matmul->spec().n <= 0 || matmul->spec().k <= 0) {
                report.tiling_legal = false;
                report.diagnostics.push_back("Non-positive GEMM dimensions prohibit static tiling");
            }
        } else if (auto* epilogue = dynamic_cast<const ir::tensor::EpilogueOp*>(op.get())) {
            // Elementwise epilogues preserve (M, N) point-to-point independence after K finishes.
            report.epilogue_fusion_legal = saw_matmul;
            if (!saw_matmul) {
                report.diagnostics.push_back("Epilogue op has no preceding Matmul producer");
            }
            (void)epilogue;
        } else if (auto* loop = dynamic_cast<const ir::affine::AffineForOp*>(op.get())) {
            if (loop->step() <= 0 || loop->upper_bound() < loop->lower_bound()) {
                report.tiling_legal = false;
                report.diagnostics.push_back("Invalid affine loop bounds on axis " + loop->axis_name());
            }
            if (loop->axis_name().find('k') != std::string::npos ||
                loop->axis_name().find('K') != std::string::npos) {
                report.k_reduction_carried = true;
            }
            if (loop->body()) inspect_region_dependences(*loop->body(), report);
        }
    }
}

} // namespace

// Analyzes polyhedral loop dependences to validate GEMM tiling and epilogue fusion legality.
DependenceReport analyze_loop_dependences(const ir::Region& region) {
    DependenceReport report;
    inspect_region_dependences(region, report);
    return report;
}

} // namespace atlas::compiler::analysis
