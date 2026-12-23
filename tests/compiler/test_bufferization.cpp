#include <cassert>
#include "compiler/optimization/pass_manager.h"
#include "ir/core/builder.h"
#include "ir/gpu/gpu_ops.h"

int main() {
    using namespace atlas::ir;
    using namespace atlas::compiler;

    // Verify disjoint shared memory live intervals alias the same 128B-aligned offset.
    IRContext ctx;
    Region region;
    IRBuilder builder(ctx);
    builder.set_insertion_region(&region);

    Value* s1 = ctx.create_tensor_value(ScalarType::kFP16, {128, 64}, "stage_a");
    Value* s2 = ctx.create_tensor_value(ScalarType::kFP16, {128, 64}, "epilogue_stage");
    Value* dummy = ctx.create_value(Type{ScalarType::kFP16, 1}, nullptr, "use");

    gpu::MemRefDescriptor d1{"stage_a", ScalarType::kFP16, {128, 64}, {}, gpu::AddressSpace::kShared, 128, 0, 0};
    gpu::MemRefDescriptor d2{"epilogue_stage", ScalarType::kFP16, {128, 64}, {}, gpu::AddressSpace::kShared, 128, 0, 0};

    auto* alloc1 = builder.create<gpu::AllocOp>(s1, d1);
    builder.create<gpu::TileCopyOp>(s1, dummy, gpu::AddressSpace::kShared, gpu::AddressSpace::kLocal, 128, 64);
    auto* alloc2 = builder.create<gpu::AllocOp>(s2, d2);

    size_t total = bufferization::run_storage_rewrite(region, nullptr);
    assert(alloc1->desc().offset_bytes == 0);
    assert(alloc2->desc().offset_bytes == 0);
    assert(total == 128 * 64 * 2);
    return 0;
}
