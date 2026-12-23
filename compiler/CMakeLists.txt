# Build target for the ATLAS middle-end compiler analysis, transformation, and optimization passes.
add_library(atlas_compiler STATIC
    analysis/dependence_analysis.cpp
    analysis/memory_footprint.cpp
    analysis/bank_conflict_analysis.cpp
    analysis/liveness_analysis.cpp
    transformation/loop_tiling.cpp
    transformation/loop_unrolling.cpp
    transformation/loop_fusion.cpp
    transformation/vectorization.cpp
    optimization/memory_coalescing.cpp
    optimization/shared_mem_promotion.cpp
    optimization/swizzling.cpp
    optimization/software_pipelining.cpp
    scheduling/primitives.cpp
    scheduling/auto_scheduler.cpp
    bufferization/tensor_to_memref.cpp
    bufferization/inplace_analysis.cpp
    bufferization/storage_rewrite.cpp
    codegen/kernel_signature.cpp
    codegen/host_stub_generator.cpp
)
target_link_libraries(atlas_compiler PUBLIC atlas_ir)
