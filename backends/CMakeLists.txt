# Build target for vendor-neutral and vendor-specific (NVIDIA CUDA / AMD HIP) backends.
add_library(atlas_backends STATIC
    common/jit_cache.cpp
    nvidia/target/nvrtc_compiler.cpp
    nvidia/lowering/gpu_to_nvgpu.cpp
    nvidia/codegen/cuda_codegen.cpp
    nvidia/codegen/mma_emitter.cpp
    nvidia/arch_passes/async_copy_pass.cpp
    nvidia/arch_passes/warp_specialization.cpp
    amd/target/hiprtc_compiler.cpp
    amd/lowering/gpu_to_amdgpu.cpp
    amd/codegen/hip_codegen.cpp
    amd/codegen/mfma_emitter.cpp
    amd/arch_passes/lds_direct_load.cpp
    amd/arch_passes/wavefront_schedule.cpp
)
target_link_libraries(atlas_backends PUBLIC atlas_compiler ${CMAKE_DL_LIBS})
