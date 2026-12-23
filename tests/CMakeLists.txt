# Build configuration for C++ unit tests across IR, compiler, backends, runtime, and autotuning.
enable_testing()

add_executable(test_ir_builder ir/test_ir_builder.cpp)
target_link_libraries(test_ir_builder PRIVATE atlas_ir)
add_test(NAME test_ir_builder COMMAND test_ir_builder)

add_executable(test_affine_map ir/test_affine_map.cpp)
target_link_libraries(test_affine_map PRIVATE atlas_ir)
add_test(NAME test_affine_map COMMAND test_affine_map)

add_executable(test_dependence compiler/test_dependence.cpp)
target_link_libraries(test_dependence PRIVATE atlas_compiler)
add_test(NAME test_dependence COMMAND test_dependence)

add_executable(test_tiling_fusion compiler/test_tiling_fusion.cpp)
target_link_libraries(test_tiling_fusion PRIVATE atlas_compiler)
add_test(NAME test_tiling_fusion COMMAND test_tiling_fusion)

add_executable(test_bufferization compiler/test_bufferization.cpp)
target_link_libraries(test_bufferization PRIVATE atlas_compiler)
add_test(NAME test_bufferization COMMAND test_bufferization)

add_executable(test_cuda_codegen backends/test_cuda_codegen.cpp)
target_link_libraries(test_cuda_codegen PRIVATE atlas_autotuning atlas_kernel_library)
add_test(NAME test_cuda_codegen COMMAND test_cuda_codegen)

add_executable(test_hip_codegen backends/test_hip_codegen.cpp)
target_link_libraries(test_hip_codegen PRIVATE atlas_autotuning atlas_kernel_library)
add_test(NAME test_hip_codegen COMMAND test_hip_codegen)

add_executable(test_mma_atom backends/test_mma_atom.cpp)
target_link_libraries(test_mma_atom PRIVATE atlas_backends)
add_test(NAME test_mma_atom COMMAND test_mma_atom)

add_executable(test_allocator runtime/test_allocator.cpp)
target_link_libraries(test_allocator PRIVATE atlas_runtime)
add_test(NAME test_allocator COMMAND test_allocator)

add_executable(test_module_loader runtime/test_module_loader.cpp)
target_link_libraries(test_module_loader PRIVATE atlas_runtime atlas_backends)
add_test(NAME test_module_loader COMMAND test_module_loader)
