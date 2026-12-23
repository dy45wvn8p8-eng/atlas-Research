# Build static and shared C++ bridge libraries linking Python DSL to the ATLAS stack.
add_library(atlas_pybind_bridge STATIC pybind_bridge.cpp)
target_link_libraries(atlas_pybind_bridge PUBLIC atlas_ir atlas_compiler atlas_backends atlas_runtime atlas_autotuning atlas_kernel_library)

add_library(atlas_bridge SHARED pybind_bridge.cpp)
target_link_libraries(atlas_bridge PUBLIC atlas_ir atlas_compiler atlas_backends atlas_runtime atlas_autotuning atlas_kernel_library)
