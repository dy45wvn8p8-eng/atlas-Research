# Build lightweight C++ registry for the materialized multi-target GEMM kernel library.
add_library(atlas_kernel_library STATIC
    manifest/kernel_registry.cpp
    manifest/registry_a100.cpp
    manifest/registry_h100.cpp
    manifest/registry_h200.cpp
    manifest/registry_b200.cpp
    manifest/registry_cdna1.cpp
    manifest/registry_cdna2.cpp
    manifest/registry_cdna3.cpp
)
target_include_directories(atlas_kernel_library PUBLIC ${CMAKE_SOURCE_DIR})
