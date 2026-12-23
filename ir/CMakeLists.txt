# Build target for the ATLAS Intermediate Representation (IR) library.
add_library(atlas_ir STATIC
    core/printer.cpp
)
target_include_directories(atlas_ir PUBLIC ${CMAKE_SOURCE_DIR})
