# Top-level CMake configuration for the ATLAS compiler and runtime stack.
cmake_minimum_required(VERSION 3.20)
project(ATLAS LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

enable_testing()

include_directories(${CMAKE_CURRENT_SOURCE_DIR})

add_subdirectory(ir)
add_subdirectory(compiler)
add_subdirectory(backends)
add_subdirectory(runtime)
add_subdirectory(autotuning)
add_subdirectory(generated)
add_subdirectory(frontend/parser)
add_subdirectory(tests)
