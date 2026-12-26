# Build target for the ATLAS heterogeneous GPU runtime and distributed execution library.
add_library(atlas_runtime STATIC
    device/cuda_device.cpp
    device/hip_device.cpp
    memory/caching_allocator.cpp
    memory/tensor_buffer.cpp
    execution/stream_manager.cpp
    execution/kernel_launcher.cpp
    execution/graph_capture.cpp
    module/binary_loader.cpp
    module/metadata_parser.cpp
    distributed/nccl_comm.cpp
    distributed/rccl_comm.cpp
    distributed/ipc_p2p.cpp
)
target_include_directories(atlas_runtime PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(atlas_runtime PUBLIC atlas_ir)
