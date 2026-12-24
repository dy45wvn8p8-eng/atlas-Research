# Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions (M, N, K)`$ across # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` (# Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` (BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | (M, N, K)`$ | `none` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | 0`$ | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | 0`$ | `0.00` |
| `kRowParallel` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | (M, N, \lceil K/P \rceil)`$ | `all_reduce` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | M \cdot N \cdot b_{\text{out}}`$ | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | \frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | (M, N, \lceil K/P \rceil)`$ | `all_reduce` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | M \cdot N \cdot b_{\text{out}}`$ | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | \frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | (M, \lceil N/P \rceil, K)`$ | `all_gather` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | M \cdot N \cdot b_{\text{out}}`$ | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | \frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | (\lceil M/S \rceil, \lceil N/S \rceil, \lceil K/S \rceil)`$, # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | $``(\lceil M/S \rceil, \lceil N/S \rceil, \lceil K/S \rceil)`$, S=\lfloor\sqrt{P}\rfloor`$ | `all_gather_2d` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | $``(\lceil M/S \rceil, \lceil N/S \rceil, \lceil K/S \rceil)`$, $``S=\lfloor\sqrt{P}\rfloor`$ | `all_gather_2d` | (M_{\text{loc}}K + K N_{\text{loc}}) \cdot b_{\text{in}}`$ | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | $``(\lceil M/S \rceil, \lceil N/S \rceil, \lceil K/S \rceil)`$, $``S=\lfloor\sqrt{P}\rfloor`$ | `all_gather_2d` | $``(M_{\text{loc}}K + K N_{\text{loc}}) \cdot b_{\text{in}}`$ | \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kFusedAllGatherGemm` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | $``(\lceil M/S \rceil, \lceil N/S \rceil, \lceil K/S \rceil)`$, $``S=\lfloor\sqrt{P}\rfloor`$ | `all_gather_2d` | $``(M_{\text{loc}}K + K N_{\text{loc}}) \cdot b_{\text{in}}`$ | $``\frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kFusedAllGatherGemm` | (M, \lceil N/P \rceil, K)`$ | `fused_all_gather_gemm` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | $``(\lceil M/S \rceil, \lceil N/S \rceil, \lceil K/S \rceil)`$, $``S=\lfloor\sqrt{P}\rfloor`$ | `all_gather_2d` | $``(M_{\text{loc}}K + K N_{\text{loc}}) \cdot b_{\text{in}}`$ | $``\frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kFusedAllGatherGemm` | $``(M, \lceil N/P \rceil, K)`$ | `fused_all_gather_gemm` | M \cdot K \cdot b_{\text{in}}`$ | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | $``(\lceil M/S \rceil, \lceil N/S \rceil, \lceil K/S \rceil)`$, $``S=\lfloor\sqrt{P}\rfloor`$ | `all_gather_2d` | $``(M_{\text{loc}}K + K N_{\text{loc}}) \cdot b_{\text{in}}`$ | $``\frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kFusedAllGatherGemm` | $``(M, \lceil N/P \rceil, K)`$ | `fused_all_gather_gemm` | $``M \cdot K \cdot b_{\text{in}}`$ | \frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | **`0.72`** |
| `kFusedGemmReduceScatter` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | $``(\lceil M/S \rceil, \lceil N/S \rceil, \lceil K/S \rceil)`$, $``S=\lfloor\sqrt{P}\rfloor`$ | `all_gather_2d` | $``(M_{\text{loc}}K + K N_{\text{loc}}) \cdot b_{\text{in}}`$ | $``\frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kFusedAllGatherGemm` | $``(M, \lceil N/P \rceil, K)`$ | `fused_all_gather_gemm` | $``M \cdot K \cdot b_{\text{in}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | **`0.72`** |
| `kFusedGemmReduceScatter` | (M, N, \lceil K/P \rceil)`$ | `fused_gemm_reduce_scatter` | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | $``(\lceil M/S \rceil, \lceil N/S \rceil, \lceil K/S \rceil)`$, $``S=\lfloor\sqrt{P}\rfloor`$ | `all_gather_2d` | $``(M_{\text{loc}}K + K N_{\text{loc}}) \cdot b_{\text{in}}`$ | $``\frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kFusedAllGatherGemm` | $``(M, \lceil N/P \rceil, K)`$ | `fused_all_gather_gemm` | $``M \cdot K \cdot b_{\text{in}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | **`0.72`** |
| `kFusedGemmReduceScatter` | $``(M, N, \lceil K/P \rceil)`$ | `fused_gemm_reduce_scatter` | M \cdot N \cdot b_{\text{out}}`$ | # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | $``(\lceil M/S \rceil, \lceil N/S \rceil, \lceil K/S \rceil)`$, $``S=\lfloor\sqrt{P}\rfloor`$ | `all_gather_2d` | $``(M_{\text{loc}}K + K N_{\text{loc}}) \cdot b_{\text{in}}`$ | $``\frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kFusedAllGatherGemm` | $``(M, \lceil N/P \rceil, K)`$ | `fused_all_gather_gemm` | $``M \cdot K \cdot b_{\text{in}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | **`0.72`** |
| `kFusedGemmReduceScatter` | $``(M, N, \lceil K/P \rceil)`$ | `fused_gemm_reduce_scatter` | $``M \cdot N \cdot b_{\text{out}}`$ | \frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | **`0.75`** |

### Why Flux-Style Overlap Matters at B200 / MI300X Speeds (Analytical Estimate)
Under the analytical roofline + collective model (`ESTIMATED_MODEL`, unverified on physical hardware), serialized collective epilogues quickly dominate runtime on high-TFLOPS GPUs. For `4096 × 4096 × 16384` FP16 on 8× B200 (1800 GB/s nominal NVLink 5.0):
- Serialized `row_parallel` AllReduce adds an estimated `32.6 us` after local compute (`8,274.4 TFLOPS` estimated).
- Overlapped `fused_gemm_rs` assumes 75% overlap of the `16.3 us` ReduceScatter behind active tiles using EVT `__threadfence_system()` tile signals, giving a modeled total latency of **`37.9 us` (`14,507.1 TFLOPS` estimated)** — a modeled **1.75× scale-out speedup** over serialized AllReduce.

---

## 4. Interconnect Bandwidth Model Parameters & Host-Side Collective Verification

*Note: Bandwidths below are nominal vendor hardware specs used by the analytical latency model; collective verification tests validate host-side multi-rank arithmetic semantics and modeled latency ordering, not physical NVLink/xGMI throughput.*

| Vendor Backend | Target GPUs | Interconnect | Modeled Link BW | Collective Verification (Host-Side / Model) |
| :--- | :--- | :--- | ---: | :--- |
| `NcclCommunicator` (`nccl_comm.cpp`) | A100 | NVLink 3.0 | 600 GB/s | Shared rendezvous state executes exact FP32 `all_reduce`, `all_gather`, `reduce_scatter` across # Heterogeneous & Multi-GPU Scale-Out Runtime (Code-Grounded Specification)

> **Hardware Verification Notice**: All multi-GPU latency formulas, Flux overlap ratios (`0.72` / `0.75`), scale-out TFLOPS/speedup numbers, and interconnect bandwidth figures in this document are **analytical model estimates (`ESTIMATED_MODEL`)**, not measurements taken on physical multi-GPU NVLink/xGMI hardware. Collective verification tests run host-side in-process multi-rank semantics rather than physical GPU cluster benchmarks.

## 1. Runtime Subsystem Map (`runtime/`)

| Subdirectory | Files | Key Classes & Functions | Implementation Highlights |
| :--- | :--- | :--- | :--- |
| `runtime/device/` | `device_api.h`, `cuda_device.cpp`, `hip_device.cpp` | `DeviceAPI`, `create_cuda_device()`, `create_hip_device()` | Abstracts device selection, sync, and properties across `sm_80`, `sm_90a` (H100/H200), `sm_100a`, `gfx908`, `gfx90a`, `gfx942` |
| `runtime/memory/` | `allocator.h`, `caching_allocator.cpp`, `tensor_buffer.cpp` | `Allocator`, `CachingAllocator`, `TensorBuffer`, `AllocatorStats` | Thread-safe (`std::mutex`) 256B-aligned size-classed free-list pool (`std::map<size_t, vector<void*>>`) reusing blocks up to `2x` bucket size; tracks `allocated_bytes`, `reserved_bytes`, `peak_allocated_bytes`, `cache_hits`, `cache_misses` |
| `runtime/execution/` | `stream_manager.cpp`, `kernel_launcher.cpp`, `graph_capture.cpp` | `create_execution_stream()`, `record_event()`, `stream_wait_event()`, `launch_gpu_kernel()`, `begin_graph_capture()`, `replay_captured_graph()` | Validates `grid > 0`, `block > 0`, `block_x * block_y * block_z <= 1024`; manages atomic stream/event sequences and CUDA/HIP graph capture/instantiation/replay state |
| `runtime/module/` | `binary_loader.cpp`, `metadata_parser.cpp` | `parse_kernel_metadata()`, `load_binary_module()`, `get_kernel_symbol()` | Parses both raw ELF (`0x7f ELF`) CUBIN/HSACO images and `ATLAS_BIN_V1` containers (`vendor`, `arch`, `format`, `registers`, `shared_mem_bytes`, `symbol`, payload byte length) |
| `runtime/distributed/` | `communicator.h`, `nccl_comm.cpp`, `rccl_comm.cpp`, `ipc_p2p.cpp` | `Communicator`, `DistributedGemmPlan`, `plan_distributed_gemm()`, `create_nccl_communicator_group()`, `create_rccl_communicator_group()`, `enable_peer_access()`, `export_ipc_memory_handle()` | Multi-rank collective math (`all_reduce`, `all_gather`, `reduce_scatter`), Flux overlap modeling, and 64-byte magic-tagged (`0x41544C4153495043`) P2P IPC handles |

---

## 2. Caching Memory Pool Mechanics (`runtime/memory/caching_allocator.cpp`)

To eliminate repeated `cudaMalloc`/`hipMalloc` synchronization stalls during GEMM autotuning and Split-K/Stream-K workspace allocation:
1. Incoming allocation requests are aligned to `align = max(256, alignment)` and rounded up to `bucket = ceil(num_bytes / align) * align`.
2. `free_pools_.lower_bound(bucket)` finds the smallest cached block `>= bucket`. If `it->first <= bucket * 2`, the block is returned immediately (`cache_hits++`, zero OS allocation).
3. Otherwise `posix_memalign(&ptr, align, bucket)` allocates a fresh 256B-aligned block (`cache_misses++`, updates `reserved_bytes` and `peak_allocated_bytes`).
4. `deallocate(ptr)` returns the block to `free_pools_[sz]` rather than releasing to the OS; destructor frees all active and pooled pointers cleanly.

---

## 3. Distributed GEMM Sharding & Flux Overlap (`runtime/distributed/communicator.h`)

`plan_distributed_gemm(spec, target)` partitions $``(M, N, K)`$ across $``P = \text{world\_size}`$ GPUs and models collective latency using `target.interconnect_bandwidth_gbps` ($``BW_{\text{link}}`$):

| `GemmShardingKind` | Local Per-Rank Shape | Collective Op | Comm Volume / Rank | Latency Formula (`estimated_comm_us`) | Overlap Ratio |
| :--- | :--- | :--- | :--- | :--- | :-: |
| `kReplicated` | $``(M, N, K)`$ | `none` | $``0`$ | $``0`$ | `0.00` |
| `kRowParallel` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSplitK` | $``(M, N, \lceil K/P \rceil)`$ | `all_reduce` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{2(P-1)}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kColumnParallel` | $``(M, \lceil N/P \rceil, K)`$ | `all_gather` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kSumma2D` | $``(\lceil M/S \rceil, \lceil N/S \rceil, \lceil K/S \rceil)`$, $``S=\lfloor\sqrt{P}\rfloor`$ | `all_gather_2d` | $``(M_{\text{loc}}K + K N_{\text{loc}}) \cdot b_{\text{in}}`$ | $``\frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | `0.00` |
| `kFusedAllGatherGemm` | $``(M, \lceil N/P \rceil, K)`$ | `fused_all_gather_gemm` | $``M \cdot K \cdot b_{\text{in}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | **`0.72`** |
| `kFusedGemmReduceScatter` | $``(M, N, \lceil K/P \rceil)`$ | `fused_gemm_reduce_scatter` | $``M \cdot N \cdot b_{\text{out}}`$ | $``\frac{P-1}{P} \cdot \frac{\text{bytes}}{BW_{\text{link}} \cdot 10^3}`$ | **`0.75`** |

### Why Flux-Style Overlap Matters at B200 / MI300X Speeds (Analytical Estimate)
Under the analytical roofline + collective model (`ESTIMATED_MODEL`, unverified on physical hardware), serialized collective epilogues quickly dominate runtime on high-TFLOPS GPUs. For `4096 × 4096 × 16384` FP16 on 8× B200 (1800 GB/s nominal NVLink 5.0):
- Serialized `row_parallel` AllReduce adds an estimated `32.6 us` after local compute (`8,274.4 TFLOPS` estimated).
- Overlapped `fused_gemm_rs` assumes 75% overlap of the `16.3 us` ReduceScatter behind active tiles using EVT `__threadfence_system()` tile signals, giving a modeled total latency of **`37.9 us` (`14,507.1 TFLOPS` estimated)** — a modeled **1.75× scale-out speedup** over serialized AllReduce.

---

## 4. Interconnect Bandwidth Model Parameters & Host-Side Collective Verification

*Note: Bandwidths below are nominal vendor hardware specs used by the analytical latency model; collective verification tests validate host-side multi-rank arithmetic semantics and modeled latency ordering, not physical NVLink/xGMI throughput.*

| Vendor Backend | Target GPUs | Interconnect | Modeled Link BW | Collective Verification (Host-Side / Model) |
| :--- | :--- | :--- | ---: | :--- |
| `NcclCommunicator` (`nccl_comm.cpp`) | A100 | NVLink 3.0 | 600 GB/s | Shared rendezvous state executes exact FP32 `all_reduce`, `all_gather`, `reduce_scatter` across P`$ ranks without single-thread deadlock |
| `NcclCommunicator` (`nccl_comm.cpp`) | H100 / H200 | NVLink 4.0 | 900 GB/s | Verified in `tests/runtime/test_module_loader.cpp` |
| `NcclCommunicator` (`nccl_comm.cpp`) | B200 | NVLink 5.0 | 1,800 GB/s | 2× lower comm latency than H100 (`test_multi_gpu_comm.py`) |
| `RcclCommunicator` (`rccl_comm.cpp`) | CDNA1 MI100 | xGMI / PCIe | 276 GB/s | Exact multi-rank collective semantics |
| `RcclCommunicator` (`rccl_comm.cpp`) | CDNA2 MI250X | xGMI | 400 GB/s | Exact multi-rank collective semantics |
| `RcclCommunicator` (`rccl_comm.cpp`) | CDNA3 MI300X | xGMI Infinity Fabric | 896 GB/s | >2× lower comm latency than CDNA2 (`test_multi_gpu_comm.py`) |
