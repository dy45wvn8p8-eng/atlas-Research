# Explicit scheduling API for GEMM tiling, swizzling, pipelining, and multi-GPU scale-out.
from typing import Any, Dict, List


class Schedule:
    # Captures user-supplied loop, memory hierarchy, and distributed sharding directives.
    def __init__(self):
        self.primitives: List[Dict[str, Any]] = []
        self.sharding: str = "replicated"
        self.world_size: int = 1
        self.split_k: int = 1

    def tile(self, axis: str, factor: int) -> "Schedule":
        self.primitives.append({"op": "tile", "axis": axis, "factor": factor})
        return self

    def reorder(self, *axes: str) -> "Schedule":
        self.primitives.append({"op": "reorder", "axes": list(axes)})
        return self

    def bind(self, axis: str, thread_axis: str) -> "Schedule":
        self.primitives.append({"op": "bind", "axis": axis, "thread_axis": thread_axis})
        return self

    def cache_read(self, tensor_name: str, scope: str) -> "Schedule":
        self.primitives.append({"op": "cache_read", "tensor": tensor_name, "scope": scope})
        return self

    def cache_write(self, tensor_name: str, scope: str) -> "Schedule":
        self.primitives.append({"op": "cache_write", "tensor": tensor_name, "scope": scope})
        return self

    def swizzle(self, swizzle_bits: int = 3) -> "Schedule":
        self.primitives.append({"op": "swizzle", "bits": swizzle_bits})
        return self

    def pipeline(self, axis: str, num_stages: int) -> "Schedule":
        self.primitives.append({"op": "pipeline", "axis": axis, "stages": num_stages})
        return self

    def set_split_k(self, split_k: int) -> "Schedule":
        self.split_k = max(1, split_k)
        self.primitives.append({"op": "split_k", "factor": self.split_k})
        return self

    # Configures multi-GPU sharding strategy (row_parallel, column_parallel, split_k, summa_2d).
    def shard(self, strategy: str, world_size: int) -> "Schedule":
        self.sharding = strategy
        self.world_size = max(1, world_size)
        self.primitives.append({"op": "shard", "strategy": strategy, "world_size": self.world_size})
        return self
