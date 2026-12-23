# Provides the @atlas.kernel decorator, C++ bridge loader, and GEMM JIT compilation entry point.
import ast
import ctypes
import inspect
import json
import os
import textwrap
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple
from frontend.dsl.schedule_api import Schedule
from frontend.dsl.tensor import Tensor
from frontend.parser.ast_visitor import KernelASTVisitor
from frontend.parser.type_inference import TypeInferenceEngine

SUPPORTED_TARGETS: Tuple[str, ...] = ("a100", "h100", "h200", "b200", "cdna1", "cdna2", "cdna3")


@dataclass
class CompiledGemmArtifact:
    # Holds lowered IR, generated CUDA/HIP source, tuned schedule metrics, and distributed plan.
    device: str
    arch: str
    vendor: str
    m: int
    n: int
    k: int
    dtype: str
    epilogue: str
    sharding: str
    world_size: int
    block_m: int
    block_n: int
    block_k: int
    stages: int
    split_k: int
    total_us: float
    compute_us: float
    memory_us: float
    comm_us: float
    achieved_tflops: float
    arithmetic_intensity: float
    tensor_core_util_pct: float
    bank_conflicts: int
    shared_mem_bytes: int
    tmem_bytes: int
    collective_op: str
    local_m: int
    local_n: int
    local_k: int
    binary_bytes: int
    module_loaded: bool
    library_total_kernels: int
    matched_library_kernel: str
    ir: str
    source: str


def _load_bridge_library() -> ctypes.CDLL:
    # Locates the compiled libatlas_bridge.so shared library inside the project build tree.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    candidates = [
        os.environ.get("ATLAS_BRIDGE_LIB", ""),
        os.path.join(repo_root, "build", "frontend", "parser", "libatlas_bridge.so"),
        os.path.join(repo_root, "build", "libatlas_bridge.so"),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            lib = ctypes.CDLL(path)
            lib.atlas_compile_gemm_json.argtypes = [
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
            ]
            lib.atlas_compile_gemm_json.restype = ctypes.c_void_p
            lib.atlas_free_string.argtypes = [ctypes.c_void_p]
            lib.atlas_free_string.restype = None
            return lib
    raise FileNotFoundError("Compiled ATLAS C++ bridge (libatlas_bridge.so) not found; run cmake --build build")


# Direct Python wrapper calling the C++ ATLAS GEMM compiler and autotuner pipeline.
def compile_gemm(m: int, n: int, k: int, dtype: str = "fp16", target: str = "h100",
                 epilogue: str = "none", sharding: str = "replicated",
                 world_size: int = 1, autotune: bool = True) -> CompiledGemmArtifact:
    if target.lower() not in SUPPORTED_TARGETS:
        raise ValueError(f"Unsupported target '{target}'. Supported: {SUPPORTED_TARGETS}")
    lib = _load_bridge_library()
    raw_ptr = lib.atlas_compile_gemm_json(
        int(m), int(n), int(k),
        dtype.encode("utf-8"),
        target.encode("utf-8"),
        epilogue.encode("utf-8"),
        sharding.encode("utf-8"),
        int(world_size),
        1 if autotune else 0,
    )
    if not raw_ptr:
        raise RuntimeError("ATLAS C++ bridge returned null payload")
    try:
        payload = json.loads(ctypes.string_at(raw_ptr).decode("utf-8"))
    finally:
        lib.atlas_free_string(raw_ptr)
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return CompiledGemmArtifact(**payload)


class JITKernel:
    # Wraps a Python DSL function for AST extraction, static shape checking, and C++ JIT compilation.
    def __init__(self, fn: Callable, target: str = "h100", autotune: bool = True,
                 schedule: Optional[Schedule] = None):
        self.fn = fn
        self.target = target
        self.autotune = autotune
        self.schedule = schedule or Schedule()
        self.compiled_cache: Dict[Tuple[Any, ...], CompiledGemmArtifact] = {}

    # Compiles the GEMM kernel on first invocation for a given (shape, dtype, target) key.
    def compile(self, *args: Tensor, target: Optional[str] = None,
                autotune: Optional[bool] = None,
                sharding: Optional[str] = None,
                world_size: Optional[int] = None) -> CompiledGemmArtifact:
        src = textwrap.dedent(inspect.getsource(self.fn))
        tree = ast.parse(src)
        parsed = KernelASTVisitor().parse(tree)
        if not parsed.has_matmul or not parsed.matmul_lhs or not parsed.matmul_rhs:
            raise ValueError(f"Kernel '{parsed.name}' does not define a supported GEMM operation")

        arg_map = {name: val for name, val in zip(parsed.params, args) if isinstance(val, Tensor)}
        geom = TypeInferenceEngine().infer_kernel_geometry(
            arg_map, parsed.matmul_lhs, parsed.matmul_rhs, parsed.bias_arg or ""
        )

        eff_target = target or self.target
        eff_autotune = self.autotune if autotune is None else autotune
        eff_sharding = sharding or self.schedule.sharding
        eff_world = world_size if world_size is not None else self.schedule.world_size
        cache_key = (geom.m, geom.n, geom.k, geom.input_dtype.value, eff_target,
                     parsed.epilogue, eff_sharding, eff_world, eff_autotune)
        if cache_key not in self.compiled_cache:
            self.compiled_cache[cache_key] = compile_gemm(
                geom.m, geom.n, geom.k,
                dtype=geom.input_dtype.value,
                target=eff_target,
                epilogue=parsed.epilogue,
                sharding=eff_sharding,
                world_size=eff_world,
                autotune=eff_autotune,
            )
        return self.compiled_cache[cache_key]

    def __call__(self, *args: Any, **kwargs: Any) -> CompiledGemmArtifact:
        return self.compile(*args, **kwargs)


# Decorator transforming a Python GEMM function into a lazily compiled ATLAS JITKernel.
def kernel(fn: Optional[Callable] = None, *, target: str = "h100",
           autotune: bool = True, schedule: Optional[Schedule] = None) -> Any:
    if fn is not None:
        return JITKernel(fn, target=target, autotune=autotune, schedule=schedule)
    return lambda f: JITKernel(f, target=target, autotune=autotune, schedule=schedule)
