# Traverses Python DSL AST nodes to extract declarative GEMM and fused epilogue IR specs.
import ast
from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass
class ParsedKernelSpec:
    # Captures the lowered GEMM + optional fused epilogue graph parsed from a Python kernel.
    name: str
    params: List[str] = field(default_factory=list)
    has_matmul: bool = False
    matmul_lhs: Optional[str] = None
    matmul_rhs: Optional[str] = None
    epilogue: str = "none"
    bias_arg: Optional[str] = None
    residual_arg: Optional[str] = None
    output_var: Optional[str] = None


class KernelASTVisitor(ast.NodeVisitor):
    # Walks an @atlas.kernel function AST and rejects unsupported non-GEMM attention primitives.
    def __init__(self, builder: Any = None):
        self.builder = builder
        self.spec: Optional[ParsedKernelSpec] = None
        self._matmul_var: Optional[str] = None

    def parse(self, tree: ast.AST) -> ParsedKernelSpec:
        self.visit(tree)
        if self.spec is None:
            raise ValueError("No function definition found in ATLAS kernel AST")
        return self.spec

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        self.spec = ParsedKernelSpec(
            name=node.name,
            params=[arg.arg for arg in node.args.args],
        )
        for stmt in node.body:
            self.visit(stmt)
        return self.spec

    def visit_Assign(self, node: ast.Assign) -> Any:
        target_name = node.targets[0].id if node.targets and isinstance(node.targets[0], ast.Name) else None
        self._inspect_expr(node.value, target_name)

    def visit_Return(self, node: ast.Return) -> Any:
        if node.value is not None:
            self._inspect_expr(node.value, "__return__")
            if isinstance(node.value, ast.Name) and self.spec:
                self.spec.output_var = node.value.id

    def _inspect_expr(self, expr: ast.AST, bound_name: Optional[str]) -> None:
        if self.spec is None:
            return
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.MatMult):
            self.spec.has_matmul = True
            self.spec.matmul_lhs = expr.left.id if isinstance(expr.left, ast.Name) else None
            self.spec.matmul_rhs = expr.right.id if isinstance(expr.right, ast.Name) else None
            self._matmul_var = bound_name
            return

        if isinstance(expr, ast.Call):
            fn_name = self._call_name(expr.func)
            if "attention" in fn_name.lower():
                raise NotImplementedError("Attention kernels are intentionally excluded from this GEMM-focused build")
            if fn_name in ("matmul", "atlas.matmul"):
                self.spec.has_matmul = True
                if len(expr.args) >= 2:
                    self.spec.matmul_lhs = expr.args[0].id if isinstance(expr.args[0], ast.Name) else None
                    self.spec.matmul_rhs = expr.args[1].id if isinstance(expr.args[1], ast.Name) else None
                self._matmul_var = bound_name
            elif fn_name in ("bias_add", "atlas.bias_add"):
                self.spec.epilogue = "bias"
                if len(expr.args) >= 2 and isinstance(expr.args[1], ast.Name):
                    self.spec.bias_arg = expr.args[1].id
            elif fn_name in ("relu", "atlas.relu"):
                self.spec.epilogue = "bias_relu" if self.spec.epilogue == "bias" else "bias_relu"
            elif fn_name in ("gelu", "atlas.gelu"):
                self.spec.epilogue = "bias_gelu"
            elif fn_name in ("residual_add", "atlas.residual_add"):
                self.spec.epilogue = "residual_add"
                if len(expr.args) >= 2 and isinstance(expr.args[1], ast.Name):
                    self.spec.residual_arg = expr.args[1].id
            for arg in expr.args:
                if isinstance(arg, (ast.Call, ast.BinOp)):
                    self._inspect_expr(arg, None)

    @staticmethod
    def _call_name(func: ast.AST) -> str:
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            prefix = KernelASTVisitor._call_name(func.value)
            return f"{prefix}.{func.attr}" if prefix else func.attr
        return ""
