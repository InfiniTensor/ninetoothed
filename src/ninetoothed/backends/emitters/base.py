"""Contracts shared by SSA backend source emitters."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping

from ninetoothed.backends.core import Target
from ninetoothed.ir import ssa


@dataclass(frozen=True, kw_only=True)
class ModuleRenderContext:
    """Backend-neutral facts collected before module-level source rendering."""

    kernel: Any
    variables: tuple[str, ...]
    outputs: tuple[str, ...]
    shape_params: tuple[str, ...]
    total: str
    body: str
    tensors: Mapping[str, Any]
    value_types: Mapping[str, ssa.Type]
    operations: Mapping[str, ssa.Operation]
    stores: tuple[ssa.Operation, ...]
    outer_axes: tuple[str, ...]
    grid_total: str
    axes: tuple[str, ...]
    vector_program: bool
    block_program: bool
    scalar_program: bool
    cooperative_reduction_program: bool = False
    private_meta_parameters: tuple[tuple[str, int], ...] = ()
    scheduled_metadata: Mapping[str, Any] = field(default_factory=dict)
    lowering_plans: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class EmitterTarget(ABC):
    """Backend syntax hooks consumed by the target-independent SSA walker."""

    backend: Target
    language: str
    suffix: str
    source_route: str
    buffer_suffix: str = ""
    index_name: str = "index"
    entrypoint_prefix: str = "launch_"
    c_style_syntax: bool = False
    vector_value_semantics: bool = False
    tir_value_semantics: bool = False
    native_block_matmul: bool = False
    max_vector_numel: int | None = None

    #: 该后端是否只生成"逐元素标量参考实现"（AscendC / BangC 目前是）。
    #:
    #: 这类后端把 kernel 体摊成 ``for (index...) { 单元素 DMA }``，
    #: 因此 ``strides == 1`` 的"连续快路径"**换不来任何运行时收益**，
    #: 只会把同一段函数体在产物里渲染两遍（AscendC 的 ``add`` 因此多出约 1.1 KB）。
    #: 置 True 时，``_with_contiguous_1d_fast_path`` 直接返回通用体。
    scalar_reference_codegen: bool = False

    def can_emit_native_matmul(self, kernel) -> bool:
        return self.native_block_matmul

    def symbol(self, name: str) -> str:
        return f"v{name[1:]}" if name.startswith("%") else name

    def tensor_ref(self, tensor: str) -> str:
        return f"{tensor}{self.buffer_suffix}"

    def entrypoint(self, kernel_name: str) -> str:
        return f"{self.entrypoint_prefix}{kernel_name}"

    def type_name(self, dtype: str | None, kind: str | None = None) -> str:
        raise NotImplementedError(
            f"Emitter {type(self).__name__} does not expose a C-style type spelling."
        )

    def block_coords(self, axes: tuple[str, ...]) -> tuple[str, ...]:
        raise NotImplementedError(
            f"Emitter {type(self).__name__} has no block value domain."
        )

    def native_block_coords(self, axes: tuple[str, ...]) -> tuple[str, ...]:
        raise NotImplementedError(
            f"Emitter {type(self).__name__} has no native block coordinate domain."
        )

    def native_matmul_tile_shape(
        self, kernel, axes: tuple[str, ...]
    ) -> tuple[int, int]:
        raise NotImplementedError(
            f"Emitter {type(self).__name__} has no native matmul tile."
        )

    def block_shape(self, axes: tuple[str, ...]) -> str:
        raise NotImplementedError(
            f"Emitter {type(self).__name__} has no block value domain."
        )

    def render_view(self, operation, context, *, coords=None) -> str:
        raise NotImplementedError(
            f"Emitter {type(self).__name__} has no block view syntax."
        )

    def needs_block_init(self, name: str, value: ssa.Value, context) -> bool:
        del name, value, context

        return False

    def arithmetic_result_type(self, operation, context) -> ssa.Type:
        del context

        return operation.results[0].type

    def coerce_binary_args(self, operation, args, context):
        del operation, context

        return args

    def check_numeric_result(self, operation, value, context):
        del operation, context

        return value

    def coerce_dot_args(self, operation, args, context):
        del operation, context

        return args

    def emit_dot_operand(self, name, coords, context):
        del name, coords, context

        return None

    def materialized_element(self, name, coords):
        """Read a target-owned tile value at explicit logical coordinates."""
        del name, coords

        return None

    def emit_block_dot(self, operation, context, coords=None):
        del operation, context, coords

        return None

    def emit_reduction_loop(self, local, operation, context):
        del local, operation, context

        return None

    def supports_cooperative_reduction(self, schedule: Mapping[str, Any]) -> bool:
        del schedule

        return False

    def thread_id(self) -> str:
        raise NotImplementedError(
            f"Emitter {type(self).__name__} has no thread-id expression."
        )

    def thread_count(self) -> str:
        raise NotImplementedError(
            f"Emitter {type(self).__name__} has no thread-count expression."
        )

    def emit_cooperative_reduction(self, local, operation, context):
        del local, operation, context

        return None

    def program_id(self, axis: int = 0) -> str:
        raise NotImplementedError(
            f"Emitter {type(self).__name__} has no program-id expression."
        )

    def linear_tile_end(self) -> str | None:
        """Exclusive upper bound of the current tile in linear-index space.

        Returns e.g. ``program_id * BLOCK + BLOCK`` for a target whose tile
        index is ``program_id * BLOCK + arange(0, BLOCK)``, and ``None`` when
        the target has no such layout.  Tail peeling relies on this to know the
        per-tile range ``index`` covers; ``None`` disables the transform.
        """
        return None

    def vector_reduce(self, operator: str, operand: str, axis: int) -> str:
        raise NotImplementedError(
            f"Emitter {type(self).__name__} has no vector reduction syntax."
        )

    def vector_splat(self, shape: str, value: str, dtype: str) -> str:
        raise NotImplementedError(
            f"Emitter {type(self).__name__} has no vector splat syntax."
        )

    def loop_initializer(self, shape: str, value: str, dtype: str) -> str:
        return self.vector_splat(shape, value, dtype)

    def atomic_add(self, operands: tuple[str, ...], dtype: str) -> str:
        del dtype

        return self.call("atomic_add", operands)

    def index_cast(self, value: str) -> str:
        return value

    def uses_mutable_scalar_slots(self) -> bool:
        return False

    def mutable_scalar_decl(self, type_: ssa.Type, name: str, init: str) -> list[str]:
        return [self.local_decl(type_, name, init)]

    def mutable_scalar_read(self, name: str) -> str:
        return name

    def assign_scalar(self, name: str, value: str, *, mutable: bool) -> str:
        del mutable

        return f"{name} = {value}"

    def schedule_context(self, context: ModuleRenderContext) -> ModuleRenderContext:
        return context

    @abstractmethod
    def literal(self, value: Any) -> str: ...

    @abstractmethod
    def load(
        self,
        tensor: str,
        index: str,
        *,
        mask: str | None = None,
        other: Any = 0.0,
    ) -> str: ...

    @abstractmethod
    def store(
        self,
        tensor: str,
        index: str,
        value: str,
        *,
        mask: str | None = None,
    ) -> str: ...

    @abstractmethod
    def cast(self, dtype: str, value: str) -> str: ...

    def inline_constant(self, value: Any, type_: ssa.Type) -> str:
        del type_

        return self.literal(value)

    def dtype_sample(self, dtype: str) -> str:
        return self.cast("int64" if dtype == "index" else dtype, "1")

    def parameter_sample(self, name: str, info) -> str:
        return name if info.ndim == 0 else self.dtype_sample(info.dtype)

    def true_divide(self, lhs: str, rhs: str) -> str:
        return f"({lhs} / {rhs})"

    def value_dtype(self, value: str) -> str:
        raise NotImplementedError("Runtime value dtype is not supported.")

    def dtype_equal(self, lhs: str, rhs: str) -> str:
        return f"({self.value_dtype(lhs)} == {self.value_dtype(rhs)})"

    def select_dtype_sample(self, condition: str, yes: str, no: str) -> str:
        return f"({yes} if {condition} else {no})"

    def vector_element(self, value: str, index: str) -> str:
        raise NotImplementedError("Vector element extraction is not supported.")

    def dtype_expression(self, dtype: str) -> str:
        """How this backend spells a *dtype constant* in emitted source.

        Used to obtain a dtype without materialising a value of that dtype --
        notably for reduction identities, where the previous spelling
        `(operand).dtype` duplicated the whole load (and therefore a full
        memory pass) just to read the element type.
        """
        return dtype

    def reduction_identity(self, dtype: str, operator: str, shape: str) -> str:
        raise NotImplementedError("Runtime reduction dtype is not supported.")

    def reduction_compute_type(self, result_type: ssa.Type) -> ssa.Type:
        return result_type

    def reduction_result(self, value: str, result_type: ssa.Type) -> str:
        return value

    def cast_like(self, value: str, reference: str) -> str:
        raise NotImplementedError("Casting to a computed dtype is not supported.")

    @abstractmethod
    def where(self, cond: str, yes: str, no: str) -> str: ...

    @abstractmethod
    def call(self, name: str, args: tuple[str, ...]) -> str: ...

    @abstractmethod
    def local_decl(self, type_: ssa.Type, name: str, expr: str) -> str: ...

    @abstractmethod
    def loop_header(self, var: str, lower: str, upper: str, step: str) -> str: ...

    @abstractmethod
    def reduce_update(self, operator: str, acc: str, term: str) -> str: ...

    def reduce_update_typed(
        self, operator: str, acc: str, term: str, dtype: str | None
    ) -> str:
        return self.reduce_update(operator, acc, term)

    @abstractmethod
    def render_module(self, context: ModuleRenderContext) -> str: ...


__all__ = ["EmitterTarget", "ModuleRenderContext"]
