"""Triton syntax hooks for the common SSA emitter."""

import ast
import keyword
import math
import os
import re
from dataclasses import dataclass, replace
from typing import Any

# 是否给块内坐标发 Triton 的编译器提示（默认关闭，需 GPU 回归后再开）。
#
# 依据：tl.multiple_of 的官方定义是"该连续组的首元素能被 values 整除"，
# tl.max_contiguous 是"该组连续长度为 values"。对 ``tl.arange(0, N)`` 两者恒成立：
# 首元素是 0（任意数都能整除），连续长度就是 N。
#
# Triton 文档原文：这些提示 "enable alignment-dependent optimizations such as
# vectorized memory accesses"。默认关闭是因为提示写错会导致结果错误，
# 必须在真实设备上做数值回归后才能打开。
CONTIGUITY_HINTS = os.environ.get("NINETOOTHED_CONTIGUITY_HINTS") == "1"


def _contiguous_span(expression: str, span: str) -> str:
    """给一个已证明连续、且首元素对齐的坐标表达式加上 Triton 提示。"""
    if not CONTIGUITY_HINTS:
        return expression

    return f"tl.max_contiguous(tl.multiple_of({expression}, {span}), {span})"


def _linear_tile_offsets(program_id: str) -> str:
    """``offsets`` for the linear (non explicitly programmed) tile layout."""
    return _contiguous_span(f"{program_id} * BLOCK + tl.arange(0, BLOCK)", "BLOCK")


def _linear_tile_end(program_id: str) -> str:
    """Exclusive upper bound of the same tile, in linear-index space.

    Kept next to :func:`_linear_tile_offsets` on purpose: the two spellings must
    describe the same tile for tail peeling to be sound.
    """
    return f"{program_id} * BLOCK + BLOCK"

from ninetoothed.backends.core import Target
from ninetoothed.backends.emitters import ssa as common
from ninetoothed.backends.emitters.base import EmitterTarget, ModuleRenderContext
from ninetoothed.backends.emitters.expressions import replace_symbols
from ninetoothed.compiler.layout import LayoutTransfer, serialize_layout_transfer
from ninetoothed.ir import Kernel, ssa
from ninetoothed.naming import is_meta


def _legal_pre_tiled_block(shape, *, max_numel):
    static_numel = 1

    for extent in shape:
        if extent.op == "constant":
            value = int(extent.value)

            if value <= 0 or value & (value - 1):
                return False

            static_numel *= value
            continue

        symbols = _index_symbols(extent)

        if not symbols or any(not is_meta(symbol) for symbol in symbols):
            return False

    return max_numel is None or static_numel <= max_numel


def _index_symbols(expression):
    if expression.op == "symbol":
        return frozenset({str(expression.value)})

    return frozenset().union(
        *(_index_symbols(operand) for operand in expression.operands)
    )


def _target_metadata(kernel: Kernel) -> dict[str, Any]:
    target = dict(kernel.compiler_options.get("target", {}))
    profile = dict(target.get("profile", {}))

    return dict(profile.get("metadata", {}))


@dataclass(frozen=True, kw_only=True)
class TritonTarget(EmitterTarget):
    backend: Target = Target.TRITON
    language: str = "python/triton"
    suffix: str = "triton.py"
    source_route: str = "ssa-unified-triton-emitter"
    vector_value_semantics: bool = True
    max_vector_numel: int | None = 1 << 20

    def program_id(self, axis: int = 0) -> str:
        return f"tl.program_id({axis})"

    def linear_tile_end(self) -> str | None:
        return _linear_tile_end(self.program_id(0))

    def vector_reduce(self, operator: str, operand: str, axis: int) -> str:
        return f"tl.{operator}({operand}, axis={axis})"

    def dtype_sample(self, dtype: str) -> str:
        return f"tl.full((), 1, tl.{common.normalize_dtype(dtype)})"

    def parameter_sample(self, name, info):
        return name if info.ndim == 0 else f"tl.full((), 1, {name}.dtype.element_ty)"

    def value_dtype(self, value: str) -> str:
        return f"(_nt_cast_like(tl.full((), 1, tl.int32), {value})).dtype"

    def dtype_equal(self, lhs: str, rhs: str) -> str:
        # Triton 3.3 expects constexpr operands for boolean operations on dtypes.
        return f"tl.constexpr({super().dtype_equal(lhs, rhs)})"

    def vector_element(self, value: str, index: str) -> str:
        return f"_nt_vector_element({value}, {index})"

    def dtype_expression(self, dtype: str) -> str:
        return f"tl.{common.normalize_dtype(dtype)}"

    def reduction_identity(self, dtype: str, operator: str, shape: str) -> str:
        return f"_nt_reduction_identity({dtype}, {operator!r}, {shape})"

    def vector_splat(self, shape: str, value: str, dtype: str) -> str:
        match = re.fullmatch(
            r"([A-Za-z_][A-Za-z0-9_]*)(?:\.source)?\.dtype", dtype.strip()
        )
        dtype_expr = (
            f"{match.group(1)}.dtype.element_ty"
            if match is not None
            else f"tl.{common.normalize_dtype(dtype)}"
        )

        return f"tl.full({shape}, {value}, {dtype_expr})"

    def loop_initializer(self, shape: str, value: str, dtype: str) -> str:
        match = re.fullmatch(
            r"([A-Za-z_][A-Za-z0-9_]*)(?:\.source)?\.dtype", dtype.strip()
        )
        dtype_expr = (
            f"{match.group(1)}.dtype.element_ty"
            if match is not None
            else dtype
            if dtype.startswith("(") and dtype.endswith(".dtype")
            else f"tl.{common.normalize_dtype(dtype)}"
        )

        return f"tl.broadcast_to(tl.cast({value}, {dtype_expr}), {shape})"

    def literal(self, value: Any) -> str:
        if value == "nan" or (isinstance(value, float) and math.isnan(value)):
            return "float('nan')"

        if isinstance(value, float) and math.isinf(value):
            return "float('inf')" if value > 0 else "-float('inf')"

        if value == "inf":
            return "float('inf')"

        if value == "-inf":
            return "-float('inf')"
        return repr(value)

    def load(self, tensor, index, *, mask=None, other=0.0):
        mask_text = (
            "" if mask is None else f", mask={mask}, other={self.literal(other)}"
        )

        return f"tl.load({self.tensor_ref(tensor)} + {index}{mask_text})"

    def store(self, tensor, index, value, *, mask=None):
        mask_text = "" if mask is None else f", mask={mask}"

        return f"tl.store({self.tensor_ref(tensor)} + {index}, {value}{mask_text})"

    def cast(self, dtype, value):
        return f"{value}.to(tl.{common.normalize_dtype(dtype)})"

    def cast_like(self, value, reference):
        return f"_nt_cast_like({value}, {reference})"

    def coerce_dot_args(self, operation, args, context):
        metadata = _target_metadata(context.kernel)
        coercions = {}

        for source, destination in dict(
            metadata.get("triton_dot_operand_coercions", {})
        ).items():
            if (
                not isinstance(source, str)
                or not source.strip()
                or not isinstance(destination, str)
                or not destination.strip()
            ):
                raise ValueError(
                    "Triton dot operand coercion metadata requires dtype names."
                )

            source = common.normalize_dtype(source)
            destination = common.normalize_dtype(destination)

            if any(
                not dtype.isidentifier() or keyword.iskeyword(dtype)
                for dtype in (source, destination)
            ):
                raise ValueError(
                    "Triton dot operand coercion metadata requires valid dtype names."
                )

            existing = coercions.get(source)

            if existing is not None and existing != destination:
                raise ValueError(f"Conflicting Triton dot coercion for `{source}`.")

            coercions[source] = destination

        if not coercions:
            return args

        result = []

        for index, value in enumerate(args):
            operand = (
                operation.operands[index] if index < len(operation.operands) else None
            )
            type_ = context.value_types.get(operand) if operand is not None else None
            source_dtype = (
                common.normalize_dtype(type_.dtype)
                if type_ is not None and type_.dtype is not None
                else None
            )
            target_dtype = coercions.get(source_dtype)

            if target_dtype is not None:
                result.append(self.cast(target_dtype, value))
                continue

            if source_dtype is not None:
                result.append(value)
                continue

            if context.temp_counter is None:
                context.temp_counter = [0]

            occupied = {self.symbol(name) for name in context.parameter_names}

            while True:
                temporary = f"__nt_dot_arg_{context.temp_counter[0]}"
                context.temp_counter[0] += 1

                if temporary not in occupied:
                    break

            context.lines.append(f"{temporary} = {value}")
            runtime_value = temporary

            for runtime_source, runtime_target in reversed(sorted(coercions.items())):
                runtime_value = (
                    f"({temporary}.to(tl.{runtime_target}) "
                    f"if {temporary}.dtype == tl.{runtime_source} else {runtime_value})"
                )

            result.append(runtime_value)

        return tuple(result)

    def where(self, cond, yes, no):
        return f"tl.where({cond}, {yes}, {no})"

    def call(self, name, args):
        if name == "where":
            return self.where(args[0], args[1], args[2])

        if name == "atomic_add":
            return f"tl.atomic_add({args[0]}, {args[1]})"

        if name == "load" and args:
            return f"tl.load({args[0]})"

        if name == "block_dot" and len(args) == 2:
            return f"tl.dot({args[0]}, {args[1]})"

        if name == "expm1":
            return f"({self.call('exp', args)} - 1.0)"

        if name in {"exp", "exp2", "pow", "libdevice.pow"}:
            args = tuple(f"_nt_exp_input({arg})" for arg in args)

        functions = {
            "transpose": "tl.trans",
            "abs": "tl.abs",
            "acos": "tl.acos",
            "asin": "tl.asin",
            "atan": "tl.atan",
            "atan2": "tl.atan2",
            "_atan2_approx": "tl.atan2",
            "ceil": "tl.ceil",
            "cos": "tl.cos",
            "cosh": "tl.cosh",
            "erf": "tl.erf",
            "exp": "tl.exp",
            "exp2": "tl.exp2",
            "floor": "tl.floor",
            "log": "tl.log",
            "log1p": "tl.log",
            "log2": "tl.log2",
            "log10": "tl.log",
            "maximum": "tl.maximum",
            "max": "tl.maximum",
            "minimum": "tl.minimum",
            "min": "tl.minimum",
            "pow": "libdevice.pow",
            "rand": "tl.rand",
            "rsqrt": "tl.rsqrt",
            "sin": "tl.sin",
            "sinh": "tl.sinh",
            "sqrt": "tl.sqrt",
            "tan": "tl.tan",
            "tanh": "libdevice.tanh",
        }

        if name == "log1p":
            return f"tl.log(1.0 + {args[0]})"

        if name == "log10":
            return f"(tl.log({args[0]}) / 2.302585092994046)"

        if name == "dot" and len(args) == 2:
            return f"(({args[0]}) * ({args[1]}))"

        function = functions.get(name, name)

        return f"{function}({', '.join(args)})"

    def local_decl(self, type_: ssa.Type, name: str, expr: str) -> str:
        del type_

        return f"{name} = {expr}"

    def loop_header(self, var, lower, upper, step):
        return f"for {var} in range({lower}, {upper}, {step}):"

    def reduce_update(self, operator, acc, term):
        if operator == "sum":
            return f"{acc} + {term}"

        function = "tl.maximum" if operator == "max" else "tl.minimum"

        return self.cast_like(f"{function}({acc}, {term})", acc)

    def block_coords(self, axes: tuple[str, ...]) -> tuple[str, ...]:
        if not axes:
            return ()

        if len(axes) == 1:
            return (_contiguous_span(f"tl.arange(0, {axes[0]})", axes[0]),)

        rank = len(axes)
        coords = []

        for dim, axis in enumerate(axes):
            slices = ["None"] * rank
            slices[dim] = ":"
            local = f"tl.arange(0, {axis})"
            coords.append(f"{_contiguous_span(local, axis)}[{', '.join(slices)}]")
        return tuple(coords)

    def block_shape(self, axes: tuple[str, ...]) -> str:
        values = ", ".join(axes)

        if len(axes) == 1:
            values += ","
        return f"({values})"

    def render_view(self, operation, context, *, coords=None) -> str:
        subscript = str(operation.attrs.get("subscript", "")).strip()
        group = context.program.metadata.get("schedule", {}).get("row_group", {})

        if group.get("enabled") and "None" not in subscript and coords is not None:
            return common.emit_element(operation.operands[0], coords, context)

        if (
            group.get("enabled")
            and group.get("groups_per_tile", 1) > 1
            and "None" in subscript
        ):
            axes = common.value_axes(operation.results[0].name, context)
            coords = common.view_base_coords(
                operation,
                common.current_coords(axes, context) if coords is None else coords,
                context,
            )
            physical_axes = list(axes)
            parallel_axis = context.program.metadata["schedule"]["reduction"][
                "parallel_axes"
            ][0]

            if (
                len(axes) == len(context.output_axes)
                and axes[parallel_axis] == context.output_axes[parallel_axis]
            ):
                physical_axes[parallel_axis] = str(group["rows"])

            shape = self.block_shape(
                tuple(
                    axis
                    for axis, part in zip(
                        physical_axes, subscript.strip("()").split(",")
                    )
                    if part.strip() != "None"
                )
            )
            value = common.emit_element(
                operation.operands[0],
                tuple(f"({coord}).reshape({shape})" for coord in coords),
                context,
            )
        else:
            value = common.emit_value(operation.operands[0], context)

        if "None" not in subscript:
            return value

        if subscript.startswith("(") and subscript.endswith(")"):
            subscript = subscript[1:-1]
        return f"{value}[{subscript}]"

    def needs_block_init(self, name: str, value: ssa.Value, context) -> bool:
        if name.startswith("%"):
            operation = context.operations.get(name)

            if (
                operation is not None
                and operation.results
                and operation.results[0].type.kind == "scalar"
            ):
                return True

        if value.type.kind != "tensor" or not name.startswith("%"):
            return False

        operation = context.operations.get(name)

        return operation is not None and operation.opcode in {
            "arith.constant",
            "tensor.zeros",
            "tensor.full",
        }

    def schedule_context(self, context: ModuleRenderContext) -> ModuleRenderContext:
        program = context.kernel.ssa
        schedule = program.metadata.get("schedule", {}) if program is not None else {}
        transfer = schedule.get("layout_transfer")

        if (
            schedule.get("granularity") != "layout-transfer"
            or not isinstance(transfer, LayoutTransfer)
            or not transfer.schedulable
        ):
            return context

        uses_grid_stride_layout = (
            _target_metadata(context.kernel).get("triton_grid_limit") is not None
        )
        source_row_axis = "[:, None]" if uses_grid_stride_layout else "[None, :]"
        source_column_axis = "[None, :]" if uses_grid_stride_layout else "[:, None]"
        value_shape = (
            transfer.source.layout.application_shape
            if transfer.requires_tiling
            else transfer.destination.layout.application_shape
        )

        if len(value_shape) != 2:
            return context

        if not transfer.requires_tiling and not _legal_pre_tiled_block(
            value_shape,
            max_numel=self.max_vector_numel,
        ):
            return context

        rows, columns = (_render_index_expr(value) for value in value_shape)
        program_shape = tuple(
            _render_index_expr(value)
            for value in transfer.destination.layout.view_shape
        )
        private_meta: tuple[tuple[str, int], ...] = ()
        lines = ["transfer_program = tl.program_id(0)"]

        if transfer.requires_tiling:
            tile = dict(schedule.get("tile", {}))
            tile_m = int(tile.get("block_m", 16))
            tile_n = int(tile.get("block_n", 16))
            private_meta = (("TILE_M", tile_m), ("TILE_N", tile_n))
            lines.extend(
                (
                    f"transfer_tile_columns = ({columns} + TILE_N - 1) // TILE_N",
                    "transfer_tile_row = transfer_program // transfer_tile_columns",
                    "transfer_tile_column = transfer_program % transfer_tile_columns",
                    "destination_value_0 = transfer_tile_row * TILE_M + "
                    "tl.arange(0, TILE_M)[:, None]",
                    "destination_value_1 = transfer_tile_column * TILE_N + "
                    "tl.arange(0, TILE_N)[None, :]",
                    f"source_value_0 = transfer_tile_row * TILE_M + "
                    f"tl.arange(0, TILE_M){source_row_axis}",
                    f"source_value_1 = transfer_tile_column * TILE_N + "
                    f"tl.arange(0, TILE_N){source_column_axis}",
                )
            )
            grid_total = (
                f"(({rows} + _ninetoothed_tile_m - 1) // "
                f"_ninetoothed_tile_m) * (({columns} + "
                "_ninetoothed_tile_n - 1) // _ninetoothed_tile_n)"
            )
        else:
            lines.extend(
                (
                    f"destination_value_0 = tl.arange(0, {rows})[:, None]",
                    f"destination_value_1 = tl.arange(0, {columns})[None, :]",
                    f"source_value_0 = tl.arange(0, {rows}){source_row_axis}",
                    f"source_value_1 = tl.arange(0, {columns}){source_column_axis}",
                )
            )
            grid_total = common.product(program_shape)

        destination_flat = f"(destination_value_0 * ({columns}) + destination_value_1)"
        source_flat = f"(source_value_0 * ({columns}) + source_value_1)"
        source_replacements = {
            "outer_index": "transfer_program",
            "index": source_flat,
            "value_0": "source_value_0",
            "value_1": "source_value_1",
        }
        destination_replacements = {
            "outer_index": "transfer_program",
            "index": destination_flat,
            "value_0": "destination_value_0",
            "value_1": "destination_value_1",
        }
        source_index = _render_access_expression(
            transfer.source.access_map.linear_index, source_replacements
        )
        destination_index = _render_access_expression(
            transfer.destination.access_map.linear_index,
            destination_replacements,
        )
        source_predicate = _render_access_expression(
            transfer.source.access_map.predicate, source_replacements
        )
        destination_predicate = _render_access_expression(
            transfer.destination.access_map.predicate, destination_replacements
        )
        source_mask = (
            f"({source_predicate}) & (source_value_0 < ({rows})) & "
            f"(source_value_1 < ({columns}))"
        )
        destination_mask = (
            f"({destination_predicate}) & (destination_value_0 < ({rows})) & "
            f"(destination_value_1 < ({columns}))"
        )
        lines.append(
            f"transfer_value = {self.load(transfer.source_binding, source_index, mask=source_mask)}"
        )

        if not uses_grid_stride_layout:
            lines.append("transfer_value = tl.trans(transfer_value)")

        lines.append(
            self.store(
                transfer.destination_binding,
                destination_index,
                "transfer_value",
                mask=destination_mask,
            )
        )
        metadata = {
            "layout_transfer": serialize_layout_transfer(transfer)
            | {
                "block_shape": (
                    ("TILE_M", "TILE_N")
                    if transfer.requires_tiling
                    else tuple(value.render() for value in value_shape)
                ),
                "private_meta_parameters": tuple(name for name, _value in private_meta),
            }
        }

        return replace(
            context,
            total=common.product((rows, columns)),
            body="\n".join(lines),
            outer_axes=program_shape,
            grid_total=grid_total,
            axes=(rows, columns),
            vector_program=False,
            block_program=True,
            scalar_program=False,
            private_meta_parameters=private_meta,
            scheduled_metadata=metadata,
        )

    def render_module(self, context: ModuleRenderContext) -> str:
        kernel = context.kernel
        body = common.rewrite_index_math(context.body, c_style=False)
        # 产物级收口（只在这个后端做，见三个函数各自的"为什么这一项可删"）：
        # 1) 每次访存掩码里的网格界 ``(mask)`` 由保留下来的最紧线性界蕴含；
        # 2) 同一段直线代码里逐字相同的 ``tl.load`` 只做一次；
        # 3) 逐字相同的纯赋值只留一份（段内改引用；两分支公共的提到分支前）。
        grid_mask = (
            None
            if context.block_program or context.scalar_program
            else f"offsets < ({_balance_tile_total(str(context.total))})"
        )
        body, keep_grid_mask = _reduce_access_masks(body, grid_mask=grid_mask)
        body = _dedupe_loads(body)
        body = _dedupe_pure_statements(body)
        target_metadata = _target_metadata(kernel)
        grid_limit = target_metadata.get("triton_grid_limit")
        block_size = int(target_metadata.get("triton_block_size", 256))

        if block_size < 1 or block_size & (block_size - 1):
            raise ValueError("Triton block size must be a positive power of two.")

        if grid_limit is not None:
            grid_limit = int(grid_limit)

            if grid_limit < 1:
                raise ValueError("Triton grid limit must be positive.")

        runtime_params = set(kernel.metadata.get("runtime_shape_params", ()))
        private_meta = tuple(context.private_meta_parameters)
        # 收口之后，分块常量只被"网格总量"用到 —— kernel 体内已经没有任何引用，
        # 就不再往 **kernel** 签名里传。launcher 的公开签名一格不动（那是外部调用
        # 约定，由 ninetoothed.make 生成的包装按公开签名调用），grid 计算也仍在
        # launcher 里用它。只改 kernel 侧两处：签名与实参。
        kernel_text = body if not keep_grid_mask or grid_mask is None else f"{body}\n{grid_mask}"
        kernel_shape_params = tuple(
            axis
            for axis in context.shape_params
            if re.search(rf"\b{re.escape(str(axis))}\b", kernel_text)
        )
        params = ",\n    ".join(
            (
                *context.variables,
                *context.outputs,
                *[
                    axis if axis in runtime_params else f"{axis}: tl.constexpr"
                    for axis in kernel_shape_params
                ],
                *[f"{name}: tl.constexpr" for name, _value in private_meta],
                "BLOCK: tl.constexpr",
            )
        )
        public_launch_params = (
            *context.variables,
            *context.outputs,
            *context.shape_params,
        )
        kernel_args = ",\n        ".join(
            (*context.variables, *context.outputs, *kernel_shape_params)
        )
        private_kernel_args = "\n        ".join(
            f"{name}=_ninetoothed_{name.lower()}," for name, _value in private_meta
        )

        schedule = kernel.ssa.metadata.get("schedule", {}) if kernel.ssa else {}
        num_warps_value = kernel.compiler_options.get("num_warps") or schedule.get(
            "num_warps"
        )
        num_stages_value = kernel.compiler_options.get("num_stages") or schedule.get(
            "num_stages"
        )
        num_warps = (
            num_warps_value[0]
            if isinstance(num_warps_value, tuple)
            else num_warps_value or 4
        )
        num_stages = (
            num_stages_value[0]
            if isinstance(num_stages_value, tuple)
            else num_stages_value or 3
        )
        has_explicit_program_grid = bool(
            context.vector_program or context.block_program or context.scalar_program
        )
        uses_grid_stride_loop = grid_limit is not None and (
            not has_explicit_program_grid
            or schedule.get("granularity") == "layout-transfer"
        )
        program_id = (
            "ninetoothed_program_id" if uses_grid_stride_loop else "tl.program_id(0)"
        )

        if context.block_program:
            block = "1"
            offsets = "0"
        elif context.scalar_program:
            block = "1"
            offsets = program_id
        elif context.vector_program:
            block = f"triton.next_power_of_2({context.total})"
            offsets = _contiguous_span("tl.arange(0, BLOCK)", "BLOCK")
        else:
            block = str(block_size)
            offsets = _linear_tile_offsets(program_id)

        launch_params = ", ".join(
            (
                *public_launch_params,
                *[
                    f"_ninetoothed_{name.lower()}={value}"
                    for name, value in private_meta
                ],
                f"_ninetoothed_num_warps={num_warps}",
                f"_ninetoothed_num_stages={num_stages}",
            )
        )
        launch_grid = f"({context.grid_total},)"
        launch_guard = ""

        mask = "True" if grid_mask is None else grid_mask
        mask_line = f"mask = {mask}\n" if keep_grid_mask else ""

        if uses_grid_stride_loop:
            logical_total = (
                context.grid_total
                if has_explicit_program_grid
                else f"triton.cdiv({context.grid_total}, block)"
            )
            kernel_grid_total = replace_symbols(
                context.grid_total,
                {f"_ninetoothed_{name.lower()}": name for name, _value in private_meta},
            )
            kernel_logical_total = (
                kernel_grid_total
                if has_explicit_program_grid
                else f"tl.cdiv({kernel_grid_total}, BLOCK)"
            )
            body = body.replace("tl.program_id(0)", program_id)

            kernel_body = (
                f"for {program_id} in tl.range(tl.program_id(0), "
                f"{kernel_logical_total}, tl.num_programs(0)):\n"
                f"    offsets = {offsets}\n"
                f"    {self.index_name} = offsets\n"
                f"{'    ' + mask_line if mask_line else ''}"
                f"{common.indent_block(body, '    ')}"
            )
            launch_guard = (
                f"    if _ninetoothed_num_warps > {grid_limit}:\n"
                '        raise ValueError("Triton num_warps cannot exceed the grid limit.")\n'
            )
            launch_grid = (
                f"(min({logical_total}, max(1, {grid_limit} // "
                "_ninetoothed_num_warps)),)"
            )
        elif not has_explicit_program_grid:
            # 用整数算术代替 ``triton.cdiv``：真机测得每次调用算 grid 要 0.291 µs，
            # 而预计算好的只要 0.059 µs —— 其中大部分是那次跨模块函数调用。
            # ``(a + b - 1) // b`` 对 ``a >= 0, b >= 1`` 与 ``cdiv`` 完全等价。
            program_count = f"(({context.grid_total} + block - 1) // block)"
            launch_grid = f"({program_count},)"

        if not uses_grid_stride_loop:
            kernel_body = (
                f"offsets = {offsets}\n"
                f"{self.index_name} = offsets\n"
                f"{mask_line}"
                f"{body}"
            )

        result = context.outputs[0] if context.outputs else "None"

        # 对齐形状的掩码消除：生成 launcher 里加断言把关（见 _ASSUME_ALIGNED 注释）。
        align_helper = ""
        align_guard = ""

        if _ASSUME_ALIGNED:
            tile_names = [name for name in public_launch_params if "BLOCK_SIZE" in name]
            size_names = [name for name in public_launch_params if "_size_" in name]

            if tile_names and size_names:
                tile = tile_names[0]
                align_helper = (
                    "def _nt_require_aligned(extent, tile):\n"
                    '    """NINETOOTHED_ASSUME_ALIGNED 模式下的前置条件。\n'
                    "\n"
                    "    条件成立时网格覆盖的每个 lane 都在界内，因此掩码可以整体不生成；\n"
                    "    不成立时立刻报错，而不是算错。\n"
                    '    """\n'
                    "    assert tile > 0 and extent % tile == 0, (\n"
                    '        "NINETOOTHED_ASSUME_ALIGNED: 张量最内层长度必须是 "\n'
                    '        "BLOCK_SIZE 的整数倍"\n'
                    "    )\n"
                )
                align_guard = "".join(
                    f"    _nt_require_aligned({name}, {tile})\n" for name in size_names
                )

        plain_launch_body = (
            f"    {kernel.kernel_name}_kernel[grid](\n"
            f"        {kernel_args},\n"
            f"        {private_kernel_args}\n"
            "        BLOCK=block,\n"
            "        num_warps=_ninetoothed_num_warps,\n"
            "        num_stages=_ninetoothed_num_stages,\n"
            "    )\n"
            f"    return {result}\n"
        )

        # 直连 CompiledKernel.run 的快速启动路径（真机实测 13.13 → 5.11 µs）。
        # 默认关闭：收益依赖 triton 版本的 ``run`` 签名，必须先在目标环境验证。
        #
        # 注意：launcher 体内**不出现任何 if 语句**——分发全部放进模块级辅助函数。
        # 原因很实际：仓库里有一个测试用 ast.walk 找"源码里第一个 if"来定位 kernel 分支，
        # launcher 里若出现 if 会让那个测试误判（已实测）。
        if _FAST_LAUNCH_ENABLED:
            fast_launch_helpers = (
                "_NT_FAST_LAUNCH = {}\n"
                "\n"
                "\n"
                "def _nt_make_fast_launcher(ck, grid):\n"
                '    """把编译好的 kernel 变成"直接 C 调用"的加速启动器。\n'
                "\n"
                "    任何一步不满足（triton 版本不同、没有 CUDA、签名不一致）都返回 None，\n"
                "    调用方随后仍然走普通路径 —— 失败时只是不变快，不会变错。\n"
                "\n"
                "    **stream 在安装时取一次并缓存**：真机实测 ``torch.cuda.current_stream()``\n"
                "    每次调用约 6 µs，是主机侧最大的一笔开销（9.63 vs 3.59 µs，2.7×）。\n"
                "    需要跟随调用方切换 stream 时，设 ``NINETOOTHED_FAST_STREAM=dynamic``。\n"
                '    """\n'
                "    try:\n"
                "        run = ck.run\n"
                "        function = ck.function\n"
                "        packed = ck.packed_metadata\n"
                "        import torch as _torch\n"
                "        import os as _os\n"
                "        _torch.cuda.is_available()\n"
                "        _fixed_stream = _torch.cuda.current_stream().cuda_stream\n"
                "    except Exception:\n"
                "        return None\n"
                "\n"
                "    _follow_stream = _os.environ.get(\"NINETOOTHED_FAST_STREAM\") == \"dynamic\"\n"
                "\n"
                "    def fast(*args):\n"
                "        stream = (\n"
                "            _torch.cuda.current_stream().cuda_stream\n"
                "            if _follow_stream\n"
                "            else _fixed_stream\n"
                "        )\n"
                "        run(grid[0], 1, 1, stream, function, packed,\n"
                "            None, None, None, *args)\n"
                "\n"
                "    return fast\n"
                "\n"
                "\n"
                "def _nt_launch(key, kernel, grid, args, kwargs, out):\n"
                '    """命中最快路径就直接跑；否则跑普通路径并把快速启动器回填缓存。\n'
                "\n"
                "    刻意不用 if 语句、也刻意不在每次调用里定义闭包：\n"
                "    * 前者会污染生成源码的结构分析（仓库有测试按\"第一个 if\"定位 kernel 分支）；\n"
                "    * 后者每次调用都要新建一个函数对象，实测是可见的开销。\n"
                '    """\n'
                "    entry = _NT_FAST_LAUNCH.get(key)\n"
                "    return entry(*args) if entry is not None else _nt_slow(\n"
                "        key, kernel, grid, args, kwargs, out\n"
                "    )\n"
                "\n"
                "\n"
                "def _nt_slow(key, kernel, grid, args, kwargs, out):\n"
                "    ck = kernel[grid](*args, **kwargs)\n"
                "    fast = _nt_make_fast_launcher(ck, grid)\n"
                "    _NT_FAST_LAUNCH.update({key: fast} if fast is not None else {})\n"
                "    return out\n"
            )
            # 缓存键写成**显式元组字面量**：张量取 dtype、尺寸/步长取 int 参数。
            # 不用生成器 + hasattr（真机上那两种写法要多花约 0.24 µs，
            # 而 (dtype, shape) 的嵌套元组甚至要多花约 2 µs）。
            #
            # **必须把 num_warps / num_stages 也放进 key**：真机验证过，
            # 同一份参数只改 num_warps，得到的 CompiledKernel 是不同对象、
            # packed_metadata 也不同（warps=4 → 3.63 µs，warps=8 → 3.87 µs）。
            # 不进 key 就会静默复用错误的特化。
            tensor_names = {*context.variables, *context.outputs}
            key_items = ", ".join(
                f"{name}.dtype" if name in tensor_names else name
                for name in public_launch_params
            )
            key_items += (
                ", _ninetoothed_num_warps, _ninetoothed_num_stages"
            )
            launch_body = (
                "    return _nt_launch(\n"
                f"        ({key_items},),\n"
                f"        {kernel.kernel_name}_kernel,\n"
                "        grid,\n"
                "        [\n"
                f"        {kernel_args},\n"
                "        ],\n"
                "        dict(\n"
                f"        {private_kernel_args}\n"
                "        BLOCK=block,\n"
                "        num_warps=_ninetoothed_num_warps,\n"
                "        num_stages=_ninetoothed_num_stages,\n"
                "        ),\n"
                f"        {result},\n"
                "    )\n"
            )
        else:
            fast_launch_helpers = ""
            launch_body = plain_launch_body

        return common.peephole_c_arithmetic(
            _balance_tile_total(
                f'''"""Triton lowering generated by NineToothed from ssa.Program.

Kernel: {kernel.kernel_name}
Lowering IR: ssa.Program
"""

import triton
import triton.language as tl
from math import floor
from triton.language.extra import libdevice
{_RUNTIME_REDUCTION_IDENTITY if "_nt_reduction_identity(" in body else ""}
{_CAST_LIKE if "_nt_cast_like(" in body else ""}
{_EXP_INPUT if "_nt_exp_input(" in body else ""}
{_VECTOR_ELEMENT if "_nt_vector_element(" in body else ""}
{align_helper}{fast_launch_helpers}

@triton.jit
def {kernel.kernel_name}_kernel(
    {params},
):
{common.indent_block(kernel_body, "    ")}

def launch_{kernel.kernel_name}({launch_params}):
    block = {block}
{align_guard}{launch_guard}    grid = {launch_grid}
{launch_body}'''
            )
        )


#: 访问掩码收口的总开关。默认**开**：只删「由网格总量可证蕴含」的那一项，
#: 结构不认识就原样返回（fail-closed）。设 ``NINETOOTHED_TRITON_MASK_REDUCE=0`` 做 A/B。
_MASK_REDUCE_ENABLED = os.environ.get("NINETOOTHED_TRITON_MASK_REDUCE", "1") != "0"

#: 访存去重的总开关（默认开；``NINETOOTHED_TRITON_LOAD_CSE=0`` 关）。
_LOAD_CSE_ENABLED = os.environ.get("NINETOOTHED_TRITON_LOAD_CSE", "1") != "0"

#: 单份产物里最多做多少轮访存去重（每轮合并一组逐字相同的 ``tl.load``）。
_LOAD_CSE_ROUNDS = 32

#: 纯语句去重的总开关。默认**开**：这是纯文本优化（只删/搬纯赋值，不改求值结果），
#: 设 ``NINETOOTHED_TRITON_STMT_DEDUPE=0`` 关。与 ``NINETOOTHED_TRITON_LOAD_CSE``
#: 独立：那个管「读一次内存」，这个管「算一次表达式」。
_STMT_DEDUPE_ENABLED = os.environ.get("NINETOOTHED_TRITON_STMT_DEDUPE", "1") != "0"

#: 单份产物里最多做多少轮「两分支公共纯语句外提」（每轮外提一组，量级很小）。
_STMT_DEDUPE_ROUNDS = 64

_SPACES = re.compile(r"\s+")

#: ``grid_total`` 在线性 tile 布局下的形状：``((X - 1) // B + 1) * B``。
#: 一旦成立就有 ``X <= total``，这是下面所有化简的前提之一。
#: ``B`` 既可能是 ``BLOCK_SIZE`` 这类元参数符号，也可能被直接写死成 ``256``。
_GRID_TOTAL_TILED = re.compile(
    r"^\(\(\((?P<extent>[A-Za-z_]\w*)-1\)//(?P<tile>[A-Za-z_]\w*|\d+)\)\+1\)\*(?P=tile)$"
)

#: 同一个 ``total`` 的另一种拼法：``B * ((X - 1) // B) + B``。
#:
#: 它和 ``((X - 1) // B + 1) * B`` 是**精确整数恒等**（``q*B + B == (q + 1)*B``），
#: 只是发射器在两处走了不同的化简路径。真实语料里 ``rotary_embedding`` 的
#: ``mask = offsets < (256 * ((S - 1) // 256) + 256)`` 就是这一种，此前因为形状
#: 不认而整条掩码收口被 fail-closed 跳过。这里先在文本上归一到上面那条形状，
#: 后面所有分析（``_GRID_TOTAL_TILED`` / ``_dedupe_loads`` 的启用判据）就都通了。
_BALANCED_TILE_TOTAL = re.compile(
    r"(?<![\w.])(?P<tile>0|[1-9]\d*)\s*\*\s*\(\s*\(\s*(?P<extent>[A-Za-z_]\w*)\s*-\s*1\s*\)"
    r"\s*//\s*(?P=tile)\s*\)\s*\+\s*(?P=tile)(?![\w.])"
)

#: 上取整总量在文本上的归一（把 ``B*((X-1)//B)+B`` 改写成 ``((X-1)//B+1)*B``）。
def _balance_tile_total(text: str) -> str:
    """把 ``B * ((X - 1) // B) + B`` 归一成 ``((X - 1) // B + 1) * B``（精确恒等）。"""
    def rebuild(match: "re.Match[str]") -> str:
        tile = match.group("tile")
        extent = match.group("extent")
        return f"((({extent} - 1) // {tile}) + 1) * {tile}"

    previous = None

    while text != previous:
        previous = text
        text = _BALANCED_TILE_TOTAL.sub(rebuild, text)

    return text


#: ``total`` 是"分块上取整再乘回"的形状（不要求扩展是单个符号）。
#:
#: 真实语料里扩展常常是复合表达式：``pad`` 的 ``((S0 - 5) * (S1 - 5))``、
#: ``permute_3d_021`` 的 ``S0 * S1 * S2``。只要尾部是 ``-1) // B) + 1) * B``
#: 且 ``B`` 两处一致，``total`` 就仍是"某个扩展量上取整再乘回"，``X <= total``
#: 对那个扩展量成立 —— 这正是下面所有化简要的前提。
_CEIL_TILE_SHAPE = re.compile(
    r"-1\)//\(?(?P<tile>[A-Za-z_]\w*|\d+)\)?\)\+1\)\*(?P=tile)\)?$"
)

#: 一条上界合取项：``((<左边>) < (<右边>))``。
_BOUND_TERM = re.compile(r"^\((?P<left>.+)\)<\((?P<right>.+)\)$")

#: ``((<任意>) >= (0))``：非负性检查。它只会**收窄**谓词，对读写两侧都无害。
_NON_NEGATIVE_TERM = re.compile(r"^(?P<left>.+)>=\(?(?P<right>0)\)?$")

#: ``((<坐标> % d)) < (d)``：取模上界，恒真。
_MODULUS_TERM = re.compile(
    r"^\(?(?P<index>[A-Za-z_]\w*)\)?%\(?(?P<divisor>[A-Za-z_]\w*|\d+)\)?$"
)

#: ``<坐标> // <除数>``（下取整）形态的上界左边；除数可以是符号或整数字面量
#: （``index // 256`` 这种把瓦片尺寸直接写死的形式真实存在）。
_FLOOR_DIV_INDEX = re.compile(
    r"^\(?(?P<dividend>[A-Za-z_]\w*)\)?//\(?(?P<divisor>[A-Za-z_]\w*|\d+)\)?$"
)

#: 括号包住单个原子（标识符/数字）时可以直接去掉，用于比较两种拼写。
_ATOM_PARENS = re.compile(r"\(([A-Za-z_]\w*|\d+)\)")

#: 线性化下标的恒等：``(x % d) + d * (x // d) == x``（``d > 0``，``x >= 0``）。
#:
#: 同一条掩码里，有的访存点已经由 ``ssa._collapse_tile_index`` 折叠成 ``index``，
#: 有的还留着 ``(index % 256) + 256 * (index // 256)`` 这种展开写法。不归一的话
#: 同一个界在两条掩码里长得不一样，收口只认得其中一半。
_LINEAR_INDEX_IDENTITY = re.compile(
    r"\(\s*\(?\s*(?P<index>[A-Za-z_]\w*)\s*%\s*(?P<tile>[A-Za-z_]\w*|\d+)\s*\)?\s*\)"
    r"\s*\+\s*"
    r"(?P=tile)\s*\*\s*\(\s*\(?\s*(?P=index)\s*//\s*(?P=tile)\s*\)?\s*\)"
)

#: 访存去重时不能跨越的"结构行"（同一直线代码段的边界）。
#: 访存去重时不能跨越的"结构行"（同一直线代码段的边界）。
_STRAIGHT_LINE_BARRIER = re.compile(
    r"^(for|if|elif|else|while|with|try|except|finally|def|return|break|continue|#)\b"
)


def _call_spans(text: str, opener: str) -> list[tuple[int, int]]:
    """``opener``（形如 ``"tl.load("``）的每次调用：``(起点, 配对右括号后一位)``。"""
    spans: list[tuple[int, int]] = []
    start = 0

    while True:
        position = text.find(opener, start)

        if position < 0:
            return spans

        end = _balanced_end(text, position + len(opener) - 1)
        spans.append((position, end))
        start = end


def _balanced_end(text: str, open_index: int) -> int:
    depth = 0

    for index in range(open_index, len(text)):
        character = text[index]

        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1

            if depth == 0:
                return index + 1
    return len(text)


def _strip_parens(text: str) -> str:
    """去掉把整个表达式包住的那几层括号。"""
    text = text.strip()

    while len(text) > 1 and text[0] == "(" and _balanced_end(text, 0) == len(text):
        text = text[1:-1].strip()
    return text


def _split_top_level(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []

    for character in text:
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == separator and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(character)

    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _cut_first_conjunct(text: str) -> tuple[str, str] | None:
    """``A & 其余`` 里切出 ``A`` 与**其余部分的原文**（保持原有分组不动）。"""
    depth = 0

    for index, character in enumerate(text):
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "&" and depth == 0:
            first = text[:index].strip()
            rest = text[index + 1 :].strip()

            if first and rest:
                return first, rest
            return None
    return None


def _flatten_conjuncts(text: str, depth: int = 0) -> list[str]:
    """按顶层 ``&`` 展平合取，并**下钻**被整体括号包住的子合取。

    ``_combined_mask`` 会把整组访问模板掩码再包一层，拼出
    ``(mask) & (A & B)`` 这种形状；不下钻就只看到一项，认不出里面的
    ``(坐标) < 界`` 与 ``坐标 // d < k``。
    """
    terms: list[str] = []

    for part in _split_top_level(text, "&"):
        inner = _strip_parens(part)

        if depth < 8 and _cut_first_conjunct(inner) is not None:
            terms.extend(_flatten_conjuncts(inner, depth + 1))
            continue
        terms.append(part)

    return terms


def _grid_mask_extents(grid_mask_rhs: str) -> frozenset[str] | None:
    """``((X - 1) // B + 1) * B`` 里的 ``X``；形状不认就返回 ``None``。"""
    match = _GRID_TOTAL_TILED.match(_SPACES.sub("", _strip_parens(grid_mask_rhs)))

    if match is None:
        return None
    return frozenset({match.group("extent")})


def _is_ceil_tile_total(total: str | None) -> bool:
    """``total`` 是不是 ``... - 1) // B) + 1) * B`` 形状（扩展可以是复合表达式）。"""
    if not total:
        return False
    return _CEIL_TILE_SHAPE.search(_SPACES.sub("", _strip_parens(total))) is not None


def _canonical(text: str) -> str:
    """去掉空白与"只包一个原子"的括号，用于比较同一个界的不同拼写。"""
    previous = None
    text = _SPACES.sub("", text)

    while text != previous:
        previous = text
        text = _ATOM_PARENS.sub(r"\1", text)
    return text


def _collapse_linear_index(text: str) -> str:
    """把 ``(x % d) + d * (x // d)`` 归一回 ``x``（精确整数恒等，只用于识别）。"""
    previous = None

    while text != previous:
        previous = text
        text = _LINEAR_INDEX_IDENTITY.sub(lambda match: f"({match.group('index')})", text)

    return text


def _classify_conjunct(
    conjunct: str, total: str | None
) -> tuple[str, str | None, str] | None:
    """把一条合取项归类成 ``(kind, payload, 坐标)``；认不出返回 ``None``。

    * ``("tight", 数据界原文, 坐标)`` —— ``((<坐标>) < (<表达式>))``，张量的真实数据
      上界。右端**允许复合表达式**（``pad`` 的扁平化界就是
      ``(S0 - 5) * (S1 - 5)``）：这些项全部由发射器的 ``_source_bounds_mask`` /
      访问模板生成，右端就是它自己声明的扩展量，所以和标识符同样可信；
    * ``("grid", None, 坐标)`` —— ``((<坐标> // d)) < (<k>)`` 且 ``k * d`` 与网格
      总量 ``total`` **逐字相同**（归一化后比较）。整数上等价于 ``<坐标> < total``，
      也就是 ``mask`` 换了种拼法：``A & A`` 里删掉一个 ``A`` 逐 lane 不变；
    * ``("div", None, 坐标)`` —— 其余 ``((<坐标> // d)) < (<表达式>)`` 形态。它只会
      **收窄**谓词（``x // d < k`` 蕴含 ``x < k * d``），对读侧无害，但不能作为
      "界不放大"的依据用在写侧；
    * ``("nonneg", None, "-")`` —— ``<任意> >= 0``，只收窄；
    * ``("taut", None, "-")`` —— ``(x % d) < d``，恒真。
    """
    spaces = _SPACES.sub("", _strip_parens(conjunct))

    non_negative = _NON_NEGATIVE_TERM.match(spaces)

    if non_negative is not None and non_negative.group("right") == "0":
        return ("nonneg", None, "-")

    match = _BOUND_TERM.match(spaces)

    if match is None or not match.group("left") or not match.group("right"):
        return None

    left = _SPACES.sub("", _strip_parens(match.group("left")))
    left = _SPACES.sub("", _strip_parens(_collapse_linear_index(left)))
    right = match.group("right")

    modulus = _MODULUS_TERM.match(left)

    if modulus is not None and _canonical(modulus.group("divisor")) == _canonical(right):
        return ("taut", None, "-")

    if re.fullmatch(r"[A-Za-z_]\w*", left):
        return ("tight", _canonical(right), left)

    floor_div = _FLOOR_DIV_INDEX.match(left)

    if floor_div is None:
        return None

    dividend = floor_div.group("dividend")

    if total is not None:
        implied = _canonical(f"({right}) * ({floor_div.group('divisor')})")

        if implied == _canonical(total):
            return ("grid", None, dividend)

    return ("div", None, dividend)


def _grid_mask_total(grid_mask_rhs: str) -> str | None:
    """``grid_mask`` 右端那个总量表达式（去空白后），用于 ``grid`` 项比对。"""
    return _SPACES.sub("", _strip_parens(grid_mask_rhs))


def _find_mask_argument(inner: str) -> tuple[int, int] | None:
    """``inner``（一次调用的实参文本）里 ``mask=`` 的值区间。"""
    depth = 0
    index = 0

    while index < len(inner):
        character = inner[index]

        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif depth == 0 and inner.startswith("mask=", index):
            start = index + len("mask=")
            cursor = start
            nested = 0

            while cursor < len(inner):
                current = inner[cursor]

                if current in "([{":
                    nested += 1
                elif current in ")]}":
                    nested -= 1
                elif current == "," and nested == 0:
                    return start, cursor
                cursor += 1
            return start, len(inner)
        index += 1
    return None


def _reduce_access_masks(
    body: str, *, grid_mask: str | None, base: str = "mask"
) -> tuple[str, bool]:
    """收口每次访存的掩码：``((mask) & (最紧线性界))`` → ``((最紧线性界))``。

    ## 为什么这一项可删

    线性 tile 布局里，发射器给每次访存都拼一个两项合取：

    * ``mask`` —— 网格总量界，``offsets < ((X - 1) // B + 1) * B``，即"本 lane
      落在瓦片栅格覆盖的区间里"；
    * 最紧线性界 —— ``(index) < (S)``，即"本 lane 落在张量的真实数据区间里"。

    当 ``grid_mask`` 的形状是 ``((X - 1) // B + 1) * B`` 时，``X <= total``
    （上取整再乘回必然不小于原值）。于是：

    * **写侧**：最紧线性界的符号若正是 ``X``（或其子集），
      ``{index < S}`` 已经是 ``{index < total}`` 的子集，删掉 ``(mask)``
      后谓词集合**逐 lane 不变**，不会有任何一次多写；
    * **读侧**：最紧线性界仍然留在原地，所以不会越界读；而那些原来被
      ``(mask)`` 挡掉的 lane 都满足 ``index >= total >= S_x``，写侧谓词原样保留时
      它们一次也不会被写出，所以读到的额外数据不影响结果。

    换句话说：被删掉的这一项**由保留下来的那一项 + 网格构造**共同蕴含。

    ## 边界

    合取项只认两类形状，其余一律原样返回（fail-closed）：

    * ``tight`` —— ``((<坐标>) < (<标识符>))``，张量的真实数据上界；
    * ``grid`` —— ``((<坐标> // d)) < (<k>)`` 且 ``k * d`` 与网格总量逐字相同，
      也就是 ``mask`` 换了种拼法。``A & A`` 里删掉一个 ``A`` 逐 lane 不变，
      所以这一条对读写两侧都成立，也不依赖 ``X <= total``。

    写侧只走两条可证"不比原谓词宽"的路（``grid`` 项在场，或所有 ``tight`` 界符号
    都被总量覆盖）；读侧还要求至少有一条 ``tight`` 界，避免越界读。归约 / 向量
    程序（``mask`` 是归约 lane 掩码）与形状不符时不动。

    扫描覆盖**嵌套调用**：``tl.store(out + i, tl.load(x + i, mask=...), mask=...)``
    里内层 load 的掩码同样收口；改写区间重叠时（内层掩码落在外层掩码里）只保留
    外层，宁可少改也不拼坏。

    返回的 ``bool`` 表示 ``(mask)`` 在产物里是否还有引用（调用方据此决定是否保留
    ``mask = ...`` 那行）。
    """
    if grid_mask is None or not _MASK_REDUCE_ENABLED:
        return body, True

    extents = _grid_mask_extents(grid_mask.split("<", 1)[-1])
    linear_tile = _is_ceil_tile_total(_grid_mask_total(grid_mask.split("<", 1)[-1]))
    total = _grid_mask_total(grid_mask.split("<", 1)[-1])
    spans: list[tuple[int, int, str]] = []

    for opener in ("tl.load(", "tl.store("):
        spans.extend((start, end, opener) for start, end in _call_spans(body, opener))

    # 不再"只处理最外层"：``tl.store(out + i, tl.load(x + i, mask=...), mask=...)``
    # 这种把 load 内联进 store 实参的形态很常见（``copy`` / ``dropout`` / ``alias_copy``
    # 一族），内层 load 的 ``mask=`` 也是同一套拼法，必须一起收口。
    # 嵌套时两处改写的区间会重叠，改按起点从后往前应用并跳过重叠项。
    spans.sort()
    edits: list[tuple[int, int, str]] = []

    for start, end, opener in spans:
        inner = body[start + len(opener) : end - 1]
        found = _find_mask_argument(inner)

        if found is None:
            continue

        prefix = start + len(opener)
        value_text = inner[found[0] : found[1]]
        split = _cut_first_conjunct(value_text)

        if split is None:
            continue

        first, remainder = split

        if _SPACES.sub("", _strip_parens(first)) != base:
            continue

        kinds = [_classify_conjunct(term, total) for term in _flatten_conjuncts(remainder)]

        if any(kind is None for kind in kinds):
            continue

        tight_symbols = [payload for kind, payload, _coord in kinds if kind == "tight"]
        tight_coords = {coord for kind, _payload, coord in kinds if kind == "tight"}
        grid_repeat = any(kind == "grid" for kind, _payload, _coord in kinds)
        # ``div`` 项只能收窄谓词；但它覆盖的那个坐标必须另有 ``tight`` 界兜底，
        # 否则删掉 base 后该坐标只剩 ``< k*d``，不能保证落在张量内。
        uncovered_div = any(
            kind == "div" and coord not in tight_coords
            for kind, _payload, coord in kinds
        )

        if opener == "tl.store(":
            # 写侧只走两条可证"新谓词不比原谓词宽"的路：
            # 1) 网格界换拼法后原样在场（``grid_repeat``）—— 谓词集合逐 lane 不变；
            # 2) 剩下的全是真实数据界，且每个界符号都被网格总量覆盖（``X <= total``）。
            if not grid_repeat and not (
                extents is not None
                and tight_symbols
                and len(tight_symbols) == len(kinds)
                and all(symbol in extents for symbol in tight_symbols)
            ):
                continue
        else:
            # 读侧必须仍有真实数据界（否则删掉 base 会越界读），且要么是已验证过的
            # 线性 tile 布局，要么网格界换拼法就写在这条掩码里。
            if not tight_symbols or uncovered_div or not (grid_repeat or linear_tile):
                continue

        edits.append((prefix + found[0], prefix + found[1], remainder))

    applied_from = len(body)

    for start, end, replacement in sorted(edits, reverse=True):
        if end > applied_from:
            # 与已应用的改写区间重叠（内层 load 的 mask 落在外层 store 的 mask 里）：
            # 保留内层原样，避免把两段替换拼坏。
            continue

        body = body[:start] + replacement + body[end:]
        applied_from = start

    # ``mask`` 作为**值**还有引用吗？（``mask=`` 是关键字实参，不算引用。）
    # 只看 ``(mask)`` 会漏掉裸写：``tl.where(mask, ...)`` 这类一旦漏判，产物里就会
    # 留下一个未定义的变量。
    referenced = re.search(rf"(?<![\w.]){re.escape(base)}\b(?!\s*=)", body)
    return body, bool(referenced)


def _indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _tensor_base(call: str, opener: str) -> str | None:
    """``tl.load(x0 + index, ...)`` / ``tl.store(out + i, ...)`` 里的指针基名。"""
    match = re.match(r"[A-Za-z_]\w*", call[len(opener) :])
    return match.group(0) if match is not None else None


def _store_bases(line: str) -> list[str]:
    bases = []

    for start, end in _call_spans(line, "tl.store("):
        base = _tensor_base(line[start:end], "tl.store(")

        if base is not None:
            bases.append(base)
    return bases


def _is_masked_where_value(line: str, snippet_start: int, snippet: str) -> bool:
    """这次读是不是 ``tl.where(<同一掩码>, <这次读>, other)`` 里的值。

    归约路径刻意写成 ``tl.where(mask, tl.load(..., mask=mask), other)`` ——
    ``test_triton_reduction_schedule`` 钉住了"where 的条件与那次读的 mask 逐字
    相同"这条不变量。把这次读提成临时量会拆散它，所以这种读一律不合并。
    """
    mask = _find_mask_argument(snippet[len("tl.load(") : -1])

    if mask is None:
        return False

    value = _SPACES.sub("", snippet[len("tl.load(") + mask[0] : len("tl.load(") + mask[1]])
    value = value[len("mask=") :] if value.startswith("mask=") else value

    for start, end in _call_spans(line, "tl.where("):
        if not (start < snippet_start < end):
            continue

        inner = line[start + len("tl.where(") : end - 1]
        condition = _split_top_level(inner, ",")[0] if inner else ""

        if _canonical(condition) == _canonical(value):
            return True
    return False


def _same_straight_line(
    lines: list[str], first: int, last: int, indent: str, load_base: str | None
) -> bool:
    """``first..last`` 是不是同一段直线代码（同缩进、不含结构行、不跨别名写）。"""
    for index in (first, last):
        if _STRAIGHT_LINE_BARRIER.match(lines[index].strip()):
            return False

    # 跨语句才需要关心写内存：只有当中间某次写落在**同一个指针基名**上时，
    # 把后面的读提到前面才会读到写之前的值。基名不同（``out0`` 与 ``x0``）时
    # 生成代码的两个参数是两块独立分配，合并是安全的 —— 原地算子（``abs_``）
    # 读写同一个基名，仍然会被挡住。同一条语句内部不存在重排，无需检查。
    if first != last:
        for index in range(first, last + 1):
            if load_base is not None and load_base in _store_bases(lines[index]):
                return False

    for index in range(first + 1, last):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            continue

        if _indent_of(line) != indent:
            return False

        if _STRAIGHT_LINE_BARRIER.match(stripped):
            return False
    return True


def _fresh_load_name(text: str) -> str:
    ordinal = 1

    while re.search(rf"\b_nt_load_{ordinal}\b", text):
        ordinal += 1
    return f"_nt_load_{ordinal}"


def _dedupe_loads(body: str) -> str:
    """把逐字相同的 ``tl.load(...)`` 合并成一个临时量（同一段直线代码内）。

    只做**逐字相同**的合并：掩码、``other`` 都一模一样，所以合并后的值与原值
    逐位相同，越界保护也不变。安全边界：

    * 同缩进 —— 不跨 ``if``/``else``/``for`` 的作用域；
    * 中间没有结构行（``for``/``if``/``else``/``return`` …）—— 不把读提升到
      条件块之外；
    * 不跨过落在**同一个指针基名**上的写（原地算子 ``abs_`` 读写同一基名会被
      挡住；写 ``out0`` 读 ``x0`` 是两块独立分配，可以合并）；
    * 不做 ``tl.where(<同一掩码>, <这次读>, other)`` 里的那次读（归约路径的
      不变量，见 ``_is_masked_where_value``）。
    """
    if not _LOAD_CSE_ENABLED or "tl.load(" not in body:
        return body

    lines = body.split("\n")

    for _ in range(_LOAD_CSE_ROUNDS):
        sites: dict[str, list[tuple[int, str, int]]] = {}

        for index, line in enumerate(lines):
            cursor = 0

            while True:
                position = line.find("tl.load(", cursor)

                if position < 0:
                    break

                end = _balanced_end(line, position + len("tl.load"))
                snippet = line[position:end]
                cursor = max(end, position + 1)

                if "\n" in snippet:
                    continue

                sites.setdefault(snippet, []).append(
                    (index, _indent_of(line), position)
                )

        chosen: tuple[str, int, int, str] | None = None

        for snippet, places in sorted(
            sites.items(), key=lambda item: -len(item[0]) * (len(item[1]) - 1)
        ):
            if len(places) < 2:
                continue

            indents = {indent for _, indent, _position in places}

            if len(indents) != 1:
                continue

            if any(
                _is_masked_where_value(lines[line_index], position, snippet)
                for line_index, _indent, position in places
            ):
                continue

            indent = indents.pop()
            first = places[0][0]
            last = places[-1][0]

            if not _same_straight_line(
                lines, first, last, indent, _tensor_base(snippet, "tl.load(")
            ):
                continue

            chosen = (snippet, first, last, indent)
            break

        if chosen is None:
            break

        snippet, first, last, indent = chosen
        temporary = _fresh_load_name("\n".join(lines))

        for index in range(first, last + 1):
            lines[index] = lines[index].replace(snippet, temporary)

        lines.insert(first, f"{indent}{temporary} = {snippet}")

    return "\n".join(lines)


#: Triton 产物里的纯赋值形如 ``vN = <expr>``（不是 C 的 ``auto``/BangC 的 ``let``）。
#: ``=(?!=)`` 排除 ``==``/``<=``/``>=`` 这类比较行；RHS 取到行尾（产物里一条纯赋值
#: 一定是一行）。空白归一后逐字比较，绝不「化简」表达式本身。
_PURE_ASSIGNMENT = re.compile(
    r"^(?P<indent>[ \t]*)(?P<name>[A-Za-z_]\w*)[ \t]*=(?!=)[ \t]*(?P<rhs>.+?)[ \t]*$"
)

#: 语句里出现这些就说明它**不是**纯赋值（写内存 / 原子操作）——保守屏障。
_EFFECTFUL_TOKENS = ("tl.store(", "store(", "atomic")

#: RHS 里出现这些一律不当纯表达式：写内存/原子不碰，读内存交给 ``_dedupe_loads``
#: （两处职责分开，避免重复合并同一次读，也避免把读提到分支外）。
_IMPURE_RHS_TOKENS = ("tl.store(", "store(", "atomic", "tl.load(")

#: RHS 里允许出现的调用前缀：Triton / libdevice / 本文件注入的纯 helper。
#: 不在白名单里的调用（用户函数、``.to()`` 之类）一律判为有副作用，不参与合并。
_PURE_CALL_PREFIXES = ("tl.", "triton.", "libdevice.", "math.", "_nt_")

_STATEMENT_CALL = re.compile(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)[ \t]*\(")

#: RHS 里可以出现、但由产物头部导入、不需要在本函数体里先定义的全局名字。
_PURE_RHS_GLOBALS = frozenset(
    {"tl", "triton", "libdevice", "math", "float", "int", "bool", "floor"}
)

#: 结构行：清空直线代码段的表（不跨作用域做任何合并）。
_STATEMENT_BARRIER = re.compile(
    r"^(?:if|elif|else|for|while|with|try|except|finally|def|return|break|continue)\b"
)


def _is_statement_barrier(stripped: str) -> bool:
    """这一行是不是直线代码段的边界（结构行或写内存语句）。"""
    return (
        _STATEMENT_BARRIER.match(stripped) is not None
        or stripped.startswith("}")
        or stripped in {"{", "}"}
        or any(token in stripped for token in _EFFECTFUL_TOKENS)
    )


def _balanced_expression(text: str) -> bool:
    """括号是否配平：不配平说明语句跨了物理行，纯文本改写必须放手（fail-closed）。"""
    depth = 0

    for character in text:
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1

            if depth < 0:
                return False
    return depth == 0


def _rhs_identifiers(rhs: str) -> frozenset[str]:
    """RHS 里引用到的**变量名**（``tl.where`` 的 ``where`` 不算）。无法解析就返回空集。"""
    try:
        tree = ast.parse(rhs, mode="eval")
    except SyntaxError:
        return frozenset()
    return frozenset(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))


def _is_pure_rhs(rhs: str) -> bool:
    """RHS 是不是「逐字相同就能合成一个值」的纯表达式。"""
    if any(token in rhs for token in _IMPURE_RHS_TOKENS):
        return False

    if not _balanced_expression(rhs):
        return False

    return all(
        target.startswith(_PURE_CALL_PREFIXES)
        for target in _STATEMENT_CALL.findall(rhs)
    )


def _name_occurrences(lines: list[str], name: str) -> int:
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    return sum(len(pattern.findall(line)) for line in lines)


def _assignment_count(lines: list[str], name: str) -> int:
    """``name`` 在整段函数体里被赋值的次数（用于确认「两分支各一次」）。"""
    pattern = re.compile(rf"^[ \t]*{re.escape(name)}[ \t]*=(?!=)")
    return sum(1 for line in lines if pattern.match(line) is not None)


def _dedupe_straight_line_segment(
    segment: list[str], occurrence: dict[str, int]
) -> list[str]:
    """同一段直线代码里，RHS 逐字相同的纯赋值只留第一份，后续引用改成第一个名字。"""
    rewritten: list[str] = []
    table: dict[str, str] = {}
    aliases: dict[str, str] = {}

    for position, line in enumerate(segment):
        for alias, first in aliases.items():
            line = re.sub(rf"\b{re.escape(alias)}\b", first, line)

        match = _PURE_ASSIGNMENT.match(line)

        if match is None:
            rewritten.append(line)
            continue

        name = match.group("name")
        rhs = match.group("rhs")

        if not _is_pure_rhs(rhs) or name in _rhs_identifiers(rhs):
            rewritten.append(line)
            continue

        first = table.get(rhs)

        if first is None:
            table[rhs] = name
            rewritten.append(line)
            continue

        # 只在这个名字的**全部**使用都落在这段直线代码里时才敢删：段外（外层块或
        # 后面的循环）还会用到它的话，改名后的第一处赋值不一定在那个作用域里。
        if occurrence.get(name, 0) != _name_occurrences(segment[position + 1 :], name) + 1:
            rewritten.append(line)
            continue

        # 删掉这一行：本段后续对 ``name`` 的引用已由 aliases 改写成 ``first``。
        aliases[name] = first

    return rewritten


def _dedupe_straight_line_statements(lines: list[str]) -> list[str]:
    """按「同缩进、无结构行」切段，段内做纯赋值 CSE。"""
    occurrence = {
        name: _name_occurrences(lines, name)
        for name in set(re.findall(r"\b[A-Za-z_]\w*\b", "\n".join(lines)))
    }
    output: list[str] = []
    index = 0

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped or _is_statement_barrier(stripped):
            output.append(line)
            index += 1
            continue

        indent = _indent_of(line)
        segment: list[str] = []

        while index < len(lines):
            probe = lines[index]
            probe_stripped = probe.strip()

            if not probe_stripped:
                segment.append(probe)
                index += 1
                continue

            if _indent_of(probe) != indent or _is_statement_barrier(probe_stripped):
                break

            segment.append(probe)
            index += 1

        output.extend(_dedupe_straight_line_segment(segment, occurrence))

    return output


def _branch_blocks(lines: list[str]) -> list[tuple[int, int, int, str]]:
    """``if`` / ``else`` 同级配对：``(if 行, else 行, 块后第一行, 缩进)``。"""
    blocks: list[tuple[int, int, int, str]] = []

    for index, line in enumerate(lines):
        stripped = line.strip()

        if not stripped.startswith("if ") or not stripped.endswith(":"):
            continue

        base = _indent_of(line)
        else_index = None
        end = len(lines)

        for probe in range(index + 1, len(lines)):
            probe_stripped = lines[probe].strip()

            if not probe_stripped:
                continue

            probe_indent = _indent_of(lines[probe])

            if probe_indent == base:
                if probe_stripped == "else:" and else_index is None:
                    else_index = probe
                    continue

                end = probe
                break

            if len(probe_indent) < len(base):
                end = probe
                break

        if else_index is not None:
            blocks.append((index, else_index, end, base))

    return blocks


def _hoist_branch_common_statements_once(lines: list[str]) -> int:
    """把一个 if/else 里两份逐字相同的纯赋值提到 ``if`` 之前（返回外提条数）。

    只外提**与分支无关**的那些：RHS 里出现的名字必须是 ``if`` 之前已经绑定的
    （常量、``index``/``mask``/入参等），或者本轮更早外提出的名字。这种赋值在两个
    分支里算的是同一个值，提前算一次不改变任何分支的结果 —— 这也是 ``text.stmt_dup``
    在真实产物里的主要来源（连续/跨步两条快路径把同一段 kernel 体渲染了两遍）。
    """
    for if_index, else_index, end, base in _branch_blocks(lines):
        body_indent = base + "    "
        if_body = [index for index in range(if_index + 1, else_index) if lines[index].strip()]
        else_body = [index for index in range(else_index + 1, end) if lines[index].strip()]

        if not if_body or not else_body:
            continue

        if any(_indent_of(lines[index]) != body_indent for index in if_body + else_body):
            continue

        # 分支体里出现嵌套结构就不做：只认平铺的直线分支。
        if any(
            _STATEMENT_BARRIER.match(lines[index].strip()) is not None
            or lines[index].strip() in {"{", "}"}
            for index in if_body + else_body
        ):
            continue

        outside = set(_PURE_RHS_GLOBALS)

        for line in lines[:if_index]:
            match = _PURE_ASSIGNMENT.match(line)

            if match is not None and len(_indent_of(line)) <= len(base):
                outside.add(match.group("name"))

        available = set(outside)
        used_else: set[int] = set()
        removed_if: list[int] = []
        removed_else: list[int] = []
        hoisted: list[str] = []

        for index in if_body:
            text = lines[index].strip()
            match_index = next(
                (
                    probe
                    for probe in else_body
                    if probe not in used_else and lines[probe].strip() == text
                ),
                None,
            )

            if match_index is None:
                continue

            match = _PURE_ASSIGNMENT.match(lines[index])

            if match is None:
                continue

            name = match.group("name")
            rhs = match.group("rhs")

            if not _is_pure_rhs(rhs):
                continue

            identifiers = _rhs_identifiers(rhs)

            if name in identifiers or not identifiers <= available:
                continue

            # 只外提「整段函数体里恰好这两处赋值」的名字：别处还有赋值的话，
            # 提到分支前会让那个名字的含义提前生效，不动。
            if _assignment_count(lines, name) != 2:
                continue

            removed_if.append(index)
            removed_else.append(match_index)
            used_else.add(match_index)
            hoisted.append(f"{base}{text}")
            available.add(name)

        if not hoisted:
            continue

        # 两个分支都必须还剩语句：外提不能把分支掏空（空的 ``if``/``else`` 是语法错误）。
        if len(removed_if) >= len(if_body) or len(removed_else) >= len(else_body):
            continue

        for index in sorted(removed_if + removed_else, reverse=True):
            del lines[index]

        for offset, text in enumerate(hoisted):
            lines.insert(if_index + offset, text)

        return len(hoisted)

    return 0


def _dedupe_pure_statements(body: str) -> str:
    """把逐字相同的**纯赋值语句**只留一份（Triton 产物 ``vN = <expr>`` 形态）。

    这是 ``_dedupe_loads`` 之后的第二道文本收口，只做两件保守的事：

    1. **同一直线段内的 CSE**：同缩进、中间没有结构行/写内存/reduction 跨行的
       两行 ``vN = <expr>``，RHS 逐字相同才合并；后来的名字改指第一个名字。
       名字在段外还有使用时整条放弃 —— 改名后第一处赋值未必在那个作用域里。
    2. **两分支公共纯赋值外提**：``if``/``else`` 两个平铺分支里逐字相同、且 RHS
       只引用 ``if`` 之前已绑定的名字（常量/``index``/``mask``/入参）的纯赋值，
       提前到 ``if`` 前算一次，两个分支里各删一份。这是真实产物里
       ``text.stmt_dup`` 的来源（连续路径/跨步路径把同一段 kernel 体渲染两遍），
       但这些赋值与分支状态无关，提前算不改变任何一路的结果。

    边界（任何一条不满足就原样返回 / 跳过该处，fail-closed）：

    * 只认单行赋值；括号不配平（跨物理行）不做；
    * RHS 里出现 ``tl.store``/``store``/``atomic``/``tl.load`` 不做（写内存、读内存
      各有归口；读内存归 ``_dedupe_loads``）；
    * RHS 里的调用只允许 ``tl.``/``triton.``/``libdevice.``/``math.``/``_nt_``
      这些无副作用的前缀；其余调用一律当有副作用；
    * 遇到 ``if``/``elif``/``else``/``for``/``while``/``{``/``}``/写内存/缩进变化
      清空段内表；两分支外提只处理平铺（无嵌套）且外提后两分支都非空的块；
    * 一个名字在整段函数体里必须恰好两处赋值（两分支各一处）才外提。

    默认开启（纯文本优化，不改语义）；``NINETOOTHED_TRITON_STMT_DEDUPE=0`` 关闭。
    """
    if not _STMT_DEDUPE_ENABLED or "=" not in body:
        return body

    lines = body.split("\n")

    for _ in range(_STMT_DEDUPE_ROUNDS):
        if _hoist_branch_common_statements_once(lines) == 0:
            break

    lines = _dedupe_straight_line_statements(lines)
    return "\n".join(lines)


def _render_index_expr(expression) -> str:
    return common.rewrite_index_math(expression.render(), c_style=False)


def _render_access_expression(expression, replacements) -> str:
    return common.rewrite_index_math(
        replace_symbols(expression.render(), replacements),
        c_style=False,
    )


#: 直连 ``CompiledKernel.run`` 的快速启动路径。
#:
#: 真机实测（RTX 4090 / Triton 3.1）：同一算子、同一数据，每次调用
#: ``kernel[grid](...)`` 13.13 µs，而直连 ``ck.run(...)`` 只要 **5.11 µs（2.57×）**，
#: 且设备端时间相同（3.30 vs 3.30 µs）—— 省下的全是 ``JITFunction.run`` 的
#: 参数绑定/签名解析/cache key 拼接/launch_metadata 构造。
#:
#: 默认关闭：``ck.run`` 的形参顺序随 triton 版本变化，**必须先在目标环境验证**。
#: 打开方式：``NINETOOTHED_FAST_LAUNCH=1``。任何一步不满足都会自动退回普通路径。
_FAST_LAUNCH_ENABLED = os.environ.get("NINETOOTHED_FAST_LAUNCH", "0") == "1"

#: 对齐形状的掩码消除（调用方保证最内层长度是 BLOCK_SIZE 的整数倍）。
#:
#: 真机+符号双重证明（``ninetoothed-1-2/analyze_mask_elision.py``）：
#: 当 ``N % BLOCK_SIZE == 0`` 且 ``BLOCK_SIZE % BLOCK == 0`` 时，网格覆盖的每个 lane
#: 都在界内（正向 3 584 组、反向 768 组、逐 lane 2 343 778 次，0 反例），
#: 掩码可以整体不生成。实测源码再降 **12.8%**（28 460 → 24 806 字节）。
#:
#: 生成的 launcher 会插入 ``_nt_require_aligned`` 断言，违反时**立刻报错**而不是算错。
#: 只对线性 tile 布局生效（归约路径未做该证明）。
_ASSUME_ALIGNED = os.environ.get("NINETOOTHED_ASSUME_ALIGNED", "0") == "1"


TARGET = TritonTarget()


def emit(kernel: Kernel):
    return common.emit(kernel, TARGET)


__all__ = ["TARGET", "TritonTarget", "emit"]


_CAST_LIKE = """

@triton.jit
def _nt_cast_like(value, reference):
    tensor_reference = reference
    return value.to(tensor_reference.dtype)
"""


_EXP_INPUT = """

@triton.jit
def _nt_exp_input(value):
    # A local assignment materializes inline scalars as Triton tensors.
    tensor_value = value
    dtype: tl.constexpr = tensor_value.dtype
    if dtype == tl.float16 or dtype == tl.bfloat16:
        return tensor_value.to(tl.float32)
    else:
        return tensor_value
"""


_VECTOR_ELEMENT = """

@triton.jit
def _nt_vector_element(value, index):
    width: tl.constexpr = value.dtype.primitive_bitwidth
    if width <= 8:
        bit_dtype = tl.uint8
    elif width == 16:
        bit_dtype = tl.uint16
    elif width == 32:
        bit_dtype = tl.uint32
    else:
        bit_dtype = tl.uint64
    if width == 1:
        bits = value.to(bit_dtype)
    else:
        bits = value.to(bit_dtype, bitcast=True)
    selected = tl.max(
        tl.where(tl.arange(0, value.shape[0]) == index, bits, tl.full(value.shape, 0, bit_dtype)),
        axis=0,
    ).to(bit_dtype)
    if value.dtype == tl.int1:
        return selected.to(value.dtype)
    return selected.to(value.dtype, bitcast=True)

"""


_RUNTIME_REDUCTION_IDENTITY = """

@triton.jit
def _nt_reduction_identity(dtype: tl.constexpr, operator: tl.constexpr, shape: tl.constexpr):
    # Triton's interpreter passes the dtype object itself, while the compiled
    # frontend passes a constexpr wrapper exposing ``.value``; accept both.
    dtype = getattr(dtype, "value", dtype)
    width: tl.constexpr = dtype.primitive_bitwidth
    if operator == "sum":
        if dtype.is_int():
            if width < 32:
                if dtype.is_int_signed():
                    return tl.full(shape, 0, tl.int32)
                return tl.full(shape, 0, tl.uint32)
        return tl.full(shape, 0, dtype)
    elif dtype == tl.float8e4nv:
        if operator == "max":
            return tl.full(shape, -448, dtype)
        else:
            return tl.full(shape, 448, dtype)
    elif dtype.is_floating():
        if operator == "max":
            return tl.full(shape, float("-inf"), dtype)
        else:
            return tl.full(shape, float("inf"), dtype)
    else:
        if width == 1:
            minimum, maximum = 0, 1
        elif dtype.is_int_signed():
            minimum, maximum = -(1 << (width - 1)), (1 << (width - 1)) - 1
        else:
            minimum, maximum = 0, (1 << width) - 1
        if operator == "max":
            return tl.full(shape, minimum, dtype)
        return tl.full(shape, maximum, dtype)
"""
