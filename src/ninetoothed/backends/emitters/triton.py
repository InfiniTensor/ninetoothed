"""Triton syntax hooks for the common SSA emitter."""

import keyword
import math
import re
from dataclasses import dataclass, replace
from typing import Any

from ninetoothed.backends.core import Target
from ninetoothed.backends.emitters import ssa as common
from ninetoothed.backends.emitters.base import EmitterTarget, ModuleRenderContext
from ninetoothed.backends.emitters.expressions import replace_symbols
from ninetoothed.compiler.effects import is_pointwise_expression, pure_expression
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


def _is_mlu_vector_reduction(context, reduction, axis):
    kernel = context.kernel

    return (
        kernel.compiler_options.get("target", {}).get("platform") == "cambricon-mlu590"
        and context.vector_program
        and reduction.get("mode") == "row-vector"
        and reduction.get("axis") == axis
        and len(kernel.ssa.blocks) == 1
    )


def _is_mlu_row_program(context, reduction):
    if not _is_mlu_vector_reduction(context, reduction, 1) or len(context.outputs) != 1:
        return False

    operations = context.kernel.ssa.blocks[0].operations
    output = context.outputs[0]

    if reduction.get("parallel_shape") != ("1",):
        reductions = [op for op in operations if op.opcode.startswith("reduce.")]

        if not (
            len(reduction.get("value_shape", ())) == 2
            and reduction.get("result_shape") == reduction.get("parallel_shape")
            and len(reductions) == 1
            and (reductions[0].opcode == "reduce.sum" or _is_single_extremum(context))
            and operations[-1].operands[:1] == (reductions[0].results[0].name,)
        ):
            return False

    return (
        bool(operations)
        and operations[-1].opcode == "mem.store"
        and set(operations[-1].attrs) == {"target"}
        and operations[-1].operands[1] == output
        and all(
            not op.regions and op.opcode != "mem.store" and output not in op.operands
            for op in operations[:-1]
        )
    )


def _is_single_extremum(context):
    operations = context.kernel.ssa.blocks[0].operations

    if len(operations) != 2:
        return False

    extremum, store = operations

    return (
        extremum.opcode in {"reduce.max", "reduce.min"}
        and len(extremum.results) == 1
        and store.operands[0] == extremum.results[0].name
    )


def _is_mlu_column_reduction(context, reduction):
    """Recognize an independent output per column of a two-dimensional tile."""
    return (
        _is_mlu_vector_reduction(context, reduction, 0)
        and len(reduction.get("value_shape", ())) == 2
        and reduction.get("result_shape") == reduction.get("parallel_shape")
    )


def _is_direct_mlu_column_reduction(context, reduction):
    if not _is_mlu_column_reduction(context, reduction) or len(context.outputs) != 1:
        return False

    kernel = context.kernel
    operations = kernel.ssa.blocks[0].operations

    if not operations:
        return False

    *expressions, store = operations
    output = context.outputs[0]

    return (
        store.opcode == "mem.store"
        and store.attrs == {"target": output}
        and len(store.operands) == 2
        and store.operands[1] == output
        and tuple(reduction.get("reductions", ())) == (store.operands[0],)
        and all(
            pure_expression(op)
            and (
                output not in op.operands
                or op.opcode in {"index.offset", "shape.dim", "tensor.stride"}
            )
            for op in expressions
        )
    )


def _can_split_mlu_column_reduction(context, reduction):
    if not (
        _is_mlu_column_reduction(context, reduction)
        and reduction.get("requires_reduction_domain_mask")
    ):
        return False

    return _independent_reduction_stores(context, reduction, {"tile", "squeeze"})


def _can_split_mlu_row_sum(context, reduction):
    """Cover row sums using output coordinates or a pointwise epilogue."""
    if not (
        _is_mlu_vector_reduction(context, reduction, 1)
        and len(context.outputs) == 1
        and len(reduction.get("value_shape", ())) == 2
        and reduction.get("result_shape") == reduction.get("parallel_shape")
        and len(reduction.get("reductions", ())) == 1
        and context.operations[reduction["reductions"][0]].opcode == "reduce.sum"
    ):
        return False

    # These output views preserve row ownership. In particular, offset
    # queries use the logical program id and never read the output buffer.
    return _independent_reduction_stores(
        context, reduction, {"tile", "squeeze", "unsqueeze", "flatten"}
    )


def _independent_reduction_stores(context, reduction, allowed_layouts):
    """Prove whole, independently written outputs in the scheduled domain."""
    outputs = set(context.outputs)
    operations = context.kernel.ssa.blocks[0].operations
    stores = context.stores
    result_shape = tuple(reduction["result_shape"])
    program_shape = tuple(reduction["program_shape"])
    # The common schedule supplies one program domain for the reductions.
    # Every write must consume a scheduled reduction in that same domain.
    reduced_values = set(reduction["reductions"])

    for op in operations:
        if (
            is_pointwise_expression(op)
            and reduced_values.intersection(op.operands)
            and all(result.type.shape == result_shape for result in op.results)
        ):
            reduced_values.update(result.name for result in op.results)

    if not (
        stores
        and len(stores) == len(outputs)
        and {op.operands[1] for op in stores} == outputs
        and all(
            op.attrs == {"target": op.operands[1]}
            and context.value_types[op.operands[0]].shape == result_shape
            and op.operands[0] in reduced_values
            for op in stores
        )
        and all(
            (op.opcode == "mem.store" and not op.regions)
            or (
                pure_expression(op)
                and (
                    outputs.isdisjoint(op.operands)
                    or op.opcode in {"index.offset", "shape.dim", "tensor.stride"}
                )
            )
            for op in operations
        )
    ):
        return False

    return all(
        tensor.layout is not None
        and len(tensor.layout.levels) == len(tensor.layout.value_accesses) == 1
        and tensor.jagged_dim is None
        and not tensor.attrs.get("custom_tiling", True)
        and set(tensor.attrs.get("layout_operations", ())) <= allowed_layouts
        and tuple(dim.render() for dim in tensor.layout.application_shape)
        == result_shape
        and tuple(dim.render() for dim in tensor.layout.view_shape) == program_shape
        for tensor in context.kernel.tensors
        if tensor.name in outputs
    )


@dataclass(frozen=True, kw_only=True)
class TritonTarget(EmitterTarget):
    backend: Target = Target.TRITON
    tan_function: str = "tl.tan"
    language: str = "python/triton"
    suffix: str = "triton.py"
    source_route: str = "ssa-unified-triton-emitter"
    vector_value_semantics: bool = True
    max_vector_numel: int | None = 1 << 20

    def program_id(self, axis: int = 0) -> str:
        return f"tl.program_id({axis})"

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
            "tan": self.tan_function,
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
            return (f"tl.arange(0, {axes[0]})",)

        rank = len(axes)
        coords = []

        for dim, axis in enumerate(axes):
            slices = ["None"] * rank
            slices[dim] = ":"
            coords.append(f"tl.arange(0, {axis})[{', '.join(slices)}]")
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
        params = ",\n    ".join(
            (
                *context.variables,
                *context.outputs,
                *[
                    axis if axis in runtime_params else f"{axis}: tl.constexpr"
                    for axis in context.shape_params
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
            (*context.variables, *context.outputs, *context.shape_params)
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
        reduction = schedule.get("reduction", {})
        mlu_row = grid_limit is not None and (
            _is_mlu_row_program(context, reduction)
            or _can_split_mlu_row_sum(context, reduction)
        )
        mlu_column_split = grid_limit is not None and _can_split_mlu_column_reduction(
            context, reduction
        )
        stride_on_overflow = grid_limit is not None and (
            mlu_row
            and _is_single_extremum(context)
            or not mlu_column_split
            and _is_direct_mlu_column_reduction(context, reduction)
        )
        split_on_overflow = mlu_column_split or mlu_row and not stride_on_overflow
        program_id = (
            "ninetoothed_program_id"
            if uses_grid_stride_loop or stride_on_overflow
            else "tl.program_id(0)"
        )

        if context.block_program:
            block = "1"
            offsets = "0"
        elif context.scalar_program:
            block = "1"
            offsets = program_id
        elif context.vector_program:
            block = f"triton.next_power_of_2({context.total})"
            offsets = "tl.arange(0, BLOCK)"
        else:
            block = str(block_size)
            offsets = f"{program_id} * BLOCK + tl.arange(0, BLOCK)"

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

        mask = (
            "True"
            if context.block_program or context.scalar_program
            else f"offsets < ({context.total})"
        )

        if uses_grid_stride_loop or stride_on_overflow:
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
            stride_body = body.replace("tl.program_id(0)", program_id)

            kernel_body = (
                f"for {program_id} in tl.range(tl.program_id(0), "
                f"{kernel_logical_total}, tl.num_programs(0)):\n"
                f"    offsets = {offsets}\n"
                f"    {self.index_name} = offsets\n"
                f"    mask = {mask}\n"
                f"{common.indent_block(stride_body, '    ')}"
            )
            launch_guard = (
                f"    if _ninetoothed_num_warps > {grid_limit}:\n"
                '        raise ValueError("Triton num_warps cannot exceed the grid limit.")\n'
            )
            launch_grid = (
                f"(min({logical_total}, max(1, {grid_limit} // "
                "_ninetoothed_num_warps)),)"
            )

            if stride_on_overflow:
                params += ",\n    NINETOOTHED_GRID_STRIDE: tl.constexpr"
                launch_guard += (
                    f"    _ninetoothed_count = {logical_total}\n"
                    f"    _ninetoothed_capacity = {grid_limit} // _ninetoothed_num_warps\n"
                )
                launch_grid = "(min(_ninetoothed_count, _ninetoothed_capacity),)"
                private_kernel_args += (
                    "\n        NINETOOTHED_GRID_STRIDE="
                    "_ninetoothed_count > _ninetoothed_capacity,"
                )
                overflow_body = kernel_body
        elif not has_explicit_program_grid:
            program_count = f"triton.cdiv({context.grid_total}, block)"
            launch_grid = f"({program_count},)"

        if not uses_grid_stride_loop:
            kernel_body = (
                f"offsets = {offsets}\n"
                f"{self.index_name} = offsets\n"
                f"mask = {mask}\n"
                f"{body}"
            )

            if stride_on_overflow:
                kernel_body = (
                    "if NINETOOTHED_GRID_STRIDE:\n"
                    f"{common.indent_block(overflow_body, '    ')}\n"
                    "else:\n"
                    f"{common.indent_block(kernel_body, '    ')}"
                )
            elif split_on_overflow:
                params += (
                    ",\n    NINETOOTHED_GRID_2D: tl.constexpr,"
                    "\n    NINETOOTHED_ROW_BASE: tl.constexpr"
                )
                requires_aligned_warps = (
                    "" if mlu_column_split else " and _ninetoothed_num_warps % 4 == 0"
                )
                launch_guard = (
                    f"    _ninetoothed_count = {context.grid_total}\n"
                    f"    _ninetoothed_capacity = {grid_limit} // _ninetoothed_num_warps\n"
                    "    _ninetoothed_split = (0 < _ninetoothed_capacity < _ninetoothed_count"
                    f" <= 2147483647{requires_aligned_warps})\n"
                    "    if _ninetoothed_split:\n"
                    "        _ninetoothed_x = 1 << (_ninetoothed_capacity.bit_length() - 1)\n"
                    "        _ninetoothed_y, _ninetoothed_tail = divmod(_ninetoothed_count, _ninetoothed_x)\n"
                    f"        _ninetoothed_split = _ninetoothed_y <= {grid_limit}\n"
                )
                launch_grid = (
                    "(_ninetoothed_x, _ninetoothed_y) if _ninetoothed_split "
                    "else (_ninetoothed_count,)"
                )
                private_kernel_args += (
                    "\n        NINETOOTHED_GRID_2D=_ninetoothed_split,"
                    "\n        NINETOOTHED_ROW_BASE=_ninetoothed_base,"
                )
                mapped_body = kernel_body.replace(
                    "tl.program_id(0)", "_ninetoothed_row"
                )
                kernel_body = (
                    "if NINETOOTHED_GRID_2D:\n"
                    "    _ninetoothed_row = NINETOOTHED_ROW_BASE + tl.program_id(1) * tl.num_programs(0) + tl.program_id(0)\n"
                    f"{common.indent_block(mapped_body, '    ')}\n"
                    "else:\n"
                    f"{common.indent_block(kernel_body, '    ')}"
                )

        result = context.outputs[0] if context.outputs else "None"
        invocation = (
            f"{kernel.kernel_name}_kernel[grid](\n"
            f"        {kernel_args},\n        {private_kernel_args}\n"
            "        BLOCK=block,\n        num_warps=_ninetoothed_num_warps,\n"
            "        num_stages=_ninetoothed_num_stages,\n    )"
        )

        if split_on_overflow:
            invocation = (
                "_ninetoothed_base = 0\n    "
                + invocation
                + "\n    if _ninetoothed_split and _ninetoothed_tail:\n"
                "        _ninetoothed_base = _ninetoothed_x * _ninetoothed_y\n"
                "        grid = (_ninetoothed_tail,)\n"
                + common.indent_block(invocation, "        ")
            )

        return f'''"""Triton lowering generated by NineToothed from ssa.Program.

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

@triton.jit
def {kernel.kernel_name}_kernel(
    {params},
):
{common.indent_block(kernel_body, "    ")}

def launch_{kernel.kernel_name}({launch_params}):
    block = {block}
{launch_guard}    grid = {launch_grid}
    {invocation}
    return {result}
'''


def _render_index_expr(expression) -> str:
    return common.rewrite_index_math(expression.render(), c_style=False)


def _render_access_expression(expression, replacements) -> str:
    return common.rewrite_index_math(
        replace_symbols(expression.render(), replacements),
        c_style=False,
    )


TARGET = TritonTarget()


def emit(kernel: Kernel):
    target = TARGET

    if kernel.compiler_options.get("target", {}).get("platform") == "cambricon-mlu590":
        # The MLU Triton package exposes `tan` on `libdevice`, not `tl`.
        target = replace(target, tan_function="libdevice.tan")

    return common.emit(kernel, target)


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
    dtype = dtype.value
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
