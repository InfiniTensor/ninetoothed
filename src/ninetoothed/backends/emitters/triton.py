"""Triton syntax hooks for the common SSA emitter."""

import keyword
import math
import os
import re
from dataclasses import dataclass, replace
from typing import Any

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


def _target_warp_size(kernel: Kernel) -> int:
    """Return the target's warp width, defaulting to 32 lanes.

    Reduction heuristics budget elements per warp.  A hard-coded 32-lane
    budget mis-sizes every kernel on targets whose warp is wider (for example
    the 64-lane Iluvatar parts), so prefer the explicit platform profile and
    fall back to the Triton runtime's detected target.
    """
    configured = _target_metadata(kernel).get("triton_warp_size")

    if configured is not None:
        try:
            warp_size = int(configured)
        except (TypeError, ValueError):
            warp_size = 0

        if warp_size > 0:
            return warp_size

    try:
        from triton.runtime import driver

        return int(driver.active.get_current_target().warp_size)
    except Exception:
        return 32


def _simple_flat_elementwise_kernel(kernel: Kernel) -> bool:
    """Whether every tensor uses a single plain one-dimensional tile access.

    Multi-dimensional and broadcast layouts have much more work per program
    index, and a larger launch block made several of them several times
    slower.  Restrict the larger block to the same simple shape that benefits
    from the flat-mask simplification in the shared emitter.
    """
    program = getattr(kernel, "ssa", None)

    if program is None:
        return False

    values = (*getattr(program, "inputs", ()), *getattr(program, "outputs", ()))

    if not values:
        return False

    for value in values:
        attrs = getattr(getattr(value, "type", None), "attrs", None) or {}

        if any(op != "tile" for op in attrs.get("layout_operations", ())):
            return False

        templates = attrs.get("access_templates", ())

        if len(templates) != 1 or len(templates[0].get("offsets", ())) != 1:
            return False

    return True


@dataclass(frozen=True, kw_only=True)
class TritonTarget(EmitterTarget):
    backend: Target = Target.TRITON
    language: str = "python/triton"
    suffix: str = "triton.py"
    source_route: str = "ssa-unified-triton-emitter"
    hoist_broadcast_reciprocal: bool = True
    vector_value_semantics: bool = True
    max_vector_numel: int | None = 1 << 20

    def program_id(self, axis: int = 0) -> str:
        return f"tl.program_id({axis})"

    def reduction_rows_per_program(self, kernel, reduction) -> int:
        from ninetoothed.backends.triton_reductions import short_reduction_row_batch

        return short_reduction_row_batch(kernel, reduction)

    def reduction_rows_dynamic(self, kernel, reduction) -> bool:
        from ninetoothed.backends.triton_reductions import (
            dynamic_reduction_row_batch,
        )

        return dynamic_reduction_row_batch(kernel, reduction)

    def vector_reduce(
        self, operator: str, operand: str, axis: int, *, keep_dims: bool = False
    ) -> str:
        dims = ", keep_dims=True" if keep_dims else ""

        return f"tl.{operator}({operand}, axis={axis}{dims})"

    def dtype_sample(self, dtype: str) -> str:
        return f"tl.full((), 1, tl.{common.normalize_dtype(dtype)})"

    def parameter_sample(self, name, info):
        return name if info.ndim == 0 else f"tl.full((), 1, {name}.dtype.element_ty)"

    def value_dtype(self, value: str) -> str:
        return f"(_nt_cast_like(tl.full((), 1, tl.int32), {value})).dtype"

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

    def format_block_dot(self, operation, args, context):
        del operation

        if len(args) != 2:
            return self.call("block_dot", args)

        precision = _target_metadata(context.kernel).get("triton_dot_input_precision")

        if isinstance(precision, str) and precision:
            return f"tl.dot({args[0]}, {args[1]}, input_precision={precision!r})"

        return f"tl.dot({args[0]}, {args[1]})"

    def call(self, name, args):
        if name == "where":
            return self.where(args[0], args[1], args[2])

        if name == "atomic_add":
            return f"tl.atomic_add({args[0]}, {args[1]})"

        if name == "load" and args:
            return f"tl.load({args[0]})"

        if name == "block_dot" and len(args) == 2:
            return f"tl.dot({args[0]}, {args[1]})"

        # Parallel prefix scan.  ``axis`` is an integer operand so callers can
        # still pass it explicitly; for the common last-axis case a single
        # operand scans the whole tile.  The add combiner is emitted as a
        # module-level @triton.jit helper (see _ASSOCIATIVE_SCAN).
        if name == "associative_scan":
            axis = args[1] if len(args) > 1 else -1
            return f"tl.associative_scan({args[0]}, axis={axis}, combine_fn=_nt_add)"

        if name == "expm1":
            return f"({self.call('exp', args)} - 1.0)"

        if name in {"exp", "exp2"}:
            return f"tl.{name}(_nt_exp_input({args[0]}))"

        functions = {
            "transpose": "tl.trans",
            "abs": "tl.abs",
            "acos": "libdevice.acos",
            "asin": "libdevice.asin",
            "atan": "libdevice.atan",
            "atan2": "libdevice.atan2",
            "_atan2_approx": "libdevice.atan2",
            "ceil": "tl.ceil",
            "cos": "tl.cos",
            "cosh": "libdevice.cosh",
            "erf": "tl.erf",
            "exp": "tl.exp",
            "exp2": "tl.exp2",
            "floor": "tl.floor",
            "trunc": "libdevice.trunc",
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
            "sinh": "libdevice.sinh",
            "sqrt": "tl.sqrt",
            "tan": "libdevice.tan",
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
        # Keep the runtime warp count and the layout-time warp count on the
        # same per-warp element budget, scaled from the 32-lane baseline.
        reduction_warp_budget = 16 * _target_warp_size(kernel)
        ssa_program = getattr(kernel, "ssa", None)
        schedule = dict(getattr(ssa_program, "metadata", {}).get("schedule", {}))
        elementwise_grid = schedule.get("granularity") == "elementwise-grid"
        simple_flat = elementwise_grid and _simple_flat_elementwise_kernel(kernel)
        default_block = 2048 if simple_flat else 256
        requested_block = kernel.compiler_options.get("block_size")

        if requested_block is None:
            requested_block = os.environ.get("NINETOOTHED_TRITON_BLOCK_SIZE")

        block_expr: str | None = None

        if requested_block is None and "triton_block_size" not in target_metadata:
            if elementwise_grid:
                # An elementwise program is flat over the tensor, so its block
                # decides how many elements each CTA owns.  At 256 a CTA spends
                # most of its time on setup and on re-loading per-channel
                # parameters: on C500 the same broadcast elementwise kernel runs
                # in 22.5us at 256 and 9.9us at 1024.  Grow the block with the
                # tensor, but keep small tensors small so they stay one CTA.
                block_expr = (
                    f"max(256, min({2048 if simple_flat else 1024}, "
                    f"triton.next_power_of_2({context.total})))"
                )

        block_size = int(
            requested_block
            if requested_block is not None
            else target_metadata.get("triton_block_size", default_block)
        )

        if block_size < 1 or block_size & (block_size - 1):
            raise ValueError("Triton block size must be a positive power of two.")

        block_literal = block_expr if block_expr is not None else str(block_size)

        if grid_limit is not None:
            grid_limit = int(grid_limit)

            if grid_limit < 1:
                raise ValueError("Triton grid limit must be positive.")

        # Shape and stride arguments are normally runtime scalars so that one
        # compiled kernel serves every shape.  Specialising them (Triton
        # recompiles per distinct value, exactly like any other ``tl.constexpr``
        # argument) lets the backend constant-fold every bounds check and every
        # tile-coordinate division, which removes the bulk of the integer work
        # in permutation/gather kernels.  Opt out with
        # ``NINETOOTHED_TRITON_CONSTEXPR_SHAPES=0``.
        specialize_shapes = os.environ.get(
            "NINETOOTHED_TRITON_CONSTEXPR_SHAPES", "1"
        ) not in ("0", "false", "False")
        runtime_params = (
            set()
            if specialize_shapes
            else set(kernel.metadata.get("runtime_shape_params", ()))
        )
        private_meta = tuple(context.private_meta_parameters)
        dynamic_rows = context.reduction_rows_dynamic
        params = ",\n    ".join(
            (
                *context.variables,
                *context.outputs,
                *[
                    axis if axis in runtime_params else f"{axis}: tl.constexpr"
                    for axis in context.shape_params
                ],
                *[f"{name}: tl.constexpr" for name, _value in private_meta],
                *(["NT_REDUCTION_ROWS: tl.constexpr"] if dynamic_rows else []),
                "BLOCK: tl.constexpr",
            )
        )
        public_launch_params = (
            *context.variables,
            *context.outputs,
            *context.shape_params,
        )
        kernel_args = ",\n        ".join(
            (
                *context.variables,
                *context.outputs,
                *context.shape_params,
                *(["NT_REDUCTION_ROWS=nt_reduction_rows"] if dynamic_rows else []),
            )
        )
        private_kernel_args = "\n        ".join(
            f"{name}=_ninetoothed_{name.lower()}," for name, _value in private_meta
        )

        schedule = kernel.ssa.metadata.get("schedule", {}) if kernel.ssa else {}
        explicit_warps = os.environ.get(
            "NINETOOTHED_TRITON_NUM_WARPS"
        ) or kernel.compiler_options.get("num_warps")
        num_warps_value = explicit_warps or schedule.get("num_warps")
        num_stages_value = os.environ.get("NINETOOTHED_TRITON_NUM_STAGES") or (
            kernel.compiler_options.get("num_stages") or schedule.get("num_stages")
        )
        auto_warps = (
            _reduction_num_warps(context)
            if context.vector_program and explicit_warps is None
            else None
        )
        num_warps = (
            auto_warps
            if auto_warps is not None
            else (
                num_warps_value[0]
                if isinstance(num_warps_value, tuple)
                else num_warps_value or 4
            )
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
            offsets = "tl.arange(0, BLOCK)"
        else:
            block = block_literal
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
        launch_rows = ""
        launch_warps = "_ninetoothed_num_warps"

        mask = (
            "True"
            if context.block_program or context.scalar_program
            else f"offsets < ({context.total})"
        )
        row_setup = ""

        if context.reduction_rows_per_program > 1 or dynamic_rows:
            reduction = schedule["reduction"]
            logical_total = common.rewrite_index_math(
                common.product(
                    (*reduction["program_shape"], *reduction["parallel_shape"])
                ),
                c_style=False,
            )
            rows = (
                "NT_REDUCTION_ROWS"
                if dynamic_rows
                else str(context.reduction_rows_per_program)
            )
            row_setup = (
                f"nt_reduction_rows = ({program_id} * {rows} + "
                f"tl.arange(0, {rows}))[:, None]\n"
                f"nt_reduction_row_mask = nt_reduction_rows < ({logical_total})\n"
            )
            offsets += "[None, :]"

            # The program mask bounds each lane's column *and* its row.  The
            # tile width (``context.total``) is a tunable block that may be
            # padded past the logical row length, so bounding by it would let a
            # wide block read the neighbouring rows and quietly change the
            # reduction result.  Bound by the operand's real source extent
            # instead; whole-tile accesses then drop the per-dimension source
            # checks without losing correctness.
            column_extent = reduction.get("source_extent") or context.total
            mask = f"nt_reduction_row_mask & (offsets < ({column_extent}))"

            if dynamic_rows:
                from ninetoothed.backends.triton_reductions import (
                    reduction_row_element_budget,
                )

                row_element_budget = reduction_row_element_budget(kernel, reduction)
                row_count_expr = os.environ.get("NINETOOTHED_REDUCTION_ROWS") or (
                    f"max(1, min(64, {row_element_budget} // block))"
                )
                launch_rows = (
                    f"    nt_reduction_rows = {row_count_expr}\n"
                    "    nt_num_warps = max(1, min(4, (block * nt_reduction_rows) // "
                    f"{reduction_warp_budget}))\n"
                )
                launch_warps = "nt_num_warps"
                launch_grid = f"(triton.cdiv({logical_total}, nt_reduction_rows),)"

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
                f"    mask = {mask}\n"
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
            program_count = f"triton.cdiv({context.grid_total}, block)"
            launch_grid = f"({program_count},)"

        if not uses_grid_stride_loop:
            kernel_body = (
                f"{row_setup}offsets = {offsets}\n"
                f"{self.index_name} = offsets\n"
                f"mask = {mask}\n"
                f"{body}"
            )

        result = context.outputs[0] if context.outputs else "None"

        return f'''"""Triton lowering generated by NineToothed from ssa.Program.

Kernel: {kernel.kernel_name}
Lowering IR: ssa.Program
"""

import triton
import triton.language as tl
from math import floor
from triton.language.extra import libdevice
{_RUNTIME_REDUCTION_IDENTITY if "_nt_reduction_identity(" in body else ""}
{_CAST_LIKE if "_nt_cast_like(" in body or "_nt_exp_input(" in body else ""}
{_EXP_INPUT if "_nt_exp_input(" in body else ""}
{_VECTOR_ELEMENT if "_nt_vector_element(" in body else ""}
{_ASSOCIATIVE_SCAN if "_nt_add" in body else ""}

@triton.jit
def {kernel.kernel_name}_kernel(
    {params},
):
{common.indent_block(kernel_body, "    ")}

def launch_{kernel.kernel_name}({launch_params}):
    block = {block}
{launch_rows}{launch_guard}    grid = {launch_grid}
    {kernel.kernel_name}_kernel[grid](
        {kernel_args},
        {private_kernel_args}
        BLOCK=block,
        num_warps={launch_warps},
        num_stages=_ninetoothed_num_stages,
    )
    return {result}
'''


def _render_index_expr(expression) -> str:
    return common.rewrite_index_math(expression.render(), c_style=False)


def _render_access_expression(expression, replacements) -> str:
    return common.rewrite_index_math(
        replace_symbols(expression.render(), replacements),
        c_style=False,
    )



def _reduction_num_warps(context: ModuleRenderContext) -> int:
    """Choose warps so a short row reduction stays within a small lane group.

    Triton's default of four warps spreads a 32-wide row across warps, which
    turns every ``reduce<axis=1>`` into a shared-memory reduction.  Packing
    more rows into one warp keeps the reduction in registers and was about
    twice as fast for the 32/64-wide rows of this catalog.  The element budget
    per warp is 16 per lane, i.e. 512 on a 32-lane warp and 1024 on a 64-lane
    warp; the measured 512-element sweep was taken on 32 lanes.
    """
    width = str(context.total)

    if not width.isdigit():
        # The launch picks the row count from ``BLOCK`` at run time, keeping
        # one program at or below 1024 elements; one warp is then enough.
        return 1

    padded = 1 << max(0, (int(width) - 1).bit_length())
    rows = context.reduction_rows_per_program

    if rows <= 1 and context.reduction_rows_dynamic:
        rows = 8
    rows = max(1, rows)

    budget = 16 * _target_warp_size(context.kernel)

    return max(1, min(4, (padded * rows) // budget))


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
    tensor_value = _nt_cast_like(value, value)
    if tensor_value.dtype == tl.float16:
        return tensor_value.to(tl.float32)
    elif tensor_value.dtype == tl.bfloat16:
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


_ASSOCIATIVE_SCAN = """

@triton.jit
def _nt_add(left, right):
    return left + right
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
