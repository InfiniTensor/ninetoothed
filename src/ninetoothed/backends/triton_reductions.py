"""Triton scheduling for short rows and optional block reductions.

Insert ``ssa.triton.block_reductions`` after the default schedule passes and
before target validation through ``CompileRequest.pipeline``. Rejected graphs
retain their original schedule with a reason in ``schedule.block_reductions``.

``CompileRequest.pass_options`` can set ``max_block_elements`` (default 4096)
and ``max_total_elements`` (default 32768) for this pass. The latter bounds the
sum of SSA value sizes, conservatively estimating register pressure rather than
predicting occupancy. The block size also has a hard limit of 65536 elements.
These limits are candidate controls, not an automatic tuning policy.

The optional block pass selects FP32 reductions with explicit axes. Parallel
summation can change rounding relative to the serial fallback.
"""

import os
from dataclasses import replace
from math import prod

from ninetoothed.backends.core import Target
from ninetoothed.compiler.effects import broadcast_view_parts, is_pointwise_expression
from ninetoothed.compiler.passes import LANGUAGE_SPECIFIC, Pass
from ninetoothed.dtype import normalize_dtype

_OPERATIONS = frozenset(
    {
        "arith.constant",
        # Dtype descriptors are compile-time metadata used by tensor casts.
        "dtype.constant",
        "dtype.of",
        "arith.add",
        "arith.sub",
        "arith.mul",
        "arith.div",
        "arith.neg",
        "arith.maximum",
        "arith.minimum",
        "math.exp",
        "math.exp2",
        "math.log",
        "math.log2",
        "math.sqrt",
        "math.rsqrt",
        "tensor.view",
        "linalg.transpose",
        "shape.dim",
        "tensor.cast",
        "reduce.sum",
        "reduce.max",
        "reduce.min",
        "mem.store",
    }
)
_TILED_REDUCTION_LAYOUT_OPERATIONS = frozenset(
    {"flatten", "pad", "ravel", "squeeze", "tile", "unsqueeze"}
)


def _short_reduction_candidate(kernel, reduction):
    """Return whether a reduction may batch rows, and which tile shape it uses.

    ``True`` means a single-row tile (``parallel_shape == ("1",)``), ``False``
    a short tiled reduction.  ``None`` rejects the graph.  The width is
    intentionally not inspected here so callers can decide whether a static or
    a launch-time batch size is appropriate.
    """
    optimization = kernel.ssa.metadata.get("optimization", {})
    single_row_tile = reduction["parallel_shape"] == ("1",)

    if single_row_tile:
        # Row batching renames the program's row axis to a batch of rows and
        # re-derives each element address from it.  A kernel whose every source
        # is 1-D has no row stride to re-derive from (``dot`` squeezes a 1-D
        # vector into a (1, N) tile), so the launch would ask for N rows while
        # the tile carries one and Triton rejects the shape mismatch.
        source_ranks = [
            tensor.attrs.get("source_ndim", tensor.ndim) or 1
            for tensor in kernel.tensors
        ]

        if source_ranks and max(source_ranks) < 2:
            return None

    if (
        reduction["axis"] != 1
        or len(reduction["parallel_shape"]) != 1
        or not optimization.get(
            "batch_short_reductions" if single_row_tile else "batch_tiled_reductions"
        )
    ):
        return None

    schedule = kernel.ssa.metadata.get("schedule", {})

    if not single_row_tile and {"row_group", "block_reductions"} & schedule.keys():
        return None

    logical_shape = _static_shape(
        (*reduction["program_shape"], *reduction["parallel_shape"])
    )

    if logical_shape is not None and prod(logical_shape) < 128:
        return None

    operations = kernel.ssa.blocks[0].operations
    stores = tuple(op for op in operations if op.opcode == "mem.store")
    reductions = set(reduction["reductions"])

    if not stores or any(
        set(store.attrs) - {"target", "target_shape"} for store in stores
    ):
        return None

    store_targets = {store.operands[1] for store in stores}

    if len(store_targets) != len(stores):
        return None

    for op in operations:
        if op.opcode == "mem.store":
            if op.operands[0] in store_targets:
                return None
            continue

        if (
            op.regions
            or any(operand in store_targets for operand in op.operands)
            or any(len(result.type.shape) > 2 for result in op.results)
        ):
            return None

        if op.opcode.startswith("reduce."):
            if op.results[0].name not in reductions or op.attrs.get("axis") not in {
                1,
                -1,
            }:
                return None
        elif not (
            is_pointwise_expression(op)
            or op.opcode.startswith("dtype.")
            or op.opcode == "shape.dim"
            or (not op.attrs.get("source") and broadcast_view_parts(op))
        ):
            return None

    for tensor in kernel.tensors:
        source_rank = tensor.attrs.get("source_ndim", tensor.ndim)

        if source_rank == 0:
            continue

        layout = tensor.layout

        if layout is None or len(layout.levels) != 1 or tensor.jagged_dim is not None:
            return None

        layout_ops = set(tensor.attrs.get("layout_operations") or ())
        custom_tiling = tensor.attrs.get("custom_tiling", True)

        if single_row_tile:
            # Broadcast-only layout operations (``expand``, ``unsqueeze`` and
            # ``squeeze``) do not change the row domain: a parameter such as
            # ``gamma[None, :].expand((rows, -1))`` still reads one value per
            # column.  Rejecting them kept row batching off for every
            # layer-norm / rms-norm style kernel, which is exactly the shape
            # that benefits most from packing several short rows into one
            # program.
            if (
                custom_tiling
                or layout_ops - {"tile", "expand", "unsqueeze", "squeeze", "_slice_dim"}
                or source_rank not in {1, 2}
                # A one-dimensional parameter broadcast to ``(rows, cols)``
                # keeps one value per column; its application shape gains a
                # leading extent of one instead of matching ``source_rank``.
                or len(layout.application_shape) not in {source_rank, 2}
                or (
                    layout.application_shape[0].render() != "1"
                    # A rank-one parameter tiled straight to the column extent
                    # (``gamma.tile((hidden,))`` followed by ``expand((1, -1))``,
                    # which the layout keeps at rank one) also reads exactly
                    # one value per column and is safe to row-batch.
                    and not (
                        len(layout.application_shape) == 1
                        and layout.application_shape[0].render()
                        == str(reduction["extent"])
                    )
                )
            ):
                return None
        elif (
            "tile" not in layout_ops
            or layout_ops - _TILED_REDUCTION_LAYOUT_OPERATIONS
            or len(layout.value_accesses) != 1
            or len(layout.application_shape) not in {1, 2}
            or layout.application_shape[0].render() != reduction["parallel_shape"][0]
            or (
                tensor.name in store_targets
                and (custom_tiling or "pad" in layout_ops)
            )
        ):
            return None

    return single_row_tile


def short_reduction_row_batch(kernel, reduction):
    """Batch independent, statically short tiles without changing the SSA domain."""
    single_row_tile = _short_reduction_candidate(kernel, reduction)

    if single_row_tile is None:
        return 1

    width = str(reduction["extent"])

    if not width.isdecimal() or not 2 <= int(width) <= 128:
        return 1

    column_block = 1 << (int(width) - 1).bit_length()
    override = os.environ.get("NINETOOTHED_REDUCTION_ROWS")

    if single_row_tile:
        # Multiple reductions in one row (for example max + sum in softmax)
        # increase live values. Use a smaller tile to control register pressure;
        # a single reduction can still pack twice as many elements.
        if override and override.isdigit():
            return max(1, int(override))
        budget = reduction_row_element_budget(kernel, reduction)
        return min(64, max(8, budget // column_block))

    # Short windows can use a wider row tile while keeping the block bounded.
    return min(64, max(8, 256 // column_block))


def dynamic_reduction_row_batch(kernel, reduction):
    """Batch rows when the width is a launch-time symbol.

    The row count is a constexpr kernel parameter chosen from ``BLOCK`` at
    launch, so a single generated kernel covers narrow and wide rows: eight
    rows for width <= 128, fewer rows as the block grows, and one row once the
    block reaches 1024 elements.
    """
    single_row_tile = _short_reduction_candidate(kernel, reduction)

    if single_row_tile is not True:
        return False

    return not str(reduction["extent"]).isdecimal()


def reduction_row_element_budget(kernel, reduction):
    """Return the per-program element budget for independent reduction rows."""
    del reduction  # The reduction count is a property of the fused SSA program.
    operations = kernel.ssa.blocks[0].operations
    reduction_count = sum(op.opcode.startswith("reduce.") for op in operations)
    return 512 if reduction_count > 1 else 1024


class TritonBlockReductions(Pass):
    """Evaluate bounded reduction graphs once per arranged output block."""

    name = "ssa.triton.block_reductions"
    category = LANGUAGE_SPECIFIC
    phase = "optimization"
    supported_backends = (Target.TRITON,)
    default_enabled = False

    def run(self, program, context):
        schedule = dict(program.metadata.get("schedule", {}))
        schedule["block_reductions"] = analyze_block_reductions(program, context)

        return replace(
            program, metadata=dict(program.metadata) | {"schedule": schedule}
        )


def analyze_block_reductions(program, context, *, allow_row_vector=False):
    """Check block legality, preserving row-vector schedules unless opted out."""
    options = dict(context.pass_options.get(TritonBlockReductions.name, {}))
    unknown = options.keys() - {"max_block_elements", "max_total_elements"}

    if unknown:
        raise ValueError(f"Unknown block reduction options: {sorted(unknown)}.")

    limits = {"max_block_elements": 4096, "max_total_elements": 32768} | options

    for name, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Block reduction option `{name}` must be positive.")

    schedule = program.metadata.get("schedule", {})
    reason = _rejection(
        program, context, schedule, allow_row_vector=allow_row_vector, **limits
    )

    return {
        "enabled": reason is None,
        "reason": reason or "bounded straight-line reduction graph",
        **limits,
    }


def _rejection(
    program,
    context,
    schedule,
    *,
    allow_row_vector,
    max_block_elements,
    max_total_elements,
):
    if context.resolved_target.backend != Target.TRITON:
        return "requires the Triton backend"

    if (
        schedule.get("reduction", {}).get("mode") == "row-vector"
        and not allow_row_vector
    ):
        return "preserve the existing row-vector schedule"

    operations = program.blocks[0].operations
    reductions = tuple(op for op in operations if op.opcode.startswith("reduce."))

    if not reductions:
        return "no reductions"

    if any(op.regions or op.opcode not in _OPERATIONS for op in operations):
        return "unsupported operation or region"

    stores = tuple(op for op in operations if op.opcode == "mem.store")

    if len(stores) != 1 or stores[0] is not operations[-1]:
        return "requires one terminal store"

    store = stores[0]

    if set(store.attrs) - {"target", "target_shape"}:
        return "requires a whole arranged output store"

    output = store.operands[1]

    if any(output in op.operands for op in operations[:-1]):
        return "output is also read"

    values = {value.name: value for value in program.inputs}
    values.update((value.name, value) for op in operations for value in op.results)

    if "target_shape" in store.attrs:
        target_shape = store.attrs["target_shape"]

        if not isinstance(target_shape, tuple) or _static_shape(target_shape) != (
            _static_shape(values[output].type.shape)
        ):
            return "store domain must match the arranged output shape"

    total_elements = 0
    group = schedule.get("row_group", {}) if allow_row_vector else {}
    reduction = schedule.get("reduction", {})

    for value in values.values():
        shape = _static_shape(value.type.shape)

        if shape is None or len(shape) > 2:
            return "requires static rank-zero, rank-one, or rank-two values"

        if any(extent & (extent - 1) for extent in shape):
            return "requires power-of-two block dimensions"

        elements = prod(shape)

        if group.get("enabled") and group.get("groups_per_tile", 1) > 1:
            parallel_axis = reduction["parallel_axes"][0]

            if len(shape) == len(reduction["value_shape"]) and shape[
                parallel_axis
            ] == int(reduction["parallel_shape"][0]):
                elements = elements // group["groups_per_tile"]

        if elements > min(max_block_elements, 65536):
            return "block element budget exceeded"

        total_elements += elements

    if total_elements > max_total_elements:
        return "total value element budget exceeded"

    for op in operations:
        if op.opcode == "tensor.view":
            parts = str(op.attrs.get("subscript", "")).strip("()").split(",")

            if op.attrs.get("source") or any(
                part.strip() not in {":", "None"} for part in parts
            ):
                return "only broadcast-axis views are supported"

    for op in reductions:
        shape = values[op.operands[0]].type.shape
        axis = op.attrs.get("axis")

        if normalize_dtype(op.results[0].type.dtype) != "float32":
            return "requires FP32 reduction results"

        if isinstance(axis, bool) or not isinstance(axis, int):
            return "requires an explicit reduction axis"

        if not shape or not -len(shape) <= axis < len(shape):
            return "requires a ranked reduction operand"

    tensors = {tensor.name: tensor for tensor in context.tensors}
    outer_sizes = set()

    for value in program.inputs:
        if value.type.kind != "tensor":
            continue

        tensor = tensors.get(value.name)
        layout = None if tensor is None else tensor.layout

        if layout is None or len(layout.levels) != 1 or tensor.jagged_dim is not None:
            return "requires a single-level dense arranged layout"

        outer = _static_shape(tuple(axis.render() for axis in layout.view_shape))

        if outer is None:
            return "requires a static outer program domain"

        outer_sizes.add(prod(outer))

    if len(outer_sizes) != 1:
        return "input and output program domains differ"

    if output not in tensors or not values[output].type.shape:
        return "requires a ranked arranged output"

    if values[store.operands[0]].type.shape != values[output].type.shape:
        return "store value must match the arranged output shape"

    return None


def _static_shape(shape):
    try:
        dimensions = tuple(int(str(axis)) for axis in shape)
    except (TypeError, ValueError):
        return None

    return dimensions if all(axis > 0 for axis in dimensions) else None
