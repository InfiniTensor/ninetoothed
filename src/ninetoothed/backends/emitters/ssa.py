"""Unified SSA-to-source emitters for backend code generation.

This module is intentionally organized around SSA operations, values, blocks,
and regions.  It does not classify whole kernels into matmul/reduction/etc.
plans before lowering.  Backend-specific code is limited to spelling scalar
expressions, loops, buffers, and launch wrappers.
"""

import json
import re
from dataclasses import replace
from typing import Any, Mapping

from ninetoothed.backends.core import Artifact, Target
from ninetoothed.backends.emitters.analysis import ScalarCarryProjectionAnalysis
from ninetoothed.backends.emitters.analysis import (
    atomic_output_tensors as _atomic_output_tensors,
)
from ninetoothed.backends.emitters.analysis import (
    operation_value_references as _operation_value_references,
)
from ninetoothed.backends.emitters.analysis import (
    program_value_types as _program_value_types,
)
from ninetoothed.backends.emitters.analysis import schedule_int as _schedule_int
from ninetoothed.backends.emitters.analysis import (
    walk_ops as _walk_ops,
)
from ninetoothed.backends.emitters.base import EmitterTarget, ModuleRenderContext
from ninetoothed.backends.emitters.context import EmitContext as _EmitContext
from ninetoothed.backends.emitters.context import TensorInfo as _TensorInfo
from ninetoothed.backends.emitters.context import ValueType as _ValueType
from ninetoothed.backends.emitters.expressions import (
    default_strides as _default_strides,
)
from ninetoothed.backends.emitters.expressions import (
    fold_additive_zero as _fold_additive_zero,
)
from ninetoothed.backends.emitters.expressions import (
    integer_expr as _integer_expr,
)
from ninetoothed.backends.emitters.expressions import (
    is_one_expr as _is_one_expr,
)
from ninetoothed.backends.emitters.expressions import (
    is_zero_expr as _is_zero_expr,
)
from ninetoothed.backends.emitters.expressions import (
    linearized_index as _linearized_index,
)
from ninetoothed.backends.emitters.expressions import (
    normalize_dtype as _normalize_dtype,
)
from ninetoothed.backends.emitters.expressions import (
    product as _product,
)
from ninetoothed.backends.emitters.expressions import (
    replace_index_symbol as _replace_index_symbol,
)
from ninetoothed.backends.emitters.expressions import (
    replace_symbols as _replace_symbols,
)
from ninetoothed.backends.emitters.expressions import (
    rewrite_index_math as _rewrite_index_math,
)
from ninetoothed.backends.emitters.expressions import (
    shape_dim as _shape_dim,
)
from ninetoothed.backends.emitters.expressions import (
    stride_dim as _stride_dim,
)
from ninetoothed.backends.emitters.expressions import (
    symbols_in_text as _symbols_in_text,
)
from ninetoothed.backends.emitters.expressions import (
    valid_symbol as _valid_symbol,
)
from ninetoothed.compiler.effects import is_pointwise_expression
from ninetoothed.errors import LoweringError
from ninetoothed.compiler.passes import (
    Context,
    refresh_program_facts,
)
from ninetoothed.ir import Kernel, TensorSpec, ir_to_dict, ssa
from ninetoothed.targets import _target_context_from_snapshot

_BINARY = {
    "add": "+",
    "and": "&",
    "sub": "-",
    "subtract": "-",
    "mul": "*",
    "multiply": "*",
    "div": "/",
    "truediv": "/",
    "mod": "%",
    "bitwise_and": "&",
    "bitwise_or": "|",
    "bitwise_xor": "^",
    "bitwise_left_shift": "<<",
    "bitwise_right_shift": ">>",
    "or": "|",
    "eq": "==",
    "ne": "!=",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
}

_UNARY = {
    "neg": "-",
    "pos": "+",
    "invert": "~",
}


_Target = EmitterTarget


def emit(kernel: Kernel, target: EmitterTarget) -> Artifact:
    if kernel.ssa is None:
        raise ValueError("Backend emission requires ssa.Program.")

    context = Context(
        backend=target.backend,
        target=_target_context_from_snapshot(kernel.ssa.facts.get("target")),
        compiler_options=kernel.compiler_options,
        kernel_metadata=kernel.metadata,
        tensors=kernel.tensors,
    )
    kernel = replace(kernel, ssa=refresh_program_facts(kernel.ssa, context))
    backend = target.backend
    block = kernel.ssa.blocks[0] if kernel.ssa.blocks else ssa.Block()
    auxiliary_bindings = _auxiliary_pointer_bindings(kernel.tensors)
    shape_params = _shape_params(kernel.tensors, block.operations)
    source, render_context = _render_source(
        kernel,
        target,
        shape_params=shape_params,
    )
    variables, outputs = render_context.variables, render_context.outputs
    metadata = {
        "backend": backend.value,
        "target": dict(kernel.metadata.get("target", {})),
        "kernel_name": kernel.kernel_name,
        "lowering_ir": "ssa.Program",
        "source_route": target.source_route,
        "shape_params": shape_params,
        "variables": variables,
        "outputs": outputs,
        "auxiliary_bindings": auxiliary_bindings,
        "ssa": ir_to_dict(kernel.ssa),
        "kernel_metadata": dict(kernel.metadata),
        "ssa_metadata": dict(kernel.ssa.metadata),
        "ssa_pass_trace": tuple(kernel.ssa.metadata.get("pass_trace", ())),
        "ssa_schedule": dict(kernel.ssa.metadata.get("schedule", {})),
        "ssa_schedule_candidates": tuple(
            kernel.ssa.metadata.get("schedule_candidates", ())
        ),
        "ssa_pipeline_selection": dict(
            kernel.ssa.metadata.get("pipeline_selection", {})
        ),
        "ssa_optimization": dict(kernel.ssa.metadata.get("optimization", {})),
        "tensors": [ir_to_dict(tensor) for tensor in kernel.tensors],
        "launch_grid": (render_context.grid_total,),
        "launch_block": _launch_block(kernel),
        "program_mode": {
            "block": render_context.block_program,
            "cooperative_reduction": render_context.cooperative_reduction_program,
            "scalar": render_context.scalar_program,
            "vector": render_context.vector_program,
        },
        "vector_numel_limit": target.max_vector_numel,
    }

    metadata.update(dict(render_context.scheduled_metadata))

    return Artifact(
        backend=backend,
        kernel_name=kernel.kernel_name,
        language=target.language,
        sources={
            f"{kernel.kernel_name}.{target.suffix}": source,
            f"{kernel.kernel_name}.{backend.value}.json": json.dumps(
                ir_to_dict(metadata), indent=2
            ),
        },
        entrypoint=target.entrypoint(kernel.kernel_name),
        metadata=metadata,
    )


def _row_reduction_schedule(
    program: ssa.Program,
    target: _Target,
) -> Mapping[str, Any] | None:
    schedule = program.metadata.get("schedule", {})

    if not isinstance(schedule, Mapping):
        return None

    # A proved block plan owns its coordinates; row-vector lowering is an alternative.
    if target.vector_value_semantics and schedule.get("block_reductions", {}).get(
        "enabled"
    ):
        return None

    reduction = schedule.get("reduction", {})

    if not isinstance(reduction, Mapping):
        return None

    if reduction.get("mode") == "scalar-fallback" and not reduction.get(
        "emittable", True
    ):
        raise ValueError(
            "Reduction outputs with different domains require separate kernels."
        )

    if reduction.get("mode") != "row-vector":
        return None

    extent = _static_integer(reduction.get("extent"))
    limit = target.max_vector_numel

    if limit is not None and extent is not None and extent > limit:
        block = 1 << (extent - 1).bit_length()
        raise ValueError(
            f"Row-vector reduction for {target.backend.value} extent {extent} "
            f"requires BLOCK={block}, exceeding the backend tensor numel "
            f"limit {limit}; hierarchical reduction is not implemented."
        )
    return reduction


def _static_integer(value) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _reduction_program_domain(
    schedule, target, reduction_coordinate, *, group=None, program_index=None
):
    axes = tuple(str(axis) for axis in schedule.get("value_shape", ()))
    reduction_axis = int(schedule["axis"])
    parallel_shape = tuple(str(axis) for axis in schedule.get("parallel_shape", ()))
    parallel_total = _product(parallel_shape)
    program_index = target.program_id(0) if program_index is None else program_index
    grouped = bool(group)
    groups = group.get("groups_per_tile", 1) if grouped else 1
    parallel_index = (
        "nt_group_row"
        if grouped
        else "0"
        if _is_one_expr(parallel_total)
        else _target_index_expr(target, f"({program_index}) % ({parallel_total})")
    )

    if groups > 1:
        parallel_index = (
            f"(({program_index}) % {groups}) * {group['rows']} + nt_group_row"
        )

    coordinates = []
    parallel_dim = 0

    for dim in range(len(axes)):
        if dim == reduction_axis:
            coordinates.append(reduction_coordinate)
            continue

        coordinates.append(
            _axis_offset_expr(parallel_shape, parallel_dim, parallel_index, target)
        )
        parallel_dim += 1

    coordinates = tuple(coordinates)
    outer_shape = tuple(str(axis) for axis in schedule.get("program_shape", ()))
    outer_index = (
        program_index
        if grouped
        else "0"
        if not outer_shape
        else program_index
        if _is_one_expr(parallel_total)
        else _target_index_expr(target, f"floor(({program_index})/({parallel_total}))")
    )

    if groups > 1:
        outer_index = _target_index_expr(target, f"floor(({program_index}) / {groups})")

    return (
        axes,
        _target_index_expr(target, str(schedule["extent"])),
        _target_index_expr(
            target,
            f"({_product(outer_shape)}) * {groups}"
            if groups > 1
            else _product(outer_shape if grouped else (*outer_shape, *parallel_shape)),
        ),
        outer_index,
        _linearized_index(coordinates, axes),
        coordinates,
    )


def _cooperative_program_supported(operations, schedule, value_types):
    value_shape = tuple(str(dim) for dim in schedule.get("value_shape", ()))
    result_shape = tuple(str(dim) for dim in schedule.get("result_shape", ()))

    if not value_shape:
        return False

    for operation in operations:
        if not _is_top_level_effect(operation):
            continue

        if operation.opcode != "mem.store" or not operation.operands:
            return False

        value_axes = _value_type_axes(value_types.get(operation.operands[0]))

        if value_axes not in {value_shape, result_shape}:
            return False
    return True


def _render_source(
    kernel: Kernel,
    target: _Target,
    *,
    shape_params: tuple[str, ...],
) -> tuple[str, ModuleRenderContext]:
    program = kernel.ssa
    assert program is not None
    reduction_schedule = _row_reduction_schedule(program, target)
    row_group = program.metadata.get("schedule", {}).get("row_group", {})
    group_mapping = row_group.get("mapping") if row_group.get("enabled") else None
    block = program.blocks[0] if program.blocks else ssa.Block()
    tensor_infos = {tensor.name: _tensor_info(tensor) for tensor in kernel.tensors}
    auxiliary_bindings = _auxiliary_pointer_bindings(kernel.tensors)
    tensor_infos.update(
        {
            binding["name"]: _TensorInfo(
                ndim=1,
                shape=(str(binding.get("storage_extent", "n")),),
                dtype=str(binding["dtype"]),
                name=str(binding["name"]),
            )
            for binding in auxiliary_bindings
        }
    )
    walked_ops = tuple(_walk_ops(block.operations))
    operations = {result.name: op for op in walked_ops for result in op.results}
    value_types = _program_value_types(program)
    stores = tuple(
        op for op in walked_ops if op.opcode == "mem.store" and len(op.operands) == 2
    )
    atomic_outputs = _atomic_output_tensors(walked_ops, operations)
    outputs = tuple(
        dict.fromkeys((*[store.operands[1] for store in stores], *atomic_outputs))
    ) or tuple(value.name for value in program.outputs)
    public_variables = tuple(
        tensor.name
        for tensor in kernel.tensors
        if tensor.name not in outputs and not tensor.constexpr
    )
    variables = public_variables + tuple(
        binding["name"] for binding in auxiliary_bindings
    )
    parameter_names = frozenset((*variables, *outputs, *shape_params))

    if "index" in parameter_names:
        index_name = "__nt_index"
        suffix = 0

        while index_name in parameter_names:
            suffix += 1
            index_name = f"__nt_index_{suffix}"

        target = replace(target, index_name=index_name)

    output = (
        outputs[0]
        if outputs
        else (kernel.tensors[-1].name if kernel.tensors else "out")
    )
    output_info = tensor_infos.get(output)
    outer_axes = _tensor_axes(output_info, fallback=("n",))
    primary_store = next(
        (store for store in stores if store.operands[1] == output), None
    )
    store_value_axes = _store_value_axes(primary_store, value_types)
    primary_atomic = None

    if store_value_axes is None:
        primary_atomic = next(
            (
                operation
                for operation in walked_ops
                if operation.opcode == "mem.atomic_add" and operation.operands
            ),
            None,
        )

        if primary_atomic is not None:
            store_value_axes = _value_type_axes(
                value_types.get(primary_atomic.operands[-1])
            )

    if store_value_axes is None:
        value_axes = (
            _operation_domain_axes(walked_ops, value_types)
            or _value_type_axes(value_types.get(output))
            or tuple(
                str(dim)
                for dim in (output_info.attrs or {}).get("application_shape", ())
            )
        )
    else:
        value_axes = store_value_axes

    if target.vector_value_semantics and reduction_schedule is not None:
        value_axes = tuple(
            str(axis) for axis in reduction_schedule.get("value_shape", ())
        )

    output_attrs = output_info.attrs or {} if output_info is not None else {}

    split_outer_inner = bool(
        value_axes
        and output_info is not None
        and output_attrs.get("application_shape")
        and output_attrs.get("dtype_shapes")
    )

    has_dot = any(op.opcode in {"linalg.dot", "linalg.matmul"} for op in walked_ops)
    vector_block_program = bool(
        target.vector_value_semantics
        and split_outer_inner
        and (
            (len(value_axes) == 2 and has_dot)
            or (
                program.metadata.get("schedule", {})
                .get("block_reductions", {})
                .get("enabled", False)
                and 1 <= len(value_axes) <= 2
            )
            or group_mapping == "block-vector"
        )
    )
    vector_scalar_program = bool(
        target.vector_value_semantics and primary_atomic is not None and not value_axes
    )
    cooperative_reduction_program = bool(
        reduction_schedule is not None
        and target.supports_cooperative_reduction(program.metadata.get("schedule", {}))
        and _cooperative_program_supported(
            block.operations, reduction_schedule, value_types
        )
    )
    vector_reduction_program = bool(
        target.vector_value_semantics
        and reduction_schedule is not None
        and not vector_block_program
        and not cooperative_reduction_program
    )
    reduction_rows_per_program = 1
    reduction_rows_dynamic = False

    if vector_reduction_program and parameter_names.isdisjoint(
        {"nt_reduction_rows", "nt_reduction_row_mask"}
    ):
        reduction_rows_per_program = target.reduction_rows_per_program(
            kernel, reduction_schedule
        )

        if reduction_rows_per_program <= 1:
            reduction_rows_dynamic = target.reduction_rows_dynamic(
                kernel, reduction_schedule
            )

    native_block_program = bool(
        target.can_emit_native_matmul(kernel)
        and split_outer_inner
        and len(value_axes) == 2
        and has_dot
        and program.metadata.get("optimization", {}).get("preserve_linalg")
    )

    if vector_scalar_program:
        axes = outer_axes
        total = _target_index_expr(target, _product(outer_axes))
        grid_total = total
        outer_index_expr = target.program_id(0)
        inner_index_expr = target.program_id(0)
    elif vector_block_program:
        axes = value_axes
        total = _target_index_expr(target, _product(value_axes))
        grid_total = _target_index_expr(target, _product(outer_axes))
        outer_index_expr = target.program_id(0)
        inner_index_expr = "0"

        if group_mapping == "block-vector" and row_group.get("groups_per_tile", 1) > 1:
            groups = row_group["groups_per_tile"]
            grid_total = _target_index_expr(
                target, f"({_product(outer_axes)}) * {groups}"
            )
            outer_index_expr = _target_index_expr(
                target, f"floor(({target.program_id(0)}) / {groups})"
            )
    elif vector_reduction_program or cooperative_reduction_program:
        # Batched lanes decode the same logical program indices as single-row CTAs.
        (
            axes,
            total,
            grid_total,
            outer_index_expr,
            inner_index_expr,
            coordinate_exprs,
        ) = _reduction_program_domain(
            reduction_schedule,
            target,
            "offsets" if vector_reduction_program else "0",
            group=row_group if group_mapping == "cooperative-loop" else None,
            program_index=(
                "nt_reduction_rows"
                if reduction_rows_per_program > 1 or reduction_rows_dynamic
                else None
            ),
        )

        if reduction_rows_per_program > 1:
            grid_total = (
                f"(({grid_total}) + {reduction_rows_per_program - 1})"
                f" // {reduction_rows_per_program}"
            )
        # Dynamic row counts keep the logical grid total here; the Triton
        # launcher divides it by the constexpr row count at launch time.
    elif group_mapping == "scalar-tile":
        axes = value_axes
        groups = row_group.get("groups_per_tile", 1)
        physical_axes = list(axes)
        parallel_axis = int(reduction_schedule["parallel_axes"][0])
        physical_axes[parallel_axis] = str(row_group["rows"])
        total = _target_index_expr(target, _product(physical_axes))
        grid_total = _target_index_expr(target, f"({_product(outer_axes)}) * {groups}")
        outer_index_expr = _target_index_expr(
            target, f"floor(({target.program_id(0)}) / {groups})"
        )
        coords = list(
            _coords_from_linear(target.index_name, tuple(physical_axes), target)
        )
        coords[parallel_axis] = (
            f"({coords[parallel_axis]}) + (({target.program_id(0)}) % {groups}) * {row_group['rows']}"
        )
        inner_index_expr = _linearized_index(tuple(coords), axes)
    elif native_block_program:
        axes = value_axes
        total = _target_index_expr(target, _product(value_axes))
        tile_m, tile_n = target.native_matmul_tile_shape(kernel, value_axes)
        tile_rows = f"(({value_axes[0]}) + {tile_m - 1}) / {tile_m}"
        tile_cols = f"(({value_axes[1]}) + {tile_n - 1}) / {tile_n}"
        grid_total = _target_index_expr(
            target, f"({_product(outer_axes)}) * ({tile_rows}) * ({tile_cols})"
        )
        outer_index_expr = "nt_outer_index"
        inner_index_expr = f"(nt_matrix_row) * ({value_axes[1]}) + nt_matrix_col"
    elif split_outer_inner:
        axes = value_axes
        inner_total = _product(value_axes)
        total = _target_index_expr(
            target, f"({_product(outer_axes)}) * ({inner_total})"
        )
        grid_total = total
        outer_index_expr = _target_index_expr(
            target, f"floor(({target.index_name})/({inner_total}))"
        )
        inner_index_expr = _target_index_expr(
            target, f"({target.index_name} % ({inner_total}))"
        )
    else:
        axes = outer_axes
        total = _target_index_expr(target, _product(axes))
        grid_total = total
        outer_index_expr = target.index_name
        inner_index_expr = target.index_name

    body = _render_body(
        kernel,
        target,
        block.operations,
        operations,
        value_types,
        tensor_infos,
        outputs,
        axes,
        total,
        outer_index_expr,
        inner_index_expr,
        parameter_names=parameter_names,
        block_program=vector_block_program,
        native_block_program=native_block_program,
        vector_program=vector_reduction_program,
        batched_reduction=(
            reduction_rows_per_program > 1 or reduction_rows_dynamic
        ),
        coordinate_exprs=(
            coordinate_exprs
            if vector_reduction_program or cooperative_reduction_program
            else ()
        ),
        reduction_schedule=(
            reduction_schedule
            if vector_reduction_program or cooperative_reduction_program
            else None
        ),
        cooperative_reduction_program=cooperative_reduction_program,
    )
    body = _with_contiguous_1d_fast_path(
        kernel,
        target,
        body,
        operations,
        value_types,
        tensor_infos,
        outputs,
        axes,
        total,
        outer_index_expr,
        inner_index_expr,
        parameter_names=parameter_names,
        block_program=vector_block_program,
        native_block_program=native_block_program,
        vector_program=vector_reduction_program,
        cooperative_reduction_program=cooperative_reduction_program,
    )

    context = ModuleRenderContext(
        kernel=kernel,
        variables=variables,
        outputs=outputs,
        shape_params=shape_params,
        total=total,
        body=body,
        tensors=tensor_infos,
        value_types=value_types,
        operations=operations,
        stores=stores,
        outer_axes=outer_axes,
        grid_total=grid_total,
        axes=axes,
        vector_program=vector_reduction_program,
        block_program=(
            vector_block_program
            if target.vector_value_semantics
            else native_block_program
        ),
        scalar_program=vector_scalar_program,
        cooperative_reduction_program=cooperative_reduction_program,
        reduction_rows_per_program=reduction_rows_per_program,
        reduction_rows_dynamic=reduction_rows_dynamic,
    )
    context = target.schedule_context(context)

    return target.render_module(context), context


def _launch_block(kernel: Kernel) -> tuple[str, ...]:
    if kernel.ssa is None:
        return ()

    target_backend = kernel.ssa.metadata.get("target_backend")
    warps = kernel.compiler_options.get("num_warps")
    fallback = (
        32 * warps if target_backend == "triton" and isinstance(warps, int) else 256
    )
    threads = _schedule_int(kernel, "threads", fallback)

    return (str(threads),)


def _with_contiguous_1d_fast_path(
    kernel: Kernel,
    target: _Target,
    generic_body: str,
    operations: Mapping[str, ssa.Operation],
    value_types: Mapping[str, ssa.Type],
    tensor_infos: Mapping[str, _TensorInfo],
    outputs: tuple[str, ...],
    axes: tuple[str, ...],
    total: str,
    outer_index_expr: str,
    inner_index_expr: str,
    *,
    parameter_names: frozenset[str],
    block_program: bool,
    native_block_program: bool,
    vector_program: bool,
    cooperative_reduction_program: bool,
) -> str:
    logical_infos = tuple(tensor_infos[tensor.name] for tensor in kernel.tensors)

    if vector_program or cooperative_reduction_program:
        return generic_body

    if not logical_infos or any(
        info.ndim != 1
        or info.attrs is None
        or info.attrs.get("jagged_offsets_param")
        or len(info.source_strides) != 1
        for info in logical_infos
    ):
        return generic_body

    stride_params = tuple(
        info.source_strides[0]
        for info in logical_infos
        if not _is_one_expr(info.source_strides[0])
    )

    if not stride_params:
        return generic_body

    contiguous_infos = dict(tensor_infos)

    for info in logical_infos:
        attrs = dict(info.attrs or {})
        replacements = {stride: "1" for stride in info.source_strides}
        attrs["source_strides"] = ("1",)

        if attrs.get("view_linear_offset"):
            attrs["view_linear_offset"] = _simplify_unit_stride_expr(
                _replace_symbols(str(attrs["view_linear_offset"]), replacements)
            )

        attrs["access_templates"] = tuple(
            dict(template)
            | {
                "linear_offset": _replace_symbols(
                    str(template.get("linear_offset", "")), replacements
                )
            }
            for template in attrs.get("access_templates", ())
        )
        contiguous_infos[info.name] = replace(
            info,
            source_strides=("1",),
            view_linear_offset=(
                _simplify_unit_stride_expr(
                    _replace_symbols(info.view_linear_offset, replacements)
                )
                if info.view_linear_offset
                else None
            ),
            attrs=attrs,
        )

    contiguous_body = _render_body(
        kernel,
        target,
        kernel.ssa.blocks[0].operations if kernel.ssa is not None else (),
        operations,
        value_types,
        contiguous_infos,
        outputs,
        axes,
        total,
        outer_index_expr,
        inner_index_expr,
        parameter_names=parameter_names,
        block_program=block_program,
        native_block_program=native_block_program,
        layout_contiguous=True,
        vector_program=vector_program,
    )
    predicate = (
        " && ".join(f"({stride} == 1)" for stride in stride_params)
        if target.c_style_syntax
        else _left_associative_boolean_chain(
            tuple(f"({stride} == 1)" for stride in stride_params),
            operator="and",
        )
    )

    if target.c_style_syntax:
        return (
            f"if ({predicate}) {{\n"
            f"{_indent_block(contiguous_body, '    ')}\n"
            "} else {\n"
            f"{_indent_block(generic_body, '    ')}\n"
            "}"
        )
    return (
        f"if {predicate}:\n"
        f"{_indent_block(contiguous_body, '    ')}\n"
        "else:\n"
        f"{_indent_block(generic_body, '    ')}"
    )


def _left_associative_boolean_chain(
    predicates: tuple[str, ...],
    *,
    operator: str,
) -> str:
    if not predicates:
        return "True"

    expression = predicates[0]

    for predicate in predicates[1:]:
        expression = f"({expression} {operator} {predicate})"
    return expression


def _simplify_unit_stride_expr(expr: str) -> str:
    return re.sub(
        r"\(?\s*index\s*\)?\s*\*\s*\(?\s*1\s*\)?",
        "index",
        expr,
    )


def _render_body(
    kernel: Kernel,
    target: _Target,
    operations: tuple[ssa.Operation, ...],
    op_by_result: Mapping[str, ssa.Operation],
    value_types: Mapping[str, ssa.Type],
    tensor_infos: Mapping[str, _TensorInfo],
    outputs: tuple[str, ...],
    axes: tuple[str, ...],
    total: str,
    outer_index_expr: str,
    inner_index_expr: str,
    *,
    parameter_names: frozenset[str] = frozenset(),
    block_program: bool = False,
    native_block_program: bool = False,
    layout_contiguous: bool = False,
    vector_program: bool = False,
    batched_reduction: bool = False,
    coordinate_exprs: tuple[str, ...] = (),
    reduction_schedule: Mapping[str, Any] | None = None,
    cooperative_reduction_program: bool = False,
) -> str:
    output = outputs[0] if outputs else "out"
    lines: list[str] = []
    enable_index_cse = (
        not cooperative_reduction_program
        and outer_index_expr != inner_index_expr
    )

    if block_program:
        coordinate_exprs = target.block_coords(axes)
        group = kernel.ssa.metadata.get("schedule", {}).get("row_group", {})

        if group.get("enabled") and group.get("groups_per_tile", 1) > 1:
            parallel_axis = int(
                kernel.ssa.metadata["schedule"]["reduction"]["parallel_axes"][0]
            )
            physical_axes = list(axes)
            physical_axes[parallel_axis] = str(group["rows"])
            coords = list(target.block_coords(tuple(physical_axes)))
            coords[parallel_axis] = (
                f"({coords[parallel_axis]}) + (({target.program_id(0)}) % {group['groups_per_tile']}) * {group['rows']}"
            )
            coordinate_exprs = tuple(coords)

        inner_index_expr = _linearized_index(coordinate_exprs, axes)
    elif native_block_program:
        # Inactive lanes still stage collective matrix operands. Decoding
        # row*N+column would wrap column>=N into the next row on tail CTAs.
        # Preserve the target's rectangular coordinates even outside bounds.
        index_type = ssa.Type(kind="index", dtype="index")
        native_coordinates = target.native_block_coords(axes)
        coordinate_exprs = tuple(f"nt_i{dim}" for dim in range(len(axes)))
        lines.extend(
            target.local_decl(index_type, name, expression)
            for name, expression in zip(coordinate_exprs, native_coordinates)
        )
    elif enable_index_cse:
        index_type = ssa.Type(kind="index", dtype="index")

        if outer_index_expr not in {target.index_name, "nt_outer_index"}:
            lines.append(
                target.local_decl(index_type, "nt_outer_index", outer_index_expr)
            )
            outer_index_expr = "nt_outer_index"

        if inner_index_expr != target.index_name:
            lines.append(
                target.local_decl(index_type, "nt_inner_index", inner_index_expr)
            )
            inner_index_expr = "nt_inner_index"

        if not (vector_program and coordinate_exprs):
            coord_names: list[str] = []
            flat_tail = all(_is_one_expr(axis) for axis in axes[:-1])

            for dim in range(len(axes)):
                name = f"nt_i{dim}"
                expression = (
                    # ``inner_index_expr`` is bounded by the product of the
                    # tile axes, so a leading axis of extent one has the single
                    # coordinate zero.  Decoding it as ``inner // rest`` emits a
                    # division that is statically zero and keeps the address
                    # round trip alive.
                    "0"
                    if dim == 0 and _is_one_expr(axes[dim])
                    else (
                        # Every leading axis is a unit extent, so the tile is a
                        # flat run along the trailing axis and the linear index
                        # already *is* that coordinate (``inner % T`` for
                        # ``inner < T``).
                        inner_index_expr
                        if flat_tail and dim == len(axes) - 1
                        else _axis_offset_expr(axes, dim, inner_index_expr, target)
                    )
                )

                if _is_zero_expr(expression):
                    coord_names.append("0")
                    continue

                lines.append(target.local_decl(index_type, name, expression))
                coord_names.append(name)

            coordinate_exprs = tuple(coord_names)
        # A vector reduction program already receives its tile coordinates
        # (row, offsets) from ``_reduction_program_domain``.  Re-deriving them
        # from the linear index adds a runtime division and remainder to every
        # address and mask, which is measurable for narrow rows.

    ctx = _EmitContext(
        target=target,
        kernel=kernel,
        program=kernel.ssa,  # type: ignore[arg-type]
        operations=op_by_result,
        value_types=value_types,
        lines=lines,
        memo={},
        tensor_infos=tensor_infos,
        output=output,
        output_axes=axes,
        index_expr=inner_index_expr,
        outer_index_expr=outer_index_expr,
        inner_index_expr=inner_index_expr,
        mask_expr=(
            "nt_matrix_active"
            if native_block_program
            else "mask"
            if target.vector_value_semantics and not block_program
            else None
        ),
        row_expr=coordinate_exprs[0]
        if len(coordinate_exprs) >= 1
        else _axis_offset_expr(axes, 0, inner_index_expr, target)
        if len(axes) >= 2
        else None,
        col_expr=coordinate_exprs[1]
        if len(coordinate_exprs) >= 2
        else _axis_offset_expr(axes, 1, inner_index_expr, target)
        if len(axes) >= 2
        else None,
        coordinate_exprs=coordinate_exprs,
        bindings={},
        type_values={},
        type_initials={
            attr["block_arg"]: attr["initial"]
            for op in {id(op): op for op in op_by_result.values()}.values()
            if op.opcode == "scf.for"
            for attr in op.attrs.get("iter_args", ())
        },
        temp_counter=[0],
        materialized={},
        parameter_names=parameter_names,
        indent="",
        block_program=block_program,
        native_block_program=native_block_program,
        layout_contiguous=layout_contiguous,
        vector_program=vector_program,
        batched_reduction=batched_reduction,
        reduction_lane="offsets" if reduction_schedule is not None else None,
        cooperative_reduction_program=cooperative_reduction_program,
        scheduled_reductions=frozenset(
            str(result) for result in (reduction_schedule or {}).get("reductions", ())
        ),
        reduction_schedule=reduction_schedule,
    )

    _prepare_scalar_carry_analysis(operations, ctx)

    if vector_program and reduction_schedule is not None:
        # A scheduled row reduction belongs to the outer vector program. Emit it
        # before entering an SCF loop so a lazy use inside the loop cannot
        # rebuild the reduction from the loop's scalar extraction coordinates.
        for result in reduction_schedule.get("reductions", ()):
            _emit_value(str(result), ctx)

    if cooperative_reduction_program:
        _emit_cooperative_reduction_program(operations, ctx)

        if not ctx.lines:
            ctx.lines.append("/* no-op */")
        return "\n".join(ctx.lines)

    for op in operations:
        if _is_top_level_effect(op):
            _emit_operation(op, ctx)

    if not ctx.lines:
        ctx.lines.append("pass" if not target.c_style_syntax else "/* no-op */")
    return "\n".join(ctx.lines)


def _emit_cooperative_reduction_program(
    operations: tuple[ssa.Operation, ...], ctx: _EmitContext
) -> None:
    schedule = dict(ctx.reduction_schedule or {})
    value_shape = tuple(str(dim) for dim in schedule.get("value_shape", ()))
    result_shape = tuple(str(dim) for dim in schedule.get("result_shape", ()))
    axis = int(schedule["axis"]) if "axis" in schedule else None

    if axis is None or not value_shape:
        raise ValueError("Cooperative reduction requires a row-vector domain.")

    for result in schedule.get("reductions", ()):
        _emit_value(str(result), ctx)

    for operation in operations:
        if not _is_top_level_effect(operation):
            continue

        if operation.opcode != "mem.store":
            raise ValueError(
                "Cooperative reduction only supports SSA programs whose "
                "top-level effects are stores."
            )

        value_axes = _store_value_axes(operation, ctx.value_types)

        if value_axes is None:
            value_axes = _value_axes(operation.operands[0], ctx)

        if value_axes == value_shape:
            _emit_cooperative_full_store(operation, value_shape, axis, ctx)
        elif len(value_axes) == len(value_shape) and value_axes[axis] == "1":
            _emit_cooperative_full_store(operation, value_axes, axis, ctx)
        elif value_axes == result_shape:
            _emit_cooperative_scalar_store(operation, result_shape, axis, ctx)
        else:
            raise ValueError(
                "Cooperative reduction store domain must match either the "
                "reduction input or result domain."
            )


def _emit_cooperative_full_store(
    operation: ssa.Operation,
    value_shape: tuple[str, ...],
    axis: int,
    ctx: _EmitContext,
) -> None:
    lane = _fresh_temp(ctx, "nt_lane")
    coordinates = list(ctx.coordinate_exprs)
    coordinates[axis] = lane
    coordinates = tuple(coordinates)
    linear = _target_index_expr(ctx.target, _linearized_index(coordinates, value_shape))
    body_lines: list[str] = []
    body = ctx.child(
        lines=body_lines,
        memo=dict(ctx.memo),
        coordinate_exprs=coordinates,
        index_expr=linear,
        inner_index_expr=linear,
        row_expr=coordinates[0] if coordinates else None,
        col_expr=coordinates[1] if len(coordinates) > 1 else None,
        local_suffix=_nested_local_suffix(ctx, lane),
    )
    _emit_operation(operation, body)
    ctx.lines.append(
        ctx.target.loop_header(
            lane,
            ctx.target.thread_id(),
            value_shape[axis],
            ctx.target.thread_count(),
        )
    )
    ctx.lines.extend(_indent_lines(body_lines, ctx.target))

    if ctx.target.c_style_syntax:
        ctx.lines.append("}")


def _emit_cooperative_scalar_store(
    operation: ssa.Operation,
    result_shape: tuple[str, ...],
    axis: int,
    ctx: _EmitContext,
) -> None:
    coordinates = tuple(
        coordinate for dim, coordinate in enumerate(ctx.coordinate_exprs) if dim != axis
    )
    linear = (
        "0"
        if not coordinates
        else _target_index_expr(
            ctx.target, _linearized_index(coordinates, result_shape)
        )
    )
    body_lines: list[str] = []
    body = ctx.child(
        lines=body_lines,
        memo=dict(ctx.memo),
        index_expr=linear,
        inner_index_expr=linear,
        local_suffix=_nested_local_suffix(ctx, "reduced_store"),
    )
    _emit_operation(operation, body)
    ctx.lines.append(_if_header(f"{ctx.target.thread_id()} == 0", ctx.target))
    ctx.lines.extend(_indent_lines(body_lines, ctx.target))

    if ctx.target.c_style_syntax:
        ctx.lines.append("}")


def _is_top_level_effect(op: ssa.Operation) -> bool:
    """Return whether an operation must be emitted without a value user.

    Pure SSA producers are demand-driven: the backend emits them when a store,
    loop, if, or other effect recursively asks for the value.  This keeps the
    source generator operator-agnostic while avoiding dead top-level temporaries.
    """
    if op.opcode in {"mem.store", "mem.atomic_add"}:
        return True

    if op.opcode in {"scf.for", "scf.if"}:
        return not op.results or any(
            _is_top_level_effect(inner)
            for region in op.regions
            for inner in region.operations
        )
    return False


def _local_symbol(name: str, ctx: _EmitContext) -> str:
    base = ctx.target.symbol(name)

    if not name.startswith("%") or not ctx.local_suffix:
        return base
    return f"{base}{ctx.local_suffix}"


def _nested_local_suffix(ctx: _EmitContext, label: str) -> str:
    clean = re.sub(r"\W+", "_", label).strip("_") or "region"
    suffix = f"_{clean}_body"

    return f"{ctx.local_suffix}{suffix}" if ctx.local_suffix else suffix


def _coords_use_reduction_lane(coords: tuple[str, ...], ctx: _EmitContext) -> bool:
    return (
        ctx.vector_program
        and ctx.reduction_lane is not None
        and any(ctx.reduction_lane in _expression_symbols(coord) for coord in coords)
    )


def _expression_symbols(expression: str) -> set[str]:
    return set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expression))


def _strip_outer_parens(expression: str) -> str:
    expression = expression.strip()

    while expression.startswith("(") and expression.endswith(")"):
        depth = 0

        for position, char in enumerate(expression):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0 and position != len(expression) - 1:
                    return expression

        expression = expression[1:-1].strip()

    return expression


def _split_conjunction(expression: str) -> list[str]:
    """Split a conjunction at top-level ``&`` operators."""
    parts, depth, start = [], 0, 0

    for position, char in enumerate(expression):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "&" and depth == 0:
            parts.append(expression[start:position])
            start = position + 1

    parts.append(expression[start:])
    return parts


_CONSTANT_COMPARISON = re.compile(
    r"^\(?\s*\(?\s*(-?\d+)\s*\)?\s*(<=|>=|<|>|==|!=)"
    r"\s*\(?\s*(-?\d+)\s*\)?\s*\)?$"
)


def _constant_true(condition: str) -> bool:
    match = _CONSTANT_COMPARISON.fullmatch(condition.strip())

    if match is None:
        return False

    left, operator, right = match.groups()
    left, right = int(left), int(right)
    return {
        "<": left < right,
        "<=": left <= right,
        ">": left > right,
        ">=": left >= right,
        "==": left == right,
        "!=": left != right,
    }[operator]


_NONNEGATIVE_SYMBOL = re.compile(
    r"^(?:offsets|index|nt_i\d+|nt_outer_index|nt_inner_index|nt_reduction_rows"
    r"|nt_matrix_row|nt_matrix_col|\d+"
    r"|[A-Za-z_]\w*(?:_size_\d+|_stride_\d+|_size_\d+_\w*)|BLOCK)$"
)
_NONNEGATIVE_OPERATORS = re.compile(
    r"[+*/%().,\s]|\b\d+\b|\b[A-Za-z_]\w*\b"
)
_NONNEGATIVE_CHECK = re.compile(r"^\(+\s*(.+?)\s*\)+\s*>=\s*0$")


def _nonnegative_check_true(condition: str) -> bool:
    match = _NONNEGATIVE_CHECK.fullmatch(condition.strip())

    return match is not None and _expression_is_nonnegative(
        _strip_outer_parens(match.group(1))
    )


def _expression_is_nonnegative(expression: str) -> bool:
    """Whether an address expression is provably nonnegative.

    Bounds checks add ``(index) >= 0`` for every coordinate.  Program ids,
    vector offsets, shape/stride symbols and the arithmetic used to rebuild
    coordinates from a linear index are all nonnegative.  Rejecting any
    subtraction keeps this conservative: an unproven expression simply keeps
    its check.
    """
    expression = expression.strip()

    if "-" in expression or "**" in expression:
        return False
    if _NONNEGATIVE_OPERATORS.sub("", expression):
        return False

    for symbol in re.findall(r"[A-Za-z_]\w*|\d+", expression):
        if symbol.isdigit():
            continue
        if symbol in {"tl", "program_id"}:
            continue
        if _NONNEGATIVE_SYMBOL.fullmatch(symbol):
            continue
        return False

    return True


def _simplify_mask(expression: str) -> str:
    """Flatten, deduplicate and constant-fold a boolean mask expression.

    Bounds masks are assembled from several independent checks (the program
    mask, the view mask and one or two checks per coordinate).  The same check
    is often contributed by more than one input tensor, and expanding a tile
    repeats it again.  Because ``&`` is associative, idempotent and has no
    side effects, flattening nested conjunctions and removing duplicate and
    constant-true conjuncts is always safe.  It removes most of the integer
    division from the address masks of tiled kernels without changing which
    elements are enabled.
    """
    conditions: list[str] = []
    pending = [expression]

    while pending:
        for part in _split_conjunction(pending.pop()):
            part = _strip_outer_parens(part)
            part = _fold_additive_zero(part)

            if len(_split_conjunction(part)) > 1:
                pending.append(part)
            elif (
                part not in {"True", ""}
                and not _constant_true(part)
                and not _nonnegative_check_true(part)
            ):
                conditions.append(part)

    unique = list(dict.fromkeys(conditions))

    if not unique:
        return "True"
    if len(unique) == 1:
        return unique[0]

    normalized = [_strip_redundant_parens(condition) for condition in unique]
    canonical = list(dict.fromkeys(normalized))

    if len(canonical) == 1:
        return canonical[0]
    return " & ".join(f"({condition})" for condition in canonical)


def _mask_for_coords(coords: tuple[str, ...], ctx: _EmitContext) -> str | None:
    if not ctx.vector_program:
        return ctx.mask_expr

    uses_reduction_lane = _coords_use_reduction_lane(coords, ctx)

    if ctx.batched_reduction and not uses_reduction_lane:
        return "nt_reduction_row_mask"

    return ctx.mask_expr if uses_reduction_lane else None


def _mask_for_axes(axes: tuple[str, ...], ctx: _EmitContext) -> str | None:
    return _mask_for_coords(_current_coords(axes, ctx), ctx)


def _emit_operation(op: ssa.Operation, ctx: _EmitContext) -> None:
    if op.opcode == "scf.yield":
        return

    if op.opcode == "mem.store":
        value_name = op.operands[0]
        value = _emit_value(value_name, ctx)
        tensor = op.operands[1]
        view_index = _store_index(op, ctx)
        info = ctx.tensor_infos.get(tensor)

        if op.attrs.get("source"):
            rendered = tuple(
                _emit_index_value(str(index), ctx)
                for index in op.attrs.get("indices", ())
            )
            source_axes = _source_axes(info, fallback=())
            remaining = max(0, len(source_axes) - len(rendered))

            if remaining:
                value_axes = _value_axes(value_name, ctx)
                implicit = _current_coords(value_axes, ctx)

                if len(implicit) < remaining:
                    implicit = _coords_from_linear(
                        ctx.inner_index_expr, source_axes[-remaining:], ctx.target
                    )

                rendered = (*rendered, *implicit[-remaining:])

            store_index = _target_index_expr(
                ctx.target, _source_linear_index(info, rendered)
            )
        else:
            target_level = int(
                op.attrs.get("target_dtype_level", _dtype_level(tensor, ctx))
            )
            base_level = int(
                op.attrs.get("base_dtype_level", _dtype_level(tensor, ctx))
            )
            extract_indices: tuple[str, ...] = ()

            if target_level > base_level:
                target_axes = tuple(
                    str(dim) for dim in op.attrs.get("target_shape", ())
                )
                rendered = tuple(
                    _emit_store_index_value(str(index), target_axes, ctx)
                    for index in op.attrs.get("indices", ())
                )
                extract_indices = rendered
                view_index = ctx.inner_index_expr

            store_index = _target_index_expr(
                ctx.target,
                _source_index_for_value(
                    info,
                    view_index,
                    ctx,
                    level=target_level,
                    extract_indices=extract_indices,
                ),
            )

        store_index = _materialize_index_expr(store_index, ctx)
        indexed_store = bool(op.attrs.get("indices"))

        if op.attrs.get("source"):
            mask = _source_bounds_mask(
                info,
                rendered,
                base_mask=_mask_for_coords(rendered, ctx),
            )
        else:
            base_mask = (
                None
                if indexed_store or extract_indices
                else _mask_for_axes(_value_axes(tensor, ctx), ctx)
            )
            mask = _store_mask(
                ctx.target,
                base_mask,
                info,
                view_index,
                ctx=ctx,
                level=target_level,
                extract_indices=extract_indices,
            )

        if not op.attrs.get("source"):
            simplified = _flat_elementwise_mask(
                info, ctx, view_index, base_mask, level=target_level
            )

            if simplified is not None:
                mask = simplified

        mask = _materialize_bool_expr(mask, ctx)
        ctx.lines.append(ctx.target.store(tensor, store_index, value, mask=mask))

        return

    if op.opcode == "mem.atomic_add":
        expression = _operation_expr(op, ctx)
        ctx.lines.append(expression + (";" if ctx.target.c_style_syntax else ""))

        return

    if op.opcode == "scf.for" and not op.results:
        _emit_scf_for("loop", op, ctx)

        return

    if op.opcode == "scf.if" and not op.results:
        _emit_scf_if_statement(op, ctx)

        return

    for result in op.results:
        _emit_value(result.name, ctx)


def _emit_value(name: str, ctx: _EmitContext) -> str:
    if name in ctx.tensor_buffers:
        return _emit_element(name, _current_coords(_value_axes(name, ctx), ctx), ctx)

    if ctx.bindings and name in ctx.bindings:
        bound = ctx.bindings[name]

        if (
            ctx.target.vector_value_semantics
            and ctx.reduce_index is not None
            and name in ctx.vector_bindings
            and len(_value_axes(name, ctx)) == 1
        ):
            return _loop_bound_vector_element(name, bound, ctx.reduce_index, ctx)
        return bound

    if name in ctx.memo:
        return ctx.memo[name]

    if not name.startswith("%"):
        if name not in ctx.tensor_infos:
            if _is_bool_scalar_value(name, ctx) and ctx.target.tir_value_semantics:
                return f"({name} != 0)"
            return name
        return _tensor_value(name, ctx)

    op = ctx.operations[name]
    local = _local_symbol(name, ctx)

    if op.opcode.startswith("dtype."):
        return _resolve_dtype(name, ctx).sample

    dtype_condition = _dtype_condition(name, ctx)

    if dtype_condition is not None:
        return dtype_condition

    if op.opcode.startswith("reduce."):
        operand_type = ctx.value_types.get(op.operands[0]) if op.operands else None

        if operand_type is not None and operand_type.kind == "scalar":
            operand = _emit_value(op.operands[0], ctx)
            ctx.memo[name] = operand

            return operand

        if ctx.cooperative_reduction_program and name in ctx.scheduled_reductions:
            result = ctx.target.emit_cooperative_reduction(local, op, ctx)

            if result is None:
                raise ValueError(
                    f"Backend `{ctx.target.backend.value}` selected cooperative "
                    f"reduction but did not consume `{name}`."
                )

            ctx.memo[name] = result

            return result

        if ctx.vector_program and name in ctx.scheduled_reductions:
            operator = op.opcode[len("reduce.") :]
            operand_axes = _value_axes(op.operands[0], ctx)
            # Materialize the operand through ``_emit_value`` instead of
            # inlining its element expression here.  A vector operand such as
            # ``x + residual`` is otherwise re-expanded (including its loads
            # and mask arithmetic) for every later consumer of the same SSA
            # value.  Emitting one local tile keeps the reduction and all
            # subsequent uses on the same value.
            operand = _emit_value(op.operands[0], ctx)

            result_type = ssa.Type(
                kind="scalar",
                dtype=op.results[0].type.dtype if op.results else "float32",
            )

            if result_type.dtype is None:
                identity = ctx.target.reduction_identity(
                    f"({operand}).dtype", operator, "()"
                )
            else:
                identity = _reduction_identity(operator, result_type, ctx.target)

            mask = _materialize_bool_expr(
                _reduction_input_mask(
                    op.operands[0], _current_coords(operand_axes, ctx), ctx
                ),
                ctx,
            )

            if mask is not None:
                operand = ctx.target.where(mask, operand, identity)

            expr = ctx.target.vector_reduce(
                operator,
                operand,
                1 if ctx.batched_reduction else 0,
                keep_dims=ctx.batched_reduction,
            )
            ctx.lines.append(ctx.target.local_decl(result_type, local, expr))
            ctx.memo[name] = local

            return local

        if ctx.block_program:
            operator = op.opcode[len("reduce.") :]
            operand = _emit_value(op.operands[0], ctx)

            if (
                ctx.kernel.ssa.metadata.get("schedule", {})
                .get("row_group", {})
                .get("enabled", False)
            ):
                operand_axes = _value_axes(op.operands[0], ctx)
                mask = _materialize_bool_expr(
                    _reduction_input_mask(
                        op.operands[0], _current_coords(operand_axes, ctx), ctx
                    ),
                    ctx,
                )

                if mask is not None:
                    identity = _reduction_identity(
                        operator, op.results[0].type, ctx.target
                    )
                    operand = ctx.target.where(mask, operand, identity)

            axis = int(op.attrs.get("axis", 0) or 0)
            expr = ctx.target.vector_reduce(operator, operand, axis)
            ctx.lines.append(ctx.target.local_decl(op.results[0].type, local, expr))
            ctx.memo[name] = local

            return local

        if op.results and op.results[0].type.kind == "tensor":
            expr = _emit_reduce_element(
                op, _current_coords(_value_axes(name, ctx), ctx), ctx, local=local
            )
        else:
            expr = _emit_reduce(local, op, ctx)

        ctx.memo[name] = expr

        return expr

    if op.opcode == "scf.for":
        _emit_scf_for(local, op, ctx)

        return ctx.memo[name]

    if op.opcode == "scf.if":
        if len(op.results) > 1 or _is_top_level_effect(op):
            _emit_scf_if_results(op, ctx)

            return ctx.memo[name]

        expr = _scf_if_expr(op, ctx)
    elif (
        (
            ctx.program.metadata.get("schedule", {})
            .get("row_group", {})
            .get("enabled", False)
            and op.opcode.startswith(("arith.", "cmp.", "math.", "select."))
        )
        or (
            not ctx.target.vector_value_semantics
            and op.results
            and op.results[0].type.kind == "tensor"
            and op.opcode.startswith("arith.")
            and ctx.reduce_axis is not None
        )
        or _should_emit_tensor_value_as_element(op)
    ):
        expr = _emit_element(name, _reduction_value_coords(name, ctx), ctx)
    else:
        expr = _operation_expr(op, ctx)

    result_type = ctx.target.arithmetic_result_type(op, ctx)
    ctx.lines.append(ctx.target.local_decl(result_type, local, expr))
    ctx.memo[name] = local

    return local


def _reduction_value_coords(name: str, ctx: _EmitContext) -> tuple[str, ...]:
    axes = _value_axes(name, ctx)
    coords = list(_current_coords(axes, ctx))

    if ctx.reduce_index is None:
        return tuple(coords)

    if ctx.reduce_flattened:
        return _coords_from_linear(ctx.reduce_index, axes, ctx.target)

    if ctx.reduce_axis is None:
        return tuple(coords)

    axis = ctx.reduce_axis if ctx.reduce_axis >= 0 else ctx.reduce_axis + len(axes)

    if 0 <= axis < len(coords):
        coords[axis] = ctx.reduce_index
    return tuple(coords)


def _is_bool_scalar_value(name: str, ctx: _EmitContext) -> bool:
    type_ = ctx.value_types.get(name)

    return bool(
        type_ is not None
        and type_.kind == "scalar"
        and _normalize_dtype(type_.dtype) == "bool"
    )


def _is_constant_zero_index(name: str, ctx: _EmitContext) -> bool:
    producer = ctx.operations.get(name)

    if producer is None or producer.opcode != "arith.constant":
        return False
    return _is_zero_expr(str(producer.attrs.get("value")))


def _operation_expr(op: ssa.Operation, ctx: _EmitContext) -> str:
    target = ctx.target
    opcode = op.opcode

    if opcode == "arith.constant":
        return target.literal(op.attrs.get("value"))

    if opcode == "index.offset":
        axes = op.results[0].type.shape if op.results else ()

        return _emit_offset_element(
            op,
            _current_coords(tuple(str(axis) for axis in axes), ctx),
            ctx,
        )

    if opcode == "shape.dim":
        tensor = op.operands[0]
        info = ctx.tensor_infos.get(tensor)
        axes = (
            _source_axes(info, fallback=ctx.output_axes)
            if op.attrs.get("source")
            else _value_axes(tensor, ctx)
        )

        return _target_index_expr(ctx.target, _shape_dim(axes, op.attrs.get("dim", 0)))

    if opcode == "tensor.stride":
        tensor = op.operands[0]
        info = ctx.tensor_infos.get(tensor)

        if op.attrs.get("source"):
            strides = _source_strides(info)
            dim = int(op.attrs.get("dim", 0) or 0)

            return strides[dim] if dim < len(strides) else "1"

        axes = _tensor_axes(ctx.tensor_infos.get(tensor), fallback=ctx.output_axes)

        return _stride_dim(axes, op.attrs.get("dim", 0))

    if opcode == "mem.data_ptr":
        return ctx.target.tensor_ref(op.operands[0])

    if opcode == "mem.load":
        return _emit_pointer_load(
            op.operands[0],
            _current_coords(_value_axes(op.results[0].name, ctx), ctx),
            ctx,
        )

    if opcode == "mem.atomic_add":
        operands = tuple(_emit_value(operand, ctx) for operand in op.operands)

        value_type = ctx.value_types.get(op.operands[-1])
        dtype = _normalize_dtype(None if value_type is None else value_type.dtype)

        return target.atomic_add(operands, dtype)

    if opcode == "tensor.view":
        if ctx.block_program:
            return ctx.target.render_view(op, ctx)
        return _emit_value(op.operands[0], ctx)

    if opcode in {"tensor.zeros", "tensor.empty"}:
        return _constructor_value(op, ctx.target.literal(0.0), ctx)

    if opcode == "tensor.full":
        if op.operands:
            value = _emit_value(op.operands[0], ctx)
        else:
            value = target.literal(op.attrs.get("value", 0.0))
        return _constructor_value(op, value, ctx)

    if opcode == "tensor.extract":
        tensor = op.operands[0]
        indices = tuple(_emit_index_value(operand, ctx) for operand in op.operands[1:])

        if op.attrs.get("source"):
            return _load_source_tensor(tensor, indices, ctx)

        index = _linearized_index(indices, _value_axes(tensor, ctx))

        result_rank = len(op.results[0].type.shape) if op.results else 0
        explicit_count = max(0, len(indices) - result_rank)
        info = ctx.tensor_infos.get(tensor)
        source_axes = _source_axes(info, fallback=())
        value_coords = _current_coords(source_axes[explicit_count:], ctx)
        extract_indices = indices[:explicit_count]

        if all(
            _is_constant_zero_index(operand, ctx)
            for operand in op.operands[1 : 1 + len(extract_indices)]
        ):
            extract_indices = ()

        return _load_tensor(
            tensor,
            index,
            ctx,
            extract_indices=extract_indices,
            value_coords=value_coords,
        )

    if opcode == "tensor.cast":
        return _cast_value(op, _emit_value(op.operands[0], ctx), ctx)

    if opcode == "select.where":
        trunc_operand = _trunc_sign_select_operand(op, ctx)

        if trunc_operand is not None:
            value = target.call("trunc", (_emit_value(trunc_operand, ctx),))
            return target.check_numeric_result(op, value, ctx)

        args = tuple(_emit_value(operand, ctx) for operand in op.operands)
        args = (_materialize_bool_expr(args[0], ctx) or args[0], args[1], args[2])

        return target.check_numeric_result(op, target.where(*args), ctx)

    if opcode.startswith(("arith.", "cmp.", "math.", "call.")):
        if opcode.split(".", 1)[1] in _BINARY:
            return _binary_expr(opcode.split(".", 1)[1], op, ctx)
        return _render_scalar_expr(
            op, tuple(_emit_value(item, ctx) for item in op.operands), ctx
        )

    if opcode == "symbol.attr":
        return _target_index_expr(target, str(op.attrs.get("expr", "0")))

    if opcode == "tuple.construct":
        return (
            "(" + ", ".join(_emit_value(operand, ctx) for operand in op.operands) + ")"
        )

    if opcode in {"linalg.matmul", "linalg.dot"}:
        return _emit_linalg_dot(op, ctx)

    if opcode == "linalg.transpose":
        value = _emit_value(op.operands[0], ctx)

        if ctx.block_program and len(_value_axes(op.operands[0], ctx)) == 2:
            # The target's default transpose primitive exchanges two matrix axes.
            return target.call("transpose", (value,))
        return value

    raise ValueError(f"Unsupported SSA opcode `{opcode}` for unified backend emitter.")


def _constructor_value(op: ssa.Operation, value: str, ctx: _EmitContext) -> str:
    """Apply the constructor's explicit dtype to its actual emitted value."""
    dtype = ctx.target.arithmetic_result_type(op, ctx).dtype
    ref = op.attrs.get("dtype_operand") or op.attrs.get("dtype_ref")
    source = _resolve_dtype(ref, ctx) if dtype is None and ref else None

    if source is not None:
        dtype = source.dtype

    if dtype is None:
        if source is not None:
            if ctx.target.vector_value_semantics and (
                op.opcode != "tensor.full" or not op.operands
            ):
                literal = op.attrs.get("value", 0.0)
                source_dtype = (
                    "bool"
                    if isinstance(literal, bool)
                    else "float64"
                    if isinstance(literal, float)
                    else "uint64"
                    if isinstance(literal, int) and literal > (1 << 63) - 1
                    else "int64"
                    if isinstance(literal, int)
                    else "float64"
                )
                value = ctx.target.vector_splat("()", value, source_dtype)
            return ctx.target.cast_like(value, source.sample)
        return value

    if ctx.target.vector_value_semantics:
        return ctx.target.vector_splat("()", value, dtype)
    return ctx.target.cast(dtype, value)


def _binary_expr(operator: str, op: ssa.Operation, ctx: _EmitContext) -> str:
    if (
        ctx.target.c_style_syntax
        and operator in {"mul", "multiply"}
        and op.results
        and op.results[0].type.kind == "tensor"
        and all(operand in ctx.tensor_infos for operand in op.operands)
    ):
        return _element_binary(
            operator,
            op,
            _current_coords(_value_axes(op.results[0].name, ctx), ctx),
            ctx,
        )

    args = tuple(_emit_value(operand, ctx) for operand in op.operands)

    if operator in {"div", "truediv"} and ctx.target.hoist_broadcast_reciprocal:
        reciprocal = _broadcast_reciprocal_div(op, args, ctx)

        if reciprocal is not None:
            return reciprocal

    return _render_scalar_expr(op, args, ctx)


def _broadcast_reciprocal_div(
    op: ssa.Operation, args: tuple[str, ...], ctx: _EmitContext
) -> str | None:
    """Rewrite ``a / b`` as ``a * (1 / b)`` when ``b`` is a broadcast tile.

    ``b`` being broadcast means the tile holds only ``prod(b_axes)`` unique
    values, so the divide is hoisted to those lanes and the rest of the tile
    multiplies.  Restricted to float32 results: that is the width where the
    IEEE divide is measurably more expensive than a multiply on the C500 and
    where the two forms agree to ~1 ulp (tolerance-level), while half
    precision kernels keep their original division.
    """
    if not op.results or len(op.operands) != 2:
        return None

    result = op.results[0]

    if _normalize_dtype(result.type.dtype) != "float32":
        return None

    result_axes = _value_axes(result.name, ctx)
    divisor_axes = _value_axes(op.operands[1], ctx)

    if not result_axes or len(divisor_axes) != len(result_axes):
        return None

    broadcasts = [
        (str(axis), str(result_axis))
        for axis, result_axis in zip(divisor_axes, result_axes)
        if str(axis) != str(result_axis)
    ]

    if not broadcasts or any(axis != "1" for axis, _result in broadcasts):
        return None

    return f"({args[0]} * (1.0 / {args[1]}))"


def _trunc_sign_select_operand(op: ssa.Operation, ctx: _EmitContext) -> str | None:
    """Recognize ``x < 0 ? ceil(x) : floor(x)`` as truncation.

    The pattern is valid for finite values, signed zero, infinities and NaNs.
    Keeping this as an SSA-level peephole lets any kernel expressing truncation
    through the equivalent sign/select graph benefit from one target intrinsic.
    """
    if (
        ctx.target.backend is not Target.TRITON
        or op.opcode != "select.where"
        or len(op.operands) != 3
        or not op.results
        or _normalize_dtype(op.results[0].type.dtype) != "float32"
    ):
        return None

    condition_name, negative_name, nonnegative_name = op.operands
    condition = ctx.operations.get(condition_name)

    if condition is None or condition.opcode != "cmp.lt" or len(condition.operands) != 2:
        return None

    value_name, zero_name = condition.operands
    zero = ctx.operations.get(zero_name)

    if zero is None or zero.opcode != "arith.constant":
        return None

    zero_value = zero.attrs.get("value")

    if isinstance(zero_value, bool) or zero_value not in (0, 0.0, "0", "0.0"):
        return None

    negative = ctx.operations.get(negative_name)
    nonnegative = ctx.operations.get(nonnegative_name)

    if (
        negative is None
        or negative.opcode != "math.ceil"
        or negative.operands != (value_name,)
        or nonnegative is None
        or nonnegative.opcode != "math.floor"
        or nonnegative.operands != (value_name,)
    ):
        return None

    return value_name


def _emit_linalg_dot(
    op: ssa.Operation, ctx: _EmitContext, coords: tuple[str, ...] | None = None
) -> str:
    if len(op.operands) < 2 or not op.results:
        return ctx.target.call(
            "dot", tuple(_emit_value(operand, ctx) for operand in op.operands)
        )

    lhs, rhs = op.operands[:2]
    lhs_axes = _value_axes(lhs, ctx)
    rhs_axes = _value_axes(rhs, ctx)
    result_axes = tuple(str(dim) for dim in op.results[0].type.shape)

    if ctx.native_block_program and len(lhs_axes) == 2 and len(rhs_axes) == 2:
        result = ctx.target.emit_block_dot(op, ctx, coords=coords)

        if result is not None:
            return result

    if ctx.block_program and len(lhs_axes) == 2 and len(rhs_axes) == 2:
        lhs_value = _emit_element(lhs, ctx.target.block_coords(lhs_axes), ctx)
        rhs_value = _emit_element(rhs, ctx.target.block_coords(rhs_axes), ctx)
        args = ctx.target.coerce_dot_args(op, (lhs_value, rhs_value), ctx)

        return ctx.target.format_block_dot(op, args, ctx)

    if not lhs_axes or not rhs_axes:
        return ctx.target.call(
            "dot", tuple(_emit_value(operand, ctx) for operand in op.operands)
        )

    local = f"{_local_symbol(op.results[0].name, ctx)}_dot"
    accumulator_dtype = _dot_accumulator_dtype(op, ctx)
    acc_type = ssa.Type(kind="scalar", dtype=accumulator_dtype)
    init = ctx.target.literal(0.0)

    if ctx.target.vector_value_semantics and ctx.mask_expr is not None:
        dtype = _normalize_dtype(acc_type.dtype or "float32")
        init = ctx.target.vector_splat("(BLOCK,)", init, dtype)

    mutable = _uses_mutable_scalar_slots(ctx.target)

    if mutable:
        ctx.lines.extend(_mutable_scalar_decl_lines(ctx.target, acc_type, local, init))
        acc_expr = _mutable_scalar_read(ctx.target, local)
    else:
        ctx.lines.append(ctx.target.local_decl(acc_type, local, init))
        acc_expr = local

    k_extent = lhs_axes[-1]
    loop_var = f"{local}_k"
    ctx.lines.append(ctx.target.loop_header(loop_var, "0", k_extent, "1"))
    body_lines: list[str] = []
    body = ctx.child(
        lines=body_lines,
        memo=dict(ctx.memo),
        local_suffix=_nested_local_suffix(ctx, local),
    )
    result_coords = (
        tuple(coords) if coords is not None else _current_coords(result_axes, ctx)
    )
    lhs_coords, rhs_coords = _dot_operand_coords(
        lhs_axes, rhs_axes, result_coords, loop_var
    )
    lhs_value, lhs_mask = _emit_dot_operand(lhs, lhs_coords, body)
    rhs_value, rhs_mask = _emit_dot_operand(rhs, rhs_coords, body)
    lhs_value = _cast_dot_operand(lhs, lhs_value, accumulator_dtype, ctx)
    rhs_value = _cast_dot_operand(rhs, rhs_value, accumulator_dtype, ctx)
    product = f"({lhs_value} * {rhs_value})"
    product_masks = tuple(mask for mask in (lhs_mask, rhs_mask) if mask)

    if product_masks:
        product_mask = " && ".join(f"({mask})" for mask in product_masks)
        product = f"(({product_mask}) ? ({product}) : {ctx.target.literal(0.0)})"

    body_lines.append(
        _assign_scalar(
            ctx.target,
            local,
            f"{acc_expr} + {product}",
            mutable=mutable,
        )
    )
    ctx.lines.extend(_indent_lines(body_lines, ctx.target))

    if ctx.target.c_style_syntax:
        ctx.lines.append("}")
    return acc_expr


def _emit_dot_operand(
    name: str, coords: tuple[str, ...], ctx: _EmitContext
) -> tuple[str, str | None]:
    specialized = ctx.target.emit_dot_operand(name, coords, ctx)

    if specialized is not None:
        return specialized
    return _emit_element(name, coords, ctx), None


def _dot_accumulator_dtype(op: ssa.Operation, ctx: _EmitContext) -> str:
    result_dtype = _normalize_dtype(op.results[0].type.dtype)

    if result_dtype == "float64":
        return result_dtype

    operand_dtypes = {
        _normalize_dtype(type_.dtype)
        for operand in op.operands[:2]
        if (type_ := ctx.value_types.get(operand)) is not None
    }

    if operand_dtypes & {
        "float8_e4m3fn",
        "float8_e5m2",
        "float16",
        "bfloat16",
    }:
        return "float32"
    return result_dtype or "float32"


def _cast_dot_operand(
    operand: str, value: str, accumulator_dtype: str, ctx: _EmitContext
) -> str:
    type_ = ctx.value_types.get(operand)
    operand_dtype = _normalize_dtype(type_.dtype if type_ is not None else None)
    producer = ctx.operations.get(operand)

    if producer is not None and producer.opcode == "tensor.cast":
        operand_dtype = _normalize_dtype(_resolved_cast_dtype(producer, ctx))

    if operand_dtype == accumulator_dtype:
        return value
    return ctx.target.cast(accumulator_dtype, value)


def _emit_element(name: str, coords: tuple[str, ...], ctx: _EmitContext) -> str:
    if name in ctx.tensor_buffers:
        buffer, axes = ctx.tensor_buffers[name]

        return f"{buffer}[{_linearized_index(coords, axes) if axes else '0'}]"

    if (
        ctx.binding_coordinate_constraints
        and name in ctx.binding_coordinate_constraints
    ):
        required = ctx.binding_coordinate_constraints[name]

        if tuple(item.strip("() ") for item in coords) != tuple(
            item.strip("() ") for item in required
        ):
            raise ValueError(
                f"Scalar loop carry {name} cannot be read at multiple coordinates: "
                f"{required} and {coords}."
            )

    materialized = ctx.target.materialized_element(name, coords)

    if materialized is not None:
        return materialized

    if ctx.bindings and name in ctx.bindings:
        bound = ctx.bindings[name]

        if (
            ctx.target.vector_value_semantics
            and ctx.reduce_index is not None
            and coords == (ctx.reduce_index,)
            and name in ctx.vector_bindings
            and len(_value_axes(name, ctx)) == 1
        ):
            return _loop_bound_vector_element(name, bound, ctx.reduce_index, ctx)

        if not coords:
            return bound

    if name in ctx.memo:
        materialized_coords = ctx.scalar_value_coordinates.get(name)

        if coords == (
            materialized_coords
            if materialized_coords is not None
            else _current_coords(_value_axes(name, ctx), ctx)
        ):
            return ctx.memo[name]

    if not name.startswith("%"):
        if name not in ctx.tensor_infos:
            return name

        if ctx.tensor_infos[name].ndim == 0:
            if ctx.tensor_infos[name].shape:
                return _load_tensor_at(name, coords, ctx)
            return _tensor_value(name, ctx)
        return _load_tensor_at(name, coords, ctx)

    op = ctx.operations.get(name)

    if op is None:
        return _emit_value(name, ctx)

    if (
        ctx.target.c_style_syntax
        and not ctx.target.vector_value_semantics
        and _is_top_level_effect(op)
    ):
        raise ValueError(
            f"Cannot recompute effectful SSA value {name} at different coordinates."
        )

    if op.opcode.startswith("dtype."):
        return _resolve_dtype(name, ctx).sample

    dtype_condition = _dtype_condition(name, ctx)

    if dtype_condition is not None:
        return dtype_condition

    if op.opcode == "arith.constant":
        return ctx.target.inline_constant(
            op.attrs.get("value"), ctx.target.arithmetic_result_type(op, ctx)
        )

    if op.opcode in {"tensor.zeros", "tensor.empty"}:
        return _constructor_value(op, ctx.target.literal(0.0), ctx)

    if op.opcode == "tensor.full":
        if op.operands:
            value = _emit_element(op.operands[0], (), ctx)
        else:
            value = ctx.target.literal(op.attrs.get("value", 0.0))
        return _constructor_value(op, value, ctx)

    if op.opcode == "tensor.extract":
        base = op.operands[0]
        extract_indices = tuple(
            _emit_index_value(operand, ctx) for operand in op.operands[1:]
        )

        if base in ctx.tensor_infos:
            if op.attrs.get("source"):
                return _load_source_tensor(base, (*extract_indices, *coords), ctx)

            level = int(
                op.results[0].type.attrs.get("dtype_level", _dtype_level(base, ctx))
            )

            return _load_tensor_at(
                base, coords, ctx, level=level, extract_indices=extract_indices
            )
        return _emit_element(base, (*extract_indices, *coords), ctx)

    if op.opcode == "tensor.view":
        if ctx.block_program:
            return ctx.target.render_view(op, ctx, coords=coords)
        return _emit_element(op.operands[0], _view_base_coords(op, coords, ctx), ctx)

    if op.opcode == "linalg.transpose":
        return _emit_element(op.operands[0], tuple(reversed(coords)), ctx)

    if op.opcode == "tensor.cast":
        return _cast_value(op, _emit_element(op.operands[0], coords, ctx), ctx)

    if op.opcode == "index.offset":
        return _emit_offset_element(op, coords, ctx)

    if op.opcode == "mem.data_ptr":
        return ctx.target.tensor_ref(op.operands[0])

    if op.opcode == "mem.load":
        return _emit_pointer_load(op.operands[0], coords, ctx)

    if op.opcode == "select.where":
        trunc_operand = _trunc_sign_select_operand(op, ctx)

        if trunc_operand is not None:
            result_axes = tuple(str(dim) for dim in op.results[0].type.shape)
            operand_coords = _broadcast_coords(
                coords, result_axes, _value_axes(trunc_operand, ctx)
            )
            value = ctx.target.call(
                "trunc", (_emit_element(trunc_operand, operand_coords, ctx),)
            )
            return ctx.target.check_numeric_result(op, value, ctx)

        result_axes = (
            tuple(str(dim) for dim in op.results[0].type.shape)
            if op.results
            else ctx.output_axes
        )
        args = []

        for operand in op.operands:
            operand_axes = _value_axes(operand, ctx)
            operand_coords = _broadcast_coords(coords, result_axes, operand_axes)
            args.append(_emit_element(operand, operand_coords, ctx))

        args[0] = _materialize_bool_expr(args[0], ctx) or args[0]

        return ctx.target.check_numeric_result(op, ctx.target.where(*args), ctx)

    if op.opcode.startswith(("arith.", "cmp.", "math.", "call.")):
        name = op.opcode.split(".", 1)[1]

        if name in _BINARY or name == "floordiv":
            return _element_binary(name, op, coords, ctx)
        return _render_scalar_expr(op, _element_args(op, coords, ctx), ctx)

    if op.opcode.startswith("reduce."):
        if ctx.block_program or ctx.vector_program or ctx.cooperative_reduction_program:
            return _emit_value(name, ctx)
        return _emit_reduce_element(op, coords, ctx)

    if op.opcode in {"linalg.dot", "linalg.matmul"}:
        return _emit_linalg_dot(op, ctx, coords=coords)

    if op.opcode == "scf.if":
        return _scf_if_element(
            op,
            next(
                index for index, result in enumerate(op.results) if result.name == name
            ),
            coords,
            ctx,
        )

    if op.opcode == "scf.for":
        return _emit_value(name, ctx)
    return _emit_value(name, ctx)


def _should_emit_tensor_value_as_element(op: ssa.Operation) -> bool:
    if not op.results or op.results[0].type.kind != "tensor":
        return False
    return op.opcode in {"index.offset", "tensor.extract", "tensor.view"}


def _element_args(
    op: ssa.Operation, coords: tuple[str, ...], ctx: _EmitContext
) -> tuple[str, ...]:
    return tuple(_emit_element_arg(op, operand, coords, ctx) for operand in op.operands)


def _emit_element_arg(
    op: ssa.Operation, operand: str, coords: tuple[str, ...], ctx: _EmitContext
) -> str:
    result_axes = (
        tuple(str(dim) for dim in op.results[0].type.shape)
        if op.results
        else ctx.output_axes
    )
    operand_axes = _value_axes(operand, ctx)
    operand_coords = _broadcast_coords(coords, result_axes, operand_axes)

    if (
        ctx.program.metadata.get("schedule", {}).get("row_group", {}).get("enabled")
        and ctx.reduce_index is None
        and operand_coords == _current_coords(operand_axes, ctx)
    ):
        return _emit_value(operand, ctx)

    return _emit_element(operand, operand_coords, ctx)


def _element_binary(
    operator: str, op: ssa.Operation, coords: tuple[str, ...], ctx: _EmitContext
) -> str:
    masks: tuple[str, ...] = ()

    if ctx.target.c_style_syntax and operator in {"mul", "multiply"}:
        result_axes = (
            tuple(str(dim) for dim in op.results[0].type.shape)
            if op.results
            else ctx.output_axes
        )
        values_and_masks = tuple(
            _emit_dot_operand(
                operand,
                _broadcast_coords(coords, result_axes, _value_axes(operand, ctx)),
                ctx,
            )
            for operand in op.operands
        )
        args = tuple(value for value, _ in values_and_masks)
        masks = tuple(mask for _, mask in values_and_masks if mask)
    else:
        args = _element_args(op, coords, ctx)

    result = _render_scalar_expr(op, args, ctx)

    if masks:
        result_type = ctx.target.arithmetic_result_type(op, ctx)
        local = _local_symbol(op.results[0].name, ctx)
        ctx.lines.append(
            f"/* guarded core: {ctx.target.type_name(result_type.dtype)} "
            f"{local} = {result}; */"
        )
        mask = " && ".join(f"({item})" for item in masks)

        zero = ctx.target.cast_like("0", result)

        return f"(({mask}) ? ({result}) : ({zero}))"
    return result


def _emit_pointer_load(pointer: str, coords: tuple[str, ...], ctx: _EmitContext) -> str:
    address = _pointer_address(pointer, coords, ctx)

    if address is None:
        if ctx.vector_program:
            raise ValueError(
                "Row-vector reductions require a decomposable pointer address."
            )

        return ctx.target.call("load", (_emit_element(pointer, coords, ctx),))

    base, offset = address

    mask = _mask_for_coords(coords, ctx) if ctx.vector_program else None

    return ctx.target.load(base, offset, mask=mask)


def _pointer_address(
    value: str, coords: tuple[str, ...], ctx: _EmitContext
) -> tuple[str, str] | None:
    op = ctx.operations.get(value)

    if op is None:
        return (value, "0") if value in ctx.tensor_infos else None

    if op.opcode == "mem.data_ptr" and op.operands:
        return op.operands[0], "0"

    if op.opcode == "tensor.view" and op.operands:
        return _pointer_address(op.operands[0], coords, ctx)

    if op.opcode not in {"arith.add", "arith.sub"} or len(op.operands) != 2:
        return None

    lhs, rhs = op.operands
    lhs_type = ctx.value_types.get(lhs)
    pointer_operand = (
        lhs if lhs_type is not None and lhs_type.kind == "pointer" else rhs
    )
    offset_operand = rhs if pointer_operand == lhs else lhs
    address = _pointer_address(pointer_operand, coords, ctx)

    if address is None:
        return None

    base, current_offset = address
    offset = _emit_value(offset_operand, ctx)
    operator = "-" if op.opcode == "arith.sub" and pointer_operand == lhs else "+"

    if _is_zero_expr(current_offset):
        return base, f"-({offset})" if operator == "-" else offset
    return base, f"({current_offset}) {operator} ({offset})"


def _reduction_input_mask(
    name: str,
    coords: tuple[str, ...],
    ctx: _EmitContext,
    *,
    extract_indices: tuple[str, ...] = (),
    level: int | None = None,
) -> str | None:
    if name in ctx.tensor_infos:
        info = ctx.tensor_infos[name]

        level = _dtype_level(name, ctx) if level is None else level
        axes = _access_axes(info, ctx, level, fallback=_value_axes(name, ctx))

        return _combined_mask(
            ctx.target,
            ctx.mask_expr,
            info,
            _linearized_index(coords, axes) if coords else "0",
            ctx=ctx,
            value_coords=coords,
            level=level,
            extract_indices=extract_indices,
        )

    op = ctx.operations.get(name)

    if op is not None:
        if op.opcode == "tensor.cast":
            return _reduction_input_mask(op.operands[0], coords, ctx)

        if op.opcode == "tensor.view":
            return _reduction_input_mask(
                op.operands[0], _view_base_coords(op, coords, ctx), ctx
            )

        if op.opcode == "linalg.transpose":
            return _reduction_input_mask(op.operands[0], tuple(reversed(coords)), ctx)

        if op.opcode == "tensor.extract":
            indices = tuple(_emit_index_value(index, ctx) for index in op.operands[1:])
            base = op.operands[0]

            if base not in ctx.tensor_infos:
                return _reduction_input_mask(base, (*indices, *coords), ctx)

            if op.attrs.get("source"):
                return _source_bounds_mask(
                    ctx.tensor_infos[base], (*indices, *coords), base_mask=ctx.mask_expr
                )

            return _reduction_input_mask(
                base,
                coords,
                ctx,
                extract_indices=indices,
                level=int(
                    op.results[0].type.attrs.get("dtype_level", _dtype_level(base, ctx))
                ),
            )

    if op is not None and (
        op.opcode.startswith(("arith.", "math.", "cmp."))
        or op.opcode == "select.where"
        or is_pointwise_expression(op)
    ):
        result_axes = _value_axes(name, ctx)
        masks = [
            _reduction_input_mask(
                operand,
                _broadcast_coords(coords, result_axes, _value_axes(operand, ctx)),
                ctx,
            )
            for operand in op.operands
        ]
        masks = list(dict.fromkeys(mask for mask in masks if mask is not None))

        return " & ".join(f"({mask})" for mask in masks) or None

    return ctx.mask_expr


def _probe_pointer_source(name: str, ctx: _EmitContext) -> str:
    if name in ctx.tensor_infos and ctx.tensor_infos[name].ndim > 0:
        return name

    op = ctx.operations.get(name)

    if op is not None and op.opcode in {"mem.data_ptr", "tensor.view"}:
        return _probe_pointer_source(op.operands[0], ctx)

    if op is not None and op.opcode in {"arith.add", "arith.sub"}:
        for operand in op.operands:
            type_ = ctx.value_types.get(operand)

            if type_ is not None and type_.kind == "pointer":
                return _probe_pointer_source(operand, ctx)

    raise ValueError("Cannot determine loaded element dtype without a pointer source.")


def _loop_bound_vector_element(
    name: str, bound: str, index: str, ctx: _EmitContext
) -> str:
    if not (ctx.vector_program or ctx.block_program):
        axes = _value_axes(name, ctx)
        target = ctx.kernel.compiler_options.get("target", {})
        profile = target.get("profile", {})
        metadata = profile.get("metadata", {})
        block_size = int(metadata.get("triton_block_size", 256))

        try:
            extent = int(axes[0])
        except (IndexError, ValueError):
            extent = None

        if extent is None or extent > block_size:
            raise ValueError(
                "Serial reduction of a loop-carried vector requires its "
                "extent to fit in one Triton block."
            )

    return ctx.target.vector_element(bound, index)


def _render_scalar_expr(
    op: ssa.Operation, args: tuple[str, ...], ctx: _EmitContext
) -> str:
    value = _render_unchecked_scalar_expr(op, args, ctx)

    return ctx.target.check_numeric_result(op, value, ctx)


def _render_unchecked_scalar_expr(
    op: ssa.Operation, args: tuple[str, ...], ctx: _EmitContext
) -> str:
    opcode = op.opcode
    target = ctx.target

    if opcode == "select.where":
        return target.where(*args)

    name = opcode.split(".", 1)[1]

    if opcode == "call.associative_scan":
        if target.backend is not Target.TRITON:
            raise LoweringError(
                "associative_scan is currently implemented only by the Triton "
                f"backend; backend {target.backend.value!r} cannot lower it."
            )

        axis = int(op.attrs.get("axis", -1))

        return f"tl.associative_scan({args[0]}, axis={axis}, combine_fn=_nt_add)"

    if opcode.startswith(("math.", "call.")):
        if target.vector_value_semantics and "libdevice." in str(
            op.attrs.get("callee", "")
        ):
            name = f"libdevice.{name}"
        return target.call(name, args)

    args = target.coerce_binary_args(op, args, ctx)

    if name == "not":
        return f"({args[0]} == 0)"

    if name in _UNARY:
        return f"({_UNARY[name]}{args[0]})"

    if name in {"maximum", "max", "minimum", "min", "pow"}:
        return target.call(name, args)

    if name == "floordiv":
        symbol = "/" if target.c_style_syntax else "//"
    else:
        symbol = _BINARY[name]

    if name in {"div", "truediv"} and op.results[0].type.dtype is None:
        return target.true_divide(*args)
    return f"({args[0]} {symbol} {args[1]})"


def _dtype_condition(name: str, ctx: _EmitContext) -> str | None:
    """Render type predicates without turning them into runtime tensor values."""
    op = ctx.operations.get(name)

    if op is None:
        return None

    if op.opcode == "arith.constant" and isinstance(op.attrs.get("value"), bool):
        return ctx.target.literal(op.attrs["value"])

    if op.opcode in {"cmp.eq", "cmp.ne"} and all(
        ctx.value_types[operand].kind == "dtype" for operand in op.operands
    ):
        lhs, rhs = (_resolve_dtype(operand, ctx) for operand in op.operands)

        if lhs.dtype is not None and rhs.dtype is not None:
            equal = _normalize_dtype(lhs.dtype) == _normalize_dtype(rhs.dtype)

            return ctx.target.literal(equal if op.opcode == "cmp.eq" else not equal)

        expression = ctx.target.dtype_equal(lhs.sample, rhs.sample)

        if op.opcode == "cmp.ne":
            negate = "!" if ctx.target.c_style_syntax else "not "
            expression = f"({negate}{expression})"

        return expression

    if op.opcode in {"arith.and", "arith.or", "arith.not"}:
        args = tuple(_dtype_condition(operand, ctx) for operand in op.operands)

        if any(arg is None for arg in args):
            return None

        if op.opcode == "arith.not":
            negate = "!" if ctx.target.c_style_syntax else "not "

            return f"({negate}{args[0]})"

        operator = "and" if op.opcode == "arith.and" else "or"

        if ctx.target.c_style_syntax:
            operator = "&&" if op.opcode == "arith.and" else "||"

        return f"({args[0]} {operator} {args[1]})"

    return None


def _resolve_dtype(name: str, ctx: _EmitContext) -> _ValueType:
    """Resolve the type of the value that normal emission would declare."""
    if ctx.type_values is None:
        ctx.type_values = {}

    if name in ctx.type_values:
        result = ctx.type_values[name]

        if result is None:
            raise ValueError(f"Cyclic dtype source at {name}.")
        return result

    ctx.type_values[name] = None
    result = _dtype_source(name, ctx)
    ctx.type_values[name] = result

    return result


def _dtype_source(name: str, ctx: _EmitContext) -> _ValueType:
    target = ctx.target
    bound = (ctx.bindings or {}).get(name)
    op = ctx.operations.get(name)

    if bound is None and op is not None and op.opcode in {"scf.for", "scf.if"}:
        bound = ctx.memo.get(name)

    if bound is not None:
        dtype = ctx.value_types.get(name)

        return _ValueType(
            dtype=dtype.dtype if dtype is not None and target.c_style_syntax else None,
            sample=target.cast_like(target.dtype_sample("int32"), bound),
        )

    if name in ctx.tensor_infos:
        info = ctx.tensor_infos[name]
        declared = ctx.value_types.get(name)
        spec = next(
            (tensor for tensor in ctx.kernel.tensors if tensor.name == name), None
        )
        dtype = info.dtype

        if target.vector_value_semantics:
            if spec is not None:
                dtype = spec.dtype
            elif declared is not None:
                dtype = declared.dtype

        if spec is not None and spec.constexpr and spec.dtype is None:
            dtype = None
        return _ValueType(
            dtype=dtype,
            sample=target.parameter_sample(name, info),
        )

    if name in (ctx.type_initials or {}):
        return _resolve_dtype(ctx.type_initials[name], ctx)

    if op is None:
        type_ = ctx.value_types.get(name)

        if type_ is not None and type_.dtype is not None:
            return _ValueType(
                dtype=type_.dtype, sample=target.dtype_sample(type_.dtype)
            )

        raise ValueError(f"Cannot determine dtype source for {name}.")

    opcode = op.opcode
    declared = target.arithmetic_result_type(op, ctx)

    if opcode == "dtype.constant":
        dtype = _normalize_dtype(op.attrs["value"])

        return _ValueType(dtype=dtype, sample=target.dtype_sample(dtype))

    if opcode == "dtype.of":
        return _resolve_dtype(op.operands[0], ctx)

    if opcode == "dtype.select":
        condition = _dtype_condition(op.operands[0], ctx)

        if condition is None:
            raise ValueError("Dtype selection requires a compile-time type condition.")

        yes, no = (_resolve_dtype(operand, ctx) for operand in op.operands[1:])

        if condition == target.literal(True):
            return yes

        if condition == target.literal(False):
            return no

        return _ValueType(
            dtype=yes.dtype if yes.dtype == no.dtype else None,
            sample=target.select_dtype_sample(condition, yes.sample, no.sample),
        )

    if opcode == "arith.constant":
        return _ValueType(
            dtype=declared.dtype,
            sample=target.inline_constant(op.attrs["value"], declared),
        )

    if opcode in {"linalg.dot", "linalg.matmul"}:
        dtype = _dot_accumulator_dtype(op, ctx)

        return _ValueType(dtype=dtype, sample=target.dtype_sample(dtype))

    if declared.dtype is not None and (
        target.c_style_syntax
        or opcode in {"tensor.cast", "tensor.zeros", "tensor.empty", "tensor.full"}
    ):
        return _ValueType(
            dtype=declared.dtype, sample=target.dtype_sample(declared.dtype)
        )

    if opcode in {"tensor.view", "tensor.extract", "linalg.transpose"}:
        return _resolve_dtype(op.operands[0], ctx)

    if opcode == "tensor.cast":
        sample = _cast_value(op, target.dtype_sample("int32"), ctx)
    elif opcode in {"tensor.zeros", "tensor.empty", "tensor.full"}:
        ref = op.attrs.get("dtype_operand") or op.attrs.get("dtype_ref")

        if ref is None:
            raise ValueError(f"Cannot determine dtype source for {name} ({opcode}).")
        return _resolve_dtype(ref, ctx)
    elif opcode == "mem.load":
        return _resolve_dtype(_probe_pointer_source(op.operands[0], ctx), ctx)
    elif opcode in {"shape.dim", "tensor.stride", "index.offset"}:
        if not target.vector_value_semantics:
            return _ValueType(dtype="int64", sample=target.dtype_sample("int64"))

        if opcode == "index.offset":
            coords = (target.dtype_sample("int32"),) * len(op.results[0].type.shape)
            sample = _emit_offset_element(
                op,
                coords,
                ctx,
                index_value=lambda item: _resolve_dtype(item, ctx).sample,
            )
        else:
            sample = _operation_expr(op, ctx)
    elif opcode in {"scf.for", "scf.if"}:
        slot = next(i for i, result in enumerate(op.results) if result.name == name)

        if opcode == "scf.for":
            source = op.operands[slot + 3]
            sample = _resolve_dtype(source, ctx).sample
        else:
            sources = tuple(
                region.operations[-1].operands[slot] for region in op.regions
            )

            if len(sources) != 2:
                raise ValueError(
                    f"Cannot determine dtype source for {name} ({opcode})."
                )

            sample = target.where(
                target.literal(True),
                *(_resolve_dtype(item, ctx).sample for item in sources),
            )
    elif opcode.startswith("reduce."):
        source = _resolve_dtype(op.operands[0], ctx)
        type_ = ctx.value_types.get(op.operands[0])

        if type_ is not None and type_.kind == "scalar":
            return source

        sample = target.reduction_identity(
            target.value_dtype(source.sample), opcode.split(".", 1)[1], "()"
        )
    elif (
        opcode.startswith(("arith.", "cmp.", "math.", "call."))
        or opcode == "select.where"
    ):
        sample = _render_scalar_expr(
            op, tuple(_resolve_dtype(item, ctx).sample for item in op.operands), ctx
        )
    else:
        raise ValueError(f"Cannot determine dtype source for {name} ({opcode}).")

    witness = _fresh_temp(ctx, "nt_dtype")
    ctx.lines.append(target.local_decl(declared, witness, sample))

    return _ValueType(dtype=None, sample=witness)


def _serial_reduction_init(
    op: ssa.Operation, result_type: ssa.Type, ctx: _EmitContext, shape: str
) -> tuple[ssa.Type, str]:
    operator = op.opcode[len("reduce.") :]

    result_type = ctx.target.reduction_compute_type(result_type)

    if result_type.dtype is None or ctx.target.vector_value_semantics:
        source = _resolve_dtype(op.operands[0], ctx)
        dtype = ctx.target.value_dtype(source.sample)

        return replace(result_type, dtype=None), ctx.target.reduction_identity(
            dtype, operator, shape
        )

    init = _reduction_identity(operator, result_type, ctx.target)

    return result_type, init


def _reduction_identity(operator: str, type_: ssa.Type, target: _Target) -> str:
    dtype = _normalize_dtype(type_.dtype or "float32")

    if operator == "sum":
        return target.literal(0.0 if "float" in dtype else 0)

    if dtype == "bool":
        return target.literal(operator == "min")

    if dtype in {"float8_e5m2", "float16", "bfloat16", "float32", "float64"}:
        return target.literal(float("-inf") if operator == "max" else float("inf"))

    limits: Mapping[str, tuple[int | float, int | float]] = {
        "float8_e4m3fn": (-448.0, 448.0),
        "int8": (-128, 127),
        "uint8": (0, 255),
        "int16": (-32768, 32767),
        "uint16": (0, 65535),
        "int32": (-2147483648, 2147483647),
        "uint32": (0, 4294967295),
        "int64": (-9223372036854775808, 9223372036854775807),
        "uint64": (0, 18446744073709551615),
    }

    if dtype not in limits:
        raise ValueError(f"Unsupported reduction identity dtype: {dtype!r}.")

    minimum, maximum = limits[dtype]

    return target.literal(minimum if operator == "max" else maximum)


def _emit_reduce_element(
    op: ssa.Operation,
    coords: tuple[str, ...],
    ctx: _EmitContext,
    *,
    local: str | None = None,
) -> str:
    operator = op.opcode[len("reduce.") :]
    operand = op.operands[0]
    operand_axes = _value_axes(operand, ctx)
    axis_attr = op.attrs.get("axis")

    if axis_attr is None:
        axis = None
        upper = _product(operand_axes)
    else:
        axis = int(axis_attr)

        if axis < 0:
            axis += len(operand_axes)

        upper = (
            operand_axes[axis]
            if 0 <= axis < len(operand_axes)
            else _axis_extent(ctx, axis)
        )

    if local is None:
        local = _fresh_temp(ctx, f"{_local_symbol(op.results[0].name, ctx)}_elem")

    result_type = ssa.Type(
        kind="scalar", dtype=op.results[0].type.dtype if op.results else "float32"
    )
    shape = (
        "(BLOCK,)"
        if ctx.target.vector_value_semantics and ctx.mask_expr is not None
        else "()"
    )
    result_type, init = _serial_reduction_init(op, result_type, ctx, shape)

    mutable = _uses_mutable_scalar_slots(ctx.target)

    if mutable:
        ctx.lines.extend(
            _mutable_scalar_decl_lines(ctx.target, result_type, local, init)
        )
        acc_expr = _mutable_scalar_read(ctx.target, local)
    else:
        ctx.lines.append(ctx.target.local_decl(result_type, local, init))
        acc_expr = local

    loop_var = f"{local}_i"
    ctx.lines.append(ctx.target.loop_header(loop_var, "0", upper, "1"))
    body_lines: list[str] = []
    body = ctx.child(
        lines=body_lines,
        memo=dict(ctx.memo),
        reduce_axis=axis,
        reduce_index=loop_var,
        reduce_flattened=axis is None,
        local_suffix=_nested_local_suffix(ctx, local),
    )

    if axis is None:
        operand_coords = tuple(
            _axis_offset_expr(operand_axes, dim, loop_var, ctx.target)
            for dim in range(len(operand_axes))
        )
    else:
        operand_coords = coords[:axis] + (loop_var,) + coords[axis:]

    term = _emit_element(operand, operand_coords, body)
    mask = _reduction_input_mask(operand, operand_coords, body)

    if mask is not None:
        term = ctx.target.where(mask, term, init)

    body_lines.append(
        _assign_scalar(
            ctx.target,
            local,
            ctx.target.reduce_update_typed(operator, acc_expr, term, result_type.dtype),
            mutable=mutable,
        )
    )
    ctx.lines.extend(_indent_lines(body_lines, ctx.target))

    if ctx.target.c_style_syntax:
        ctx.lines.append("}")
    return ctx.target.reduction_result(acc_expr, op.results[0].type)


def _emit_offset_element(
    op: ssa.Operation, coords: tuple[str, ...], ctx: _EmitContext, *, index_value=None
) -> str:
    index_value = index_value or (lambda name: _emit_index_value(name, ctx))
    operand = op.operands[0]
    dim = int(op.attrs.get("dim", 0) or 0)

    if operand in ctx.tensor_infos:
        dimensions = op.results[0].type.attrs.get("offset_value_dims")

        if dimensions is not None:
            template = _access_template(
                ctx.tensor_infos[operand], _dtype_level(operand, ctx)
            )

            if template is not None:
                value_coords = ["0"] * len(template.get("shape", ()))

                for dimension, coord in zip(dimensions, coords):
                    value_coords[int(dimension)] = coord

                coords = tuple(value_coords)
        return _offset_from_template(
            ctx.tensor_infos.get(operand),
            coords,
            ctx,
            level=_dtype_level(operand, ctx),
            dim=dim,
        )

    producer = ctx.operations.get(operand)

    if producer is not None and producer.opcode == "tensor.extract":
        base = producer.operands[0]
        extract_indices = tuple(index_value(item) for item in producer.operands[1:])
        level = int(
            producer.results[0].type.attrs.get("dtype_level", _dtype_level(base, ctx))
        )

        if level == _dtype_level(base, ctx):
            dimensions = op.results[0].type.attrs.get("offset_value_dims")
            template = _access_template(ctx.tensor_infos.get(base), level)

            if dimensions is not None and template is not None:
                value_coords = ["0"] * len(template.get("shape", ()))

                for dimension, coord in zip(dimensions, coords):
                    value_coords[int(dimension)] = coord

                value_coords[: len(extract_indices)] = extract_indices
                coords = tuple(value_coords)
            else:
                coords = (*extract_indices, *coords)

        return _offset_from_template(
            ctx.tensor_infos.get(base),
            coords,
            ctx,
            level=level,
            dim=dim,
            extract_indices=extract_indices,
        )

    raise ValueError("Offsets require a tensor parameter or supported extraction.")


def _load_tensor_at(
    name: str,
    coords: tuple[str, ...],
    ctx: _EmitContext,
    *,
    level: int | None = None,
    extract_indices: tuple[str, ...] = (),
) -> str:
    if name.startswith("%") and name in ctx.operations:
        producer = ctx.operations[name]

        if producer.opcode in {"tensor.view", "mem.data_ptr"} and producer.operands:
            name = producer.operands[0]

    info = ctx.tensor_infos.get(name)
    dtype_level = _dtype_level(name, ctx) if level is None else level
    axes = _access_axes(info, ctx, dtype_level, fallback=_value_axes(name, ctx))
    view_index = _linearized_index(coords, axes) if coords else "0"
    source_index = _target_index_expr(
        ctx.target,
        _source_index_for_value(
            info,
            view_index,
            ctx,
            level=dtype_level,
            extract_indices=extract_indices,
            value_coords=coords,
        ),
    )
    source_index = _materialize_index_expr(source_index, ctx)

    if (
        ctx.target.vector_value_semantics
        and info is not None
        and info.ndim > 0
        and info.attrs is not None
        and info.attrs.get("source_ndim") == 0
        and _index_expr_is_vector(view_index, ctx)
        and not _index_expr_is_vector(source_index, ctx)
    ):
        source_index = f"({source_index}) + 0 * ({view_index})"

    base_mask = _load_base_mask(source_index, ctx)

    if ctx.vector_program:
        base_mask = _mask_for_coords(coords, ctx)

        if _coords_use_reduction_lane(coords, ctx) and not _index_expr_is_vector(
            source_index, ctx
        ):
            source_index = f"({source_index}) + 0 * ({ctx.reduction_lane})"
    elif extract_indices:
        base_mask = None

    mask = _combined_mask(
        ctx.target,
        base_mask,
        info,
        view_index,
        ctx=ctx,
        level=dtype_level,
        extract_indices=extract_indices,
        value_coords=coords,
    )

    return _masked_load(name, source_index, mask, info, ctx)


def _masked_load(
    name: str,
    source_index: str,
    mask: str | None,
    info: _TensorInfo | None,
    ctx: _EmitContext,
) -> str:
    other = _load_other(info)

    if ctx.target.vector_value_semantics:
        # Bounds masks for tiled accesses can be long and are often shared by
        # several loads in the same program.  Keep one boolean tile instead of
        # expanding the same integer arithmetic at every load site.
        mask = _materialize_bool_expr(mask, ctx, threshold=64)

    scalar_view = info is not None and info.ndim == 0
    load = (
        name
        if scalar_view
        else ctx.target.load(name, source_index, mask=mask, other=other)
    )

    if ctx.target.c_style_syntax and mask is not None:
        predicate = _materialize_bool_expr(mask, ctx) or mask
        other_value = ctx.target.literal(other)

        if info is not None:
            other_value = ctx.target.cast(info.dtype, other_value)

        return f"(({predicate}) ? ({load}) : ({other_value}))"

    if ctx.target.tir_value_semantics and mask is not None:
        predicate = _materialize_bool_expr(mask, ctx) or mask
        other_value = ctx.target.literal(other)

        if info is not None:
            other_value = ctx.target.cast(info.dtype, other_value)
        return ctx.target.where(predicate, load, other_value)

    if scalar_view and mask is not None:
        return ctx.target.where(mask, load, ctx.target.literal(other))
    return load


def _access_axes(
    info: _TensorInfo | None,
    ctx: _EmitContext,
    level: int,
    *,
    fallback: tuple[str, ...],
) -> tuple[str, ...]:
    template = _access_template(info, level)

    if template is not None:
        shape = tuple(str(dim) for dim in template.get("shape", ()) if str(dim))

        if shape:
            return shape
    return fallback


def _offset_from_template(
    info: _TensorInfo | None,
    coords: tuple[str, ...],
    ctx: _EmitContext,
    *,
    level: int,
    dim: int,
    extract_indices: tuple[str, ...] = (),
) -> str:
    template = _access_template(info, level)

    if template is None:
        axes = _tensor_axes(info, fallback=ctx.output_axes)
        axis = dim + len(axes) if dim < 0 else dim

        if not 0 <= axis < len(axes):
            return "0"

        if len(coords) == len(axes):
            return coords[axis]
        return _axis_offset_expr(axes, axis, ctx.inner_index_expr, ctx.target)

    offsets = tuple(str(offset) for offset in template.get("offsets", ()))
    source_ndim = len(offsets)

    if dim < 0:
        dim += source_ndim

    if dim < 0 or dim >= source_ndim:
        return "0"

    shape = tuple(str(axis) for axis in template.get("shape", ())) or ctx.output_axes

    if len(coords) == len(shape):
        value_coords = coords
    else:
        value_coords = _offset_value_coords(
            info, shape, coords, level=level, dim=dim, ctx=ctx
        )

    replacements = {"outer_index": ctx.outer_index_expr}
    replacements.update(
        {f"value_{index}": coord for index, coord in enumerate(value_coords)}
    )

    for index, value in enumerate(extract_indices):
        replacements[f"extract_0_{index}"] = value

    expr = _target_index_expr(ctx.target, _replace_symbols(offsets[dim], replacements))

    return f"({expr})"


def _offset_value_coords(
    info: _TensorInfo | None,
    shape: tuple[str, ...],
    coords: tuple[str, ...],
    *,
    level: int,
    dim: int,
    ctx: _EmitContext,
) -> tuple[str, ...]:
    attrs = {} if info is None or info.attrs is None else info.attrs
    levels = tuple(attrs.get("dtype_target_dims", ()))
    target_dims = tuple(levels[level]) if level < len(levels) else ()
    source_ndim = len(info.source_shape) if info is not None else len(target_dims)
    source_dim = dim + source_ndim if dim < 0 else dim

    if target_dims and coords:
        result: list[str] = []
        coord_index = 0

        for target_dim in target_dims:
            if target_dim is not None and int(target_dim) == source_dim:
                result.append(coords[min(coord_index, len(coords) - 1)])
                coord_index += 1
            else:
                result.append("0")

        if len(result) == len(shape):
            return tuple(result)
    return _coords_from_linear(ctx.inner_index_expr, shape, ctx.target)


def _current_coords(axes: tuple[str, ...], ctx: _EmitContext) -> tuple[str, ...]:
    if not axes:
        return ()

    if ctx.block_program:
        coords = list(ctx.target.block_coords(axes))
        group = ctx.program.metadata.get("schedule", {}).get("row_group", {})

        if group.get("enabled") and group.get("groups_per_tile", 1) > 1:
            parallel_axis = int(
                ctx.program.metadata["schedule"]["reduction"]["parallel_axes"][0]
            )

            if (
                len(axes) == len(ctx.output_axes)
                and axes[parallel_axis] == ctx.output_axes[parallel_axis]
            ):
                coords[parallel_axis] = ctx.coordinate_exprs[parallel_axis]

        return tuple(coords)

    output_axes = tuple(str(axis) for axis in ctx.output_axes)

    if output_axes:
        output_coords = ctx.coordinate_exprs or tuple(
            _axis_offset_expr(output_axes, dim, ctx.inner_index_expr, ctx.target)
            for dim in range(len(output_axes))
        )
        scheduled_reduction_axis = (
            output_coords.index(ctx.reduction_lane)
            if ctx.vector_program and ctx.reduction_lane in output_coords
            else int(ctx.reduction_schedule["axis"])
            if ctx.cooperative_reduction_program and ctx.reduction_schedule is not None
            else None
        )
        coords: tuple[str, ...] | None = None

        if len(axes) == len(output_axes):
            coords = tuple(
                "0" if axis == "1" else output_coords[index]
                for index, axis in enumerate(axes)
            )
        elif scheduled_reduction_axis is not None and len(axes) == len(output_axes) - 1:
            parallel_dims = tuple(
                index
                for index in range(len(output_axes))
                if index != scheduled_reduction_axis
            )

            if axes == tuple(output_axes[index] for index in parallel_dims):
                coords = tuple(
                    "0" if axis == "1" else output_coords[parallel_dim]
                    for axis, parallel_dim in zip(axes, parallel_dims)
                )
        elif len(axes) < len(output_axes):
            offset = len(output_axes) - len(axes)

            if _axes_compatible_suffix(axes, output_axes):
                coords = tuple(
                    "0" if axis == "1" else output_coords[index + offset]
                    for index, axis in enumerate(axes)
                )
            elif _axes_compatible_prefix(axes, output_axes):
                coords = tuple(
                    "0" if axis == "1" else output_coords[index]
                    for index, axis in enumerate(axes)
                )

        if coords is not None:
            if (
                ctx.reduce_axis is not None
                and ctx.reduce_index is not None
                and 0 <= ctx.reduce_axis < len(coords)
            ):
                coords = tuple(
                    ctx.reduce_index if index == ctx.reduce_axis else coord
                    for index, coord in enumerate(coords)
                )
            return coords

    if len(axes) == 1:
        return (
            ctx.reduce_index
            if ctx.reduce_axis == 0 and ctx.reduce_index
            else _axis_offset_expr(axes, 0, ctx.inner_index_expr, ctx.target),
        )

    coords = [
        _axis_offset_expr(axes, dim, ctx.inner_index_expr, ctx.target)
        for dim in range(len(axes))
    ]

    if (
        ctx.reduce_axis is not None
        and ctx.reduce_index is not None
        and 0 <= ctx.reduce_axis < len(coords)
    ):
        coords[ctx.reduce_axis] = ctx.reduce_index
    return tuple(coords)


def _axes_compatible_prefix(
    axes: tuple[str, ...], output_axes: tuple[str, ...]
) -> bool:
    return len(axes) <= len(output_axes) and all(
        axis == "1" or _same_axis_dim(axis, output_axes[index])
        for index, axis in enumerate(axes)
    )


def _axes_compatible_suffix(
    axes: tuple[str, ...], output_axes: tuple[str, ...]
) -> bool:
    if len(axes) > len(output_axes):
        return False

    offset = len(output_axes) - len(axes)

    return all(
        axis == "1" or _same_axis_dim(axis, output_axes[index + offset])
        for index, axis in enumerate(axes)
    )


def _same_axis_dim(lhs: str, rhs: str) -> bool:
    return lhs == rhs or _axis_dim_key(lhs) == _axis_dim_key(rhs)


def _axis_dim_key(value: str) -> str:
    return re.sub(r"tensor_\d+_size_", "tensor_size_", str(value))


def _dot_operand_coords(
    lhs_axes: tuple[str, ...],
    rhs_axes: tuple[str, ...],
    result_coords: tuple[str, ...],
    loop_var: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if len(lhs_axes) >= 2 and len(rhs_axes) >= 2:
        row = result_coords[0] if result_coords else "0"
        col = result_coords[1] if len(result_coords) > 1 else "0"

        return (row, loop_var), (loop_var, col)

    if len(lhs_axes) >= 2 and len(rhs_axes) == 1:
        row = result_coords[0] if result_coords else "0"

        return (row, loop_var), (loop_var,)

    if len(lhs_axes) == 1 and len(rhs_axes) >= 2:
        col = result_coords[0] if result_coords else "0"

        return (loop_var,), (loop_var, col)
    return (loop_var,), (loop_var,)


def _broadcast_coords(
    result_coords: tuple[str, ...],
    result_axes: tuple[str, ...],
    operand_axes: tuple[str, ...],
) -> tuple[str, ...]:
    if not operand_axes:
        return ()

    offset = len(result_axes) - len(operand_axes)
    coords: list[str] = []

    for index, axis in enumerate(operand_axes):
        result_index = index + offset

        if axis == "1" or result_index < 0 or result_index >= len(result_coords):
            coords.append("0")
        else:
            coords.append(result_coords[result_index])
    return tuple(coords)


def _view_base_coords(
    op: ssa.Operation, coords: tuple[str, ...], ctx: _EmitContext
) -> tuple[str, ...]:
    subscript = str(op.attrs.get("subscript", ""))

    if "None" not in subscript:
        return coords

    parts = [part.strip() for part in subscript.strip("()").split(",") if part.strip()]
    base_coords: list[str] = []
    coord_index = 0

    for part in parts:
        if part == "None":
            coord_index += 1
            continue

        if coord_index < len(coords):
            base_coords.append(coords[coord_index])

        coord_index += 1

    if not base_coords and coords:
        base_coords.append(coords[0])
    return tuple(base_coords)


def _emit_reduce(local: str, op: ssa.Operation, ctx: _EmitContext) -> str:
    operator = op.opcode[len("reduce.") :]
    axis = op.attrs.get("axis")
    axis = None if axis is None else int(axis)
    lower = "0"
    step = "1"
    loop_var = f"{local}_i"
    operand_axes = _value_axes(op.operands[0], ctx) if op.operands else ctx.output_axes
    normalized_axis = None

    if ctx.target.vector_value_semantics and (
        (ctx.vector_program and op.results[0].name in ctx.scheduled_reductions)
        or ctx.block_program
    ):
        operand = _emit_value(op.operands[0], ctx)
        expr = ctx.target.vector_reduce(operator, operand, 0)
        ctx.lines.append(ctx.target.local_decl(op.results[0].type, local, expr))

        return local

    if axis is None:
        upper = _product(operand_axes)
    else:
        normalized_axis = axis if axis >= 0 else axis + len(operand_axes)
        upper = str(
            op.attrs.get("extent")
            or (
                operand_axes[normalized_axis]
                if 0 <= normalized_axis < len(operand_axes)
                else _axis_extent(ctx, normalized_axis)
            )
        )

    result_type = op.results[0].type
    shape = (
        "(BLOCK,)"
        if ctx.target.vector_value_semantics
        and (axis is not None or _index_expr_is_vector(ctx.outer_index_expr, ctx))
        else "()"
    )
    result_type, init = _serial_reduction_init(op, result_type, ctx, shape)

    if _uses_mutable_scalar_slots(ctx.target):
        ctx.lines.extend(
            _mutable_scalar_decl_lines(ctx.target, result_type, local, init)
        )
        acc_expr = _mutable_scalar_read(ctx.target, local)
    else:
        ctx.lines.append(ctx.target.local_decl(result_type, local, init))
        acc_expr = local

    ctx.lines.append(ctx.target.loop_header(loop_var, lower, upper, step))
    inner_lines: list[str] = []
    inner = ctx.child(
        lines=inner_lines,
        memo={},
        reduce_axis=0 if normalized_axis is None else normalized_axis,
        reduce_index=loop_var,
        reduce_flattened=axis is None,
        index_expr=loop_var,
        inner_index_expr=loop_var,
        mask_expr=ctx.mask_expr if axis is not None else None,
        indent=ctx.indent + _indent_unit(ctx.target),
        local_suffix=_nested_local_suffix(ctx, local),
    )
    term = _emit_value(op.operands[0], inner)
    mask = _reduction_input_mask(
        op.operands[0], _reduction_value_coords(op.operands[0], inner), inner
    )

    if mask is not None:
        term = ctx.target.where(mask, term, init)

    update = ctx.target.reduce_update_typed(operator, acc_expr, term, result_type.dtype)
    inner_lines.append(
        _assign_scalar(
            ctx.target, local, update, mutable=_uses_mutable_scalar_slots(ctx.target)
        )
    )
    ctx.lines.extend(_indent_lines(inner_lines, ctx.target))

    if ctx.target.c_style_syntax:
        ctx.lines.append("}")
    return ctx.target.reduction_result(acc_expr, op.results[0].type)


def _prepare_scalar_carry_analysis(operations, ctx):
    """Plan live carry initializers before any producer effects are emitted."""
    if not ctx.target.c_style_syntax or ctx.target.vector_value_semantics:
        return

    if not any(
        op.opcode == "scf.for"
        and any(
            value.type.shape and len(value.type.shape) < len(ctx.output_axes)
            for value in op.results
        )
        for op in ctx.operations.values()
    ):
        return

    pending = [op for op in operations if _is_top_level_effect(op)]
    seen = set()
    loops = []

    while pending:
        op = pending.pop()

        if id(op) in seen:
            continue

        seen.add(id(op))

        if op.opcode in {"dtype.of", "shape.dim", "tensor.stride"}:
            continue

        if op.opcode == "scf.for":
            loops.append(op)

        pending.extend(
            ctx.operations[name]
            for name in _operation_value_references(op)
            if name in ctx.operations
        )
        pending.extend(
            inner
            for region in op.regions
            for inner in region.operations
            if inner.opcode == "scf.yield" or _is_top_level_effect(inner)
        )

    if loops:
        ctx.scalar_carry_analysis = ScalarCarryProjectionAnalysis(
            ctx.program, _is_top_level_effect, live_operations=seen
        )

        for op in loops:
            ctx.scalar_carry_analysis.for_loop(op, tuple(map(str, ctx.output_axes)))


def _scalar_loop_carry_coordinates(op, ctx):
    if not ctx.target.c_style_syntax or ctx.target.vector_value_semantics:
        return {}

    if not any(
        value.type.shape and len(value.type.shape) < len(ctx.output_axes)
        for value in op.results
    ):
        return {}

    if ctx.scalar_carry_analysis is None:
        ctx.scalar_carry_analysis = ScalarCarryProjectionAnalysis(
            ctx.program, _is_top_level_effect
        )

    projections = ctx.scalar_carry_analysis.for_loop(
        op, tuple(map(str, ctx.output_axes))
    )
    coordinates = ctx.coordinate_exprs or _current_coords(ctx.output_axes, ctx)

    return {
        name: tuple("0" if axis is None else coordinates[axis] for axis in projection)
        for name, projection in projections.items()
    }


def _projected_value_coordinates(name, ctx):
    if (
        ctx.binding_coordinate_constraints
        and name in ctx.binding_coordinate_constraints
    ):
        return ctx.binding_coordinate_constraints[name]

    if ctx.scalar_carry_analysis is None:
        return None

    projection = ctx.scalar_carry_analysis.for_value(
        name, tuple(map(str, ctx.output_axes))
    )

    if projection is None:
        return None

    coordinates = ctx.coordinate_exprs or _current_coords(ctx.output_axes, ctx)

    return tuple("0" if axis is None else coordinates[axis] for axis in projection)


def _scalar_carry_context(ctx, type_, coordinates, suffix):
    axes = tuple(map(str, type_.shape))
    linear = _linearized_index(coordinates, axes)

    return ctx.child(
        memo={
            name: expression
            for name, expression in ctx.memo.items()
            if not _value_axes(name, ctx)
            or (
                _axes_compatible_suffix(_value_axes(name, ctx), axes)
                and ctx.scalar_value_coordinates.get(name)
                == _broadcast_coords(coordinates, axes, _value_axes(name, ctx))
            )
        },
        output_axes=axes,
        coordinate_exprs=coordinates,
        index_expr=linear,
        inner_index_expr=linear,
        row_expr=coordinates[0] if len(coordinates) > 1 else None,
        col_expr=coordinates[1] if len(coordinates) > 1 else None,
        local_suffix=_nested_local_suffix(ctx, suffix),
    )


def _emit_scf_for(local: str, op: ssa.Operation, ctx: _EmitContext) -> str | None:
    if ctx.native_block_program:
        fused = ctx.target.emit_reduction_loop(local, op, ctx)

        if fused is not None:
            return fused

    lower = _emit_loop_bound(op.operands[0], ctx)
    upper = _emit_loop_bound(op.operands[1], ctx)
    step = _emit_loop_bound(op.operands[2], ctx)
    iter_attrs = tuple(op.attrs.get("iter_args", ()))
    carry_coordinates = _scalar_loop_carry_coordinates(op, ctx)
    binding_coordinate_constraints = {
        **(ctx.binding_coordinate_constraints or {}),
        **carry_coordinates,
    }
    ctx.binding_coordinate_constraints = binding_coordinate_constraints
    result_names = tuple(result.name for result in op.results)
    loop_locals: dict[str, str] = {}
    result_locals: dict[str, str] = {}

    for result, attr, value in zip(result_names, iter_attrs, op.results):
        initial_name = str(attr["initial"])

        if result in carry_coordinates:
            coordinates = carry_coordinates[result]
            init = _emit_element(
                initial_name,
                coordinates,
                _scalar_carry_context(ctx, value.type, coordinates, result + "_init"),
            )
        else:
            init = _emit_value(initial_name, ctx)

        if (
            ctx.target.vector_value_semantics
            and ctx.mask_expr is not None
            and ctx.target.needs_block_init(initial_name, value, ctx)
        ):
            dtype = _loop_initializer_dtype(initial_name, ctx)
            init = ctx.target.loop_initializer("(BLOCK,)", init, dtype)
        elif (
            ctx.target.vector_value_semantics
            and ctx.block_program
            and ctx.target.needs_block_init(initial_name, value, ctx)
        ):
            dtype = _loop_initializer_dtype(initial_name, ctx)
            shape = ctx.target.block_shape(tuple(str(dim) for dim in value.type.shape))
            init = ctx.target.loop_initializer(shape, init, dtype)

        result_local = _local_symbol(result, ctx)
        result_locals[result] = result_local

        if _uses_mutable_scalar_slots(ctx.target):
            ctx.lines.extend(
                _mutable_scalar_decl_lines(ctx.target, value.type, result_local, init)
            )
            result_expr = _mutable_scalar_read(ctx.target, result_local)
        else:
            ctx.lines.append(ctx.target.local_decl(value.type, result_local, init))
            result_expr = result_local

        ctx.memo[result] = result_expr

        if ctx.target.c_style_syntax and not ctx.target.vector_value_semantics:
            ctx.scalar_value_coordinates[result] = carry_coordinates.get(
                result, _current_coords(tuple(map(str, value.type.shape)), ctx)
            )

        loop_locals[str(attr["block_arg"])] = result_expr
        loop_locals[result] = result_expr

    loop_var = f"{local}_i"
    induction = str(op.attrs.get("induction", "%iv"))
    loop_bindings = dict(ctx.bindings or {})
    loop_bindings[induction] = loop_var
    loop_bindings.update(loop_locals)
    vector_bindings = set(ctx.vector_bindings)

    for attr, value in zip(iter_attrs, op.results):
        block_arg = str(attr["block_arg"])

        if (
            ctx.target.vector_value_semantics
            and ctx.reduce_index is None
            and value.type.kind == "tensor"
            and len(value.type.shape) == 1
        ):
            vector_bindings.add(block_arg)
        else:
            vector_bindings.discard(block_arg)

    region = op.regions[0]
    inner_defined = {
        induction,
        *(str(attr["block_arg"]) for attr in iter_attrs),
        *(arg.name for arg in region.args),
    }

    def _collect_region_refs(block):
        refs = []
        for inner in block.operations:
            for operand in inner.operands:
                refs.append(operand)
            for sub in inner.regions:
                inner_defined.update(arg.name for arg in sub.args)
                refs.extend(_collect_region_refs(sub))
            for res in inner.results:
                inner_defined.add(res.name)
        return refs

    hoisted_seen: set[str] = set()
    hoist_stack = [
        ref
        for ref in _collect_region_refs(region)
        if ref not in inner_defined and ref not in ctx.memo
    ]
    hoist_targets: list[str] = []
    while hoist_stack:
        cur = hoist_stack.pop()
        if cur in hoisted_seen or cur in inner_defined or cur in ctx.memo:
            continue
        hoisted_seen.add(cur)
        cur_def = ctx.operations.get(cur)
        if cur_def is None:
            continue
        if cur_def.opcode in {"scf.for", "scf.if"}:
            hoist_targets.append(cur)
        else:
            for operand in cur_def.operands:
                if operand not in hoisted_seen and operand not in inner_defined:
                    hoist_stack.append(operand)

    for target_name in reversed(hoist_targets):
        if target_name not in ctx.memo:
            _emit_value(target_name, ctx)

    ctx.lines.append(ctx.target.loop_header(loop_var, lower, upper, step))
    body_lines: list[str] = []
    body = ctx.child(
        lines=body_lines,
        memo=dict(ctx.memo),
        bindings=loop_bindings,
        binding_coordinate_constraints=binding_coordinate_constraints,
        vector_bindings=frozenset(vector_bindings),
        local_suffix=_nested_local_suffix(ctx, local),
    )
    yields: tuple[str, ...] = ()

    for inner_op in region.operations:
        if inner_op.opcode == "scf.yield":
            yields = inner_op.operands
            continue

        if _is_top_level_effect(inner_op):
            _emit_operation(inner_op, body)

    # Materialize multi-result control flow once before projecting its yields.
    for yielded in yields:
        producer = ctx.operations.get(yielded)

        if (
            producer is not None
            and producer.opcode == "scf.if"
            and len(producer.results) > 1
        ):
            _emit_value(yielded, body)

    next_locals: list[tuple[str, str]] = []

    for result, yielded, value in zip(result_names, yields, op.results):
        next_local = _local_symbol(f"%next_{result[1:]}", body)

        if result in carry_coordinates:
            coordinates = carry_coordinates[result]
            carry_body = _scalar_carry_context(
                body, value.type, coordinates, result + "_yield"
            )
            next_value = _emit_element(yielded, coordinates, carry_body)
        else:
            next_value = _emit_value(yielded, body)

        body_lines.append(body.target.local_decl(value.type, next_local, next_value))
        next_locals.append((result, next_local))

    for result, next_local in next_locals:
        body_lines.append(
            _assign_scalar(
                ctx.target,
                result_locals.get(result, _local_symbol(result, ctx)),
                next_local,
                mutable=_uses_mutable_scalar_slots(ctx.target),
            )
        )

    ctx.lines.extend(_indent_lines(body_lines, ctx.target))

    if ctx.target.c_style_syntax:
        ctx.lines.append("}")
    return ctx.memo.get(result_names[0]) if result_names else None


def _loop_initializer_dtype(initial_name: str, ctx: _EmitContext) -> str:
    return ctx.target.value_dtype(_resolve_dtype(initial_name, ctx).sample)


def _emit_loop_bound(name: str, ctx: _EmitContext) -> str:
    op = ctx.operations.get(name)

    if op is not None and op.opcode == "arith.constant":
        return ctx.target.literal(op.attrs.get("value"))
    return _emit_value(name, ctx)


def _emit_scf_if_statement(op: ssa.Operation, ctx: _EmitContext) -> None:
    _emit_if_regions(op, _emit_value(op.operands[0], ctx), ctx)


def _emit_if_regions(op, condition, ctx, emit_yields=None):
    """Emit each selected region's effects once, then consume its yield slots."""
    ctx.lines.append(_if_header(condition, ctx.target))

    for region_index, region in enumerate(op.regions[:2]):
        if region_index == 1:
            ctx.lines.append("} else {" if ctx.target.c_style_syntax else "else:")

        lines: list[str] = []
        child = ctx.child(
            lines=lines,
            memo=dict(ctx.memo),
            local_suffix=_nested_local_suffix(ctx, f"if_{region.name}"),
        )
        yields = ()

        for inner_op in region.operations:
            if inner_op.opcode == "scf.yield":
                yields = inner_op.operands
                continue

            if _is_top_level_effect(inner_op):
                _emit_operation(inner_op, child)

        if emit_yields is not None:
            emit_yields(yields, child)

        ctx.lines.extend(
            _indent_lines(lines or _empty_block_lines(ctx.target), ctx.target)
        )

    if ctx.target.c_style_syntax:
        ctx.lines.append("}")


def _emit_scf_if_results(op: ssa.Operation, ctx: _EmitContext) -> None:
    projected = {
        result.name: _projected_value_coordinates(result.name, ctx)
        for result in op.results
    }
    condition_axes = _value_axes(op.operands[0], ctx)
    coordinates = {
        result.name: projected[result.name]
        if projected[result.name] is not None
        else _current_coords(tuple(map(str, result.type.shape)), ctx)
        for result in op.results
    }
    has_projection = any(value is not None for value in projected.values())
    condition_groups = {}

    for index, result in enumerate(op.results):
        condition_coords = (
            _broadcast_coords(
                coordinates[result.name],
                tuple(map(str, result.type.shape)),
                condition_axes,
            )
            if condition_axes and has_projection
            else None
        )
        condition_groups.setdefault(condition_coords, []).append(index)

    if condition_axes and has_projection and _is_top_level_effect(op):
        if set(condition_groups) != {_current_coords(condition_axes, ctx)}:
            raise ValueError(
                "Effectful tensor conditions cannot change their execution coordinates."
            )

    result_locals: dict[str, str] = {}

    for result in op.results:
        local = _local_symbol(result.name, ctx)
        result_locals[result.name] = local
        init = _zero_value(result.type, ctx.target)

        if result.type.dtype is None:
            init = ctx.target.cast_like("0", _resolve_dtype(result.name, ctx).sample)

        if _uses_mutable_scalar_slots(ctx.target):
            ctx.lines.extend(
                _mutable_scalar_decl_lines(ctx.target, result.type, local, init)
            )
            ctx.memo[result.name] = _mutable_scalar_read(ctx.target, local)
        else:
            if ctx.target.c_style_syntax or len(op.regions) < 2:
                ctx.lines.append(ctx.target.local_decl(result.type, local, init))

            ctx.memo[result.name] = local

        if ctx.target.c_style_syntax and not ctx.target.vector_value_semantics:
            ctx.scalar_value_coordinates[result.name] = coordinates[result.name]

    for condition_coords, indices in condition_groups.items():
        if condition_coords is None:
            condition = _emit_value(op.operands[0], ctx)
        else:
            condition_ctx = _scalar_carry_context(
                ctx,
                ctx.value_types[op.operands[0]],
                condition_coords,
                op.results[indices[0]].name + "_condition",
            )
            condition = _emit_element(op.operands[0], condition_coords, condition_ctx)

        def emit_yields(yields, child):
            for index in indices:
                result = op.results[index]
                coords = projected[result.name]
                value = (
                    _emit_value(yields[index], child)
                    if coords is None
                    else _emit_element(
                        yields[index],
                        coords,
                        _scalar_carry_context(child, result.type, coords, result.name),
                    )
                )
                child.lines.append(
                    _assign_scalar(
                        ctx.target,
                        result_locals[result.name],
                        value,
                        mutable=_uses_mutable_scalar_slots(ctx.target),
                    )
                )

        _emit_if_regions(op, condition, ctx, emit_yields)


def _scf_if_expr(op: ssa.Operation, ctx: _EmitContext) -> str:
    condition = _emit_value(op.operands[0], ctx)

    if len(op.regions) == 1:
        then_value = _region_yield(op.regions[0], ctx)

        return ctx.target.where(condition, then_value, ctx.target.literal(0.0))

    then_region, else_region = op.regions[:2]
    then_value = _region_yield(then_region, ctx)
    else_value = _region_yield(else_region, ctx)

    return ctx.target.where(condition, then_value, else_value)


def _element_if_condition(op, result_index, coords, ctx):
    axes = tuple(map(str, op.results[result_index].type.shape))
    condition_coords = _broadcast_coords(coords, axes, _value_axes(op.operands[0], ctx))

    return _emit_element(op.operands[0], condition_coords, ctx)


def _scf_if_element(
    op: ssa.Operation, result_index: int, coords: tuple[str, ...], ctx: _EmitContext
) -> str:
    if not ctx.target.vector_value_semantics:
        return _scf_if_element_control_flow(op, result_index, coords, ctx)

    condition = _element_if_condition(op, result_index, coords, ctx)

    if len(op.regions) == 1:
        then_value = _region_yield(
            op.regions[0], ctx, result_index=result_index, coords=coords
        )

        return ctx.target.where(condition, then_value, ctx.target.literal(0.0))

    then_region, else_region = op.regions[:2]
    then_value = _region_yield(
        then_region, ctx, result_index=result_index, coords=coords
    )
    else_value = _region_yield(
        else_region, ctx, result_index=result_index, coords=coords
    )

    return ctx.target.where(condition, then_value, else_value)


def _scf_if_element_control_flow(
    op: ssa.Operation, result_index: int, coords: tuple[str, ...], ctx: _EmitContext
) -> str:
    result = op.results[result_index]
    local = f"{_local_symbol(result.name, ctx)}_if_{len(ctx.lines)}"
    init = _zero_value(result.type, ctx.target)

    if result.type.dtype is None:
        init = ctx.target.cast_like("0", _resolve_dtype(result.name, ctx).sample)

    mutable = _uses_mutable_scalar_slots(ctx.target)

    if mutable:
        ctx.lines.extend(
            _mutable_scalar_decl_lines(ctx.target, result.type, local, init)
        )
        result_expr = _mutable_scalar_read(ctx.target, local)
    else:
        ctx.lines.append(ctx.target.local_decl(result.type, local, init))
        result_expr = local

    condition = _element_if_condition(op, result_index, coords, ctx)

    def emit_yields(yields, child):
        if yields:
            yielded = yields[result_index]
            value = (
                _emit_element(yielded, coords, child)
                if yielded.startswith("%")
                else _emit_value(yielded, child)
            )
            child.lines.append(
                _assign_scalar(ctx.target, local, value, mutable=mutable)
            )

    _emit_if_regions(op, condition, ctx, emit_yields)

    return result_expr


def _region_yield(
    region: ssa.Block,
    ctx: _EmitContext,
    *,
    result_index: int = 0,
    coords: tuple[str, ...] | None = None,
) -> str:
    lines: list[str] = []
    child = ctx.child(
        lines=lines,
        memo=dict(ctx.memo),
        local_suffix=_nested_local_suffix(ctx, f"expr_{region.name}"),
    )
    yielded = None

    for op in region.operations:
        if op.opcode == "scf.yield":
            yielded = op.operands[result_index] if op.operands else None
            continue

        if _is_top_level_effect(op):
            _emit_operation(op, child)

    if yielded is None:
        ctx.lines.extend(lines)

        return ctx.target.literal(0.0)

    value = (
        _emit_element(yielded, coords, child)
        if coords is not None and yielded.startswith("%")
        else _emit_value(yielded, child)
    )
    ctx.lines.extend(lines)

    return value


def _tensor_value(name: str, ctx: _EmitContext) -> str:
    info = ctx.tensor_infos.get(name, _TensorInfo(name=name))

    if info.attrs is not None and info.attrs.get("source_ndim") == 0 and info.shape:
        return _load_tensor_at(name, _current_coords(_value_axes(name, ctx), ctx), ctx)

    if info.ndim == 0:
        if _is_bool_scalar_value(name, ctx) and ctx.target.tir_value_semantics:
            return f"({name} != 0)"
        return name

    if ctx.reduce_axis == 1:
        red = ctx.reduce_index or "col"
        axes = _value_axes(name, ctx)

        if len(axes) >= 2:
            row = ctx.row_expr or ctx.index_expr

            return _load_tensor(name, f"({row}) * ({axes[1]}) + ({red})", ctx)

        if name != ctx.output:
            return _load_tensor(name, red, ctx.child(mask_expr=None))
        return _load_tensor(name, ctx.row_expr or ctx.index_expr, ctx)

    if ctx.reduce_axis == 0:
        return _load_tensor(name, ctx.reduce_index or "i", ctx)
    return _load_tensor(name, _default_tensor_index(name, ctx), ctx)


def _load_tensor(
    name: str,
    view_index: str,
    ctx: _EmitContext,
    *,
    extract_indices: tuple[str, ...] = (),
    value_coords: tuple[str, ...] = (),
) -> str:
    info = ctx.tensor_infos.get(name)
    source_index = _target_index_expr(
        ctx.target,
        _source_index_for_value(
            info,
            view_index,
            ctx,
            level=_dtype_level(name, ctx),
            extract_indices=extract_indices,
            value_coords=value_coords,
        ),
    )
    source_index = _materialize_index_expr(source_index, ctx)
    base_mask = _load_base_mask(source_index, ctx)
    mask = _combined_mask(
        ctx.target,
        base_mask,
        info,
        view_index,
        ctx=ctx,
        extract_indices=extract_indices,
        value_coords=value_coords,
    )
    simplified = _flat_elementwise_mask(
        info, ctx, view_index, base_mask, level=_dtype_level(name, ctx)
    )

    if simplified is not None:
        mask = simplified

    return _masked_load(name, source_index, mask, info, ctx)


def _load_base_mask(source_index: str, ctx: _EmitContext) -> str | None:
    if not ctx.target.vector_value_semantics:
        return None

    mask = ctx.mask_expr

    if mask is None or not _index_expr_is_vector(source_index, ctx):
        return None
    return mask


def _index_expr_is_vector(source_index: str, ctx: _EmitContext) -> bool:
    symbols = _expression_symbols(source_index)

    return bool(
        ctx.target.index_name in symbols
        or "offsets" in symbols
        or "tl.arange(" in source_index
    )


def _load_source_tensor(name: str, indices: tuple[str, ...], ctx: _EmitContext) -> str:
    info = ctx.tensor_infos.get(name)
    level = _dtype_level(name, ctx)
    source_index = _target_index_expr(ctx.target, _source_linear_index(info, indices))

    if len(indices) == 1:
        source_index = _flat_elementwise_source_coord(
            source_index, info, ctx, level
        )
        collapsed = _flat_elementwise_source_index(indices[0], info, ctx, level)

        if collapsed != indices[0]:
            # The bound check is written against the tile address; reuse the
            # collapsed flat index so the division disappears from the mask
            # too, leaving the compiler free to drop the index CSE locals.
            indices = (collapsed,)

    base_mask = (
        _load_base_mask(source_index, ctx)
        if ctx.target.vector_value_semantics
        else ctx.mask_expr
    )
    mask = _source_bounds_mask(info, indices, base_mask=base_mask)

    return _masked_load(name, source_index, mask, info, ctx)


def _source_linear_index(info: _TensorInfo | None, indices: tuple[str, ...]) -> str:
    strides = _source_strides(info)
    terms = []

    for dim, index in enumerate(indices):
        stride = strides[dim] if dim < len(strides) else "1"
        terms.append(
            f"({index})" if _is_one_expr(stride) else f"({index}) * ({stride})"
        )
    return " + ".join(terms) if terms else "0"


def _source_bounds_mask(
    info: _TensorInfo | None,
    indices: tuple[str, ...],
    *,
    base_mask: str | None,
) -> str | None:
    checks = []

    if base_mask:
        checks.append(base_mask)

    shape = () if info is None else info.source_shape

    for dim, index in enumerate(indices):
        if dim < len(shape):
            checks.extend((f"({index}) >= 0", f"({index}) < ({shape[dim]})"))

    if not checks:
        return None
    return _simplify_mask(" & ".join(f"({check})" for check in checks))


def _load_other(info: _TensorInfo | None):
    if info is None or info.attrs is None:
        return 0.0

    value = info.attrs.get("other")

    return 0.0 if value is None else value


def _source_index(info: _TensorInfo | None, view_index: str) -> str:
    if info is None or not info.view_linear_offset:
        return view_index

    expr = info.view_linear_offset

    if expr == "index":
        return view_index
    return _replace_index_symbol(expr, view_index)


def _template_with_extract_indices(
    info: _TensorInfo | None,
    template: Mapping[str, Any],
    extract_indices: tuple[str, ...],
    value_coords: tuple[str, ...],
) -> tuple[Mapping[str, Any], bool]:
    if all(_is_zero_expr(index) for index in extract_indices):
        return template, False

    template_uses_extract_indices = any(
        f"extract_0_{index}" in str(template) for index in range(len(extract_indices))
    )

    if template_uses_extract_indices:
        return template, False

    offsets = tuple(str(offset) for offset in template.get("offsets", ()))
    attrs = {} if info is None or info.attrs is None else info.attrs
    levels = attrs.get("dtype_target_dims", ())
    level = int(template.get("level", 0))
    dimensions = tuple(str(dim) for dim in levels[level]) if level < len(levels) else ()
    source_coords = (*extract_indices, *value_coords)

    if (
        "layout_operations" not in attrs
        or set(attrs["layout_operations"]) - {"tile"}
        or attrs.get("custom_tiling")
        or len(levels) != 1
        or template.get("jagged")
        or dimensions != tuple(str(dim) for dim in range(len(offsets)))
        or len(source_coords) != len(offsets)
    ):
        return template, False

    return (
        {
            **template,
            "offsets": source_coords,
            "extract_override": True,
            "mask": _source_bounds_mask(info, source_coords, base_mask=None) or "True",
        },
        True,
    )


def _template_coords(
    shape: tuple[str, ...],
    view_index: str,
    ctx: _EmitContext,
    value_coords: tuple[str, ...],
    info: "_TensorInfo | None" = None,
) -> tuple[str, ...]:
    """Coordinates to substitute into an access template.

    A vector reduction program already holds the tile coordinates as
    ``(row, offsets)``.  Decoding the linear view index again would
    re-introduce a runtime division/modulo per element; reuse the tile
    coordinates whenever the template describes exactly that tile.
    """
    if (
        ctx.vector_program
        and ctx.coordinate_exprs
        and ctx.reduction_schedule is not None
        and len(shape) == len(ctx.coordinate_exprs)
    ):
        # ``value_coords`` are decoded from the linear index; the program's own
        # tile coordinates describe the same tile without the division.  The
        # index may already have been replaced by its CSE local
        # (``nt_inner_index``), so compare against the tile's linear index.
        tile_index = _linearized_index(ctx.coordinate_exprs, shape)

        if _strip_redundant_parens(view_index) == _strip_redundant_parens(tile_index):
            return ctx.coordinate_exprs

    if len(value_coords) == len(shape):
        # The caller already holds the tile coordinates (with any reduction
        # loop variable substituted in); reuse them instead of re-decoding the
        # linear view index, which would drop the reduction coordinate.
        return value_coords

    output_axes = (
        tuple(str(axis) for axis in _value_axes(info.name, ctx))
        if info is not None
        else tuple(str(axis) for axis in ctx.output_axes)
    )

    if (
        not ctx.block_program
        and not ctx.vector_program
        and len(shape) == len(output_axes)
        and all(
            _strip_redundant_parens(dim) == _strip_redundant_parens(output_axis)
            for dim, output_axis in zip(shape, output_axes)
        )
    ):
        # The template describes exactly the program's value tile, so its
        # coordinates are the tile coordinates the program already holds.
        # Decoding the linear view index instead re-derives every coordinate
        # with a division, and a unit-extent axis decodes to a division that is
        # statically zero.
        return _current_coords(output_axes, ctx)

    return _coords_from_linear(view_index, shape, ctx.target)


def _source_index_for_value(
    info: _TensorInfo | None,
    view_index: str,
    ctx: _EmitContext,
    *,
    level: int,
    extract_indices: tuple[str, ...] = (),
    value_coords: tuple[str, ...] = (),
) -> str:
    template = _access_template(info, level)

    if template is None:
        return _source_index(info, view_index)

    shape = tuple(str(dim) for dim in template.get("shape", ())) or _tensor_axes(
        info, fallback=ctx.output_axes
    )
    coords = _template_coords(shape, view_index, ctx, value_coords, info=info)

    if extract_indices:
        overridden_template = _template_with_extract_indices(
            info, template, extract_indices, value_coords
        )
        template = overridden_template[0]

        if overridden_template[1]:
            coords = (*extract_indices, *coords[len(extract_indices) :])

    replacements = {"outer_index": ctx.outer_index_expr}
    replacements.update({f"value_{index}": coord for index, coord in enumerate(coords)})
    replacements.update(_jagged_extent_replacements(ctx))

    for index, value in enumerate(extract_indices):
        replacements[f"extract_0_{index}"] = value

    replacements.update(_jagged_runtime_replacements(template, replacements, ctx))

    split_index = _source_index_from_offsets(info, template, replacements, ctx)

    if split_index is not None:
        result = _add_jagged_base_offset(split_index, template, replacements)
    else:
        result = _add_jagged_base_offset(
            _replace_symbols(str(template.get("linear_offset", view_index)), replacements),
            template,
            replacements,
        )

    return _flat_elementwise_source_index(result, info, ctx, level)


def _jagged_runtime_replacements(
    template: Mapping[str, Any],
    replacements: Mapping[str, str],
    ctx: _EmitContext,
) -> dict[str, str]:
    jagged = template.get("jagged")

    if not isinstance(jagged, Mapping):
        return {}

    offsets_param = str(jagged["offsets_param"])
    batch_offset = _target_index_expr(
        ctx.target,
        _replace_symbols(str(jagged["batch_offset"]), replacements),
    )
    seq_start = ctx.target.load(
        offsets_param,
        batch_offset,
        mask=ctx.mask_expr if ctx.target.vector_value_semantics else None,
        other=0,
    )
    seq_end = ctx.target.load(
        offsets_param,
        f"({batch_offset}) + 1",
        mask=ctx.mask_expr if ctx.target.vector_value_semantics else None,
        other=0,
    )

    return {
        str(jagged["seq_start"]): seq_start,
        str(jagged["seq_len"]): f"(({seq_end}) - ({seq_start}))",
    }


def _jagged_extent_replacements(ctx: _EmitContext) -> dict[str, str]:
    replacements = {}

    for info in ctx.tensor_infos.values():
        attrs = info.attrs or {}
        seq_len = attrs.get("jagged_seq_len_param")
        max_seq_len = attrs.get("jagged_max_seq_len_param")

        if seq_len and max_seq_len:
            replacements[str(seq_len)] = str(max_seq_len)
    return replacements


def _add_jagged_base_offset(
    index: str,
    template: Mapping[str, Any],
    replacements: Mapping[str, str],
) -> str:
    jagged = template.get("jagged")

    if not isinstance(jagged, Mapping):
        return index

    seq_start = replacements.get(str(jagged["seq_start"]))

    if seq_start is None:
        return index

    stride = _replace_symbols(str(jagged["stride"]), replacements)
    base = seq_start if _is_one_expr(stride) else f"({seq_start}) * ({stride})"

    return f"({index}) + ({base})"


def _source_index_from_offsets(
    info: _TensorInfo | None,
    template: Mapping[str, Any],
    replacements: Mapping[str, str],
    ctx: _EmitContext,
) -> str | None:
    if ctx.target.vector_value_semantics and not template.get("extract_override"):
        return None

    offsets = tuple(str(offset) for offset in template.get("offsets", ()))

    if not offsets:
        return None

    strides = (
        ("1",) * len(offsets)
        if ctx.layout_contiguous
        else _source_strides(info, prefer_default=False)
    )

    if len(strides) < len(offsets):
        return None

    terms: list[str] = []

    for dim, (offset, stride) in enumerate(zip(offsets, strides)):
        offset_expr = _target_index_expr(
            ctx.target, _replace_symbols(offset, replacements)
        )
        offset_expr = _materialize_index_expr(offset_expr, ctx, threshold=48)
        stride_expr = _target_index_expr(ctx.target, stride)

        if _is_zero_expr(offset_expr):
            continue

        if _is_one_expr(stride_expr):
            terms.append(offset_expr)
        else:
            terms.append(f"({offset_expr}) * ({stride_expr})")

    if not terms:
        return "0"
    return " + ".join(terms)


def _store_mask(
    target: _Target,
    base: str | None,
    info: _TensorInfo | None,
    view_index: str,
    *,
    ctx: _EmitContext,
    level: int | None = None,
    extract_indices: tuple[str, ...] = (),
) -> str | None:
    if target.tir_value_semantics:
        template_mask = _mask_from_template_offsets(info, view_index, ctx)
        masks = []

        if base:
            masks.append(_target_index_expr(target, base))

        if template_mask:
            masks.append(template_mask)
        elif info is not None and info.view_mask and info.view_mask != "True":
            masks.append(
                _target_index_expr(
                    target, _replace_index_symbol(info.view_mask, view_index)
                )
            )

        if masks:
            return _simplify_mask(" & ".join(f"({mask})" for mask in masks))
    return _combined_mask(
        target,
        base,
        info,
        view_index,
        ctx=ctx,
        level=level,
        extract_indices=extract_indices,
    )


def _mask_from_template_offsets(
    info: _TensorInfo | None,
    view_index: str,
    ctx: _EmitContext,
) -> str | None:
    template = _access_template(
        info, _dtype_level(info.name, ctx) if info is not None else 0
    )

    if template is None or info is None:
        return None

    offsets = tuple(str(offset) for offset in template.get("offsets", ()))
    source_shape = tuple(str(axis) for axis in info.source_shape if str(axis))

    if not offsets or len(source_shape) < len(offsets):
        return None

    shape = tuple(str(dim) for dim in template.get("shape", ())) or ctx.output_axes
    coords = _template_coords(shape, view_index, ctx, (), info=info)
    replacements = {"outer_index": ctx.outer_index_expr}
    replacements.update({f"value_{index}": coord for index, coord in enumerate(coords)})
    replacements.update(_jagged_extent_replacements(ctx))
    replacements.update(_jagged_runtime_replacements(template, replacements, ctx))
    checks: list[str] = []

    for offset, dim in zip(offsets, source_shape):
        offset_expr = _target_index_expr(
            ctx.target, _replace_symbols(offset, replacements)
        )
        offset_expr = _materialize_index_expr(offset_expr, ctx, threshold=48)

        if len(offsets) == 1:
            # A flat tile accesses a contiguous source through
            # ``(index // T) * T + index % T``; checking the tile's own flat
            # index keeps the division out of the mask as well.
            offset_expr = _flat_elementwise_source_index(
                offset_expr, info, ctx, _dtype_level(info.name, ctx)
            )

        dim_expr = _replace_symbols(dim, replacements)
        checks.append(f"(({offset_expr}) >= 0)")
        checks.append(f"(({dim_expr}) > ({offset_expr}))")

    if not checks:
        return None
    return " & ".join(checks)


def _source_strides(
    info: _TensorInfo | None, *, prefer_default: bool = False
) -> tuple[str, ...]:
    if info is None:
        return ()

    source_shape = tuple(str(axis) for axis in info.source_shape if str(axis))

    if prefer_default and source_shape:
        return _default_strides(source_shape)

    strides = tuple(str(stride) for stride in info.source_strides if str(stride))

    if strides:
        return strides

    if source_shape:
        return _default_strides(source_shape)

    axes = tuple(str(axis) for axis in info.shape if str(axis))

    return _default_strides(axes)


def _buffer_storage_extent(info: _TensorInfo, *, fallback: str) -> str:
    values_numel = (info.attrs or {}).get("jagged_values_numel_param")

    if values_numel:
        return str(values_numel)

    shape = _source_axes(info, fallback=())
    strides = _source_strides(info)

    if not shape or len(shape) != len(strides):
        return fallback

    # A statically unit dimension contributes zero to the storage extent.
    # Dropping the term also avoids referring to a stride that the compiler
    # deliberately omits from the launch ABI (unit dimensions have no
    # meaningful stride), which otherwise leaves an undefined symbol in
    # backends that render explicit buffer extents, such as TileLang.
    terms = [
        f"(({dim}) - 1) * ({stride})"
        for dim, stride in zip(shape, strides)
        if not _is_one_expr(str(dim))
    ]

    return "1 + " + " + ".join(terms) if terms else "1"


def _combined_mask(
    target: _Target,
    base: str | None,
    info: _TensorInfo | None,
    view_index: str,
    *,
    ctx: _EmitContext | None = None,
    level: int | None = None,
    extract_indices: tuple[str, ...] = (),
    value_coords: tuple[str, ...] = (),
) -> str | None:
    masks = []

    if base:
        masks.append(_target_index_expr(target, base))

    template = None

    if ctx is not None:
        dtype_level = (
            _dtype_level(info.name, ctx)
            if level is None and info is not None
            else int(level or 0)
        )
        template = _access_template(info, dtype_level)

        if template is not None and extract_indices:
            overridden_template = _template_with_extract_indices(
                info, template, extract_indices, value_coords
            )

            if overridden_template[1]:
                template = overridden_template[0]

        if template is not None:
            shape = (
                tuple(str(dim) for dim in template.get("shape", ())) or ctx.output_axes
            )
            coords = _template_coords(shape, view_index, ctx, value_coords, info=info)

            if (
                base
                and not extract_indices
                and ctx.vector_program
                and ctx.coordinate_exprs
                and ctx.reduction_schedule is not None
                and coords == ctx.coordinate_exprs
            ):
                # A whole-tile access: the program mask already bounds every
                # coordinate of the tile, so the per-dimension template checks
                # are redundant.  Clearing them removes a dozen integer
                # comparisons and divisions from each element.
                #
                # The program mask must therefore bound the tile by the real
                # source extent, not by the (possibly wider) block width.  The
                # row-vector reduction emitter guarantees that when it builds
                # its batched-row mask.
                return masks[0]
            # A rank-one source that the layout never indexes by the row
            # coordinate (``gamma.tile((hidden,))`` broadcast through
            # ``expand((1, -1))``) has a purely spurious ``outer_index`` in
            # its bounds mask: its own row extent is one.  Substituting zero
            # keeps the mask one-dimensional, which row-batched reductions
            # need in order to broadcast it against a rank-one pointer.
            outer_symbol = ctx.outer_index_expr
            offset_terms = tuple(str(offset) for offset in template.get("offsets", ()))

            if (
                info is not None
                and int(info.attrs.get("source_ndim", info.ndim) or 0) == 1
                and offset_terms
                and not any("outer_index" in term for term in offset_terms)
            ):
                outer_symbol = "0"

            replacements = {"outer_index": outer_symbol}
            replacements.update(
                {f"value_{index}": coord for index, coord in enumerate(coords)}
            )
            replacements.update(
                {
                    f"extract_0_{index}": value
                    for index, value in enumerate(extract_indices)
                }
            )
            replacements.update(_jagged_extent_replacements(ctx))
            replacements.update(
                _jagged_runtime_replacements(template, replacements, ctx)
            )
            template_mask = _replace_symbols(
                str(template.get("mask", "True")), replacements
            )

            if template_mask and template_mask != "True":
                masks.append(_target_index_expr(target, template_mask))

                simplified = _flat_elementwise_mask(
                    info, ctx, view_index, base, level=dtype_level
                )

                if simplified is not None:
                    return simplified

    if (
        template is None
        and info is not None
        and info.view_mask
        and info.view_mask != "True"
    ):
        masks.append(
            _target_index_expr(
                target, _replace_index_symbol(info.view_mask, view_index)
            )
        )

    if not masks:
        return None

    if len(masks) == 1:
        # A single mask is still assembled from one check per coordinate plus
        # the view mask, and expansion repeats each check.  The simplification
        # only drops constant-true and duplicate conjuncts, so applying it to a
        # lone mask is as safe as applying it to a conjunction of several.
        return _simplify_mask(masks[0])
    return _simplify_mask(" & ".join(f"({mask})" for mask in masks))


def _zero_offset_expr(expr: str) -> bool:
    """Whether a view linear offset is statically zero (``0 * stride``)."""
    return _is_zero_expr(expr) or bool(re.fullmatch(r"0\s*\*\s*.+", expr.strip()))


def _drop_parens(expr: str) -> str:
    """Drop whitespace and every parenthesis from an integer expression."""
    return re.sub(r"[()\s]", "", expr)


def _strip_redundant_parens(expr: str) -> str:
    """Normalize an expression by dropping whitespace and outer parentheses."""
    expr = re.sub(r"\s+", "", expr)

    while expr.startswith("(") and expr.endswith(")"):
        depth = 0
        outer = True

        for index, character in enumerate(expr):
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
                if depth == 0 and index != len(expr) - 1:
                    outer = False
                    break

        if not outer:
            break
        expr = expr[1:-1]

    return expr


def _flat_elementwise_layout(
    info: _TensorInfo | None,
    ctx: _EmitContext,
    level: int,
):
    """Return the access template for a flat-contiguous elementwise program."""
    if not ctx.target.vector_value_semantics:
        return None
    if ctx.block_program or ctx.native_block_program or ctx.vector_program:
        return None
    if ctx.cooperative_reduction_program or ctx.reduce_axis is not None:
        return None

    ssa_program = getattr(ctx.kernel, "ssa", None)
    schedule = dict(getattr(ssa_program, "metadata", {}).get("schedule", {}))

    if schedule.get("granularity") != "elementwise-grid":
        return None
    if info is None or not info.source_shape:
        return None
    if info.view_linear_offset and not _zero_offset_expr(info.view_linear_offset):
        return None
    if info.attrs and info.attrs.get("jagged_offsets_param"):
        return None

    layout_ops = tuple(info.attrs.get("layout_operations", ())) if info.attrs else ()
    if any(op != "tile" for op in layout_ops):
        return None

    return _access_template(info, level)


def _index_symbol_expr(expr: str, ctx: _EmitContext) -> str:
    """Resolve an index local that the program bound earlier in its body."""
    name = expr.strip()

    if not re.fullmatch(r"[A-Za-z_]\w*", name) or name == ctx.target.index_name:
        return expr

    for line in reversed(ctx.lines):
        match = re.match(rf"^\s*{re.escape(name)}\s*=\s*(.+?)\s*$", line)

        if match is not None:
            return match.group(1)

    return expr


def _flat_index_tile(ctx: _EmitContext) -> str | None:
    """Return the tile width of an ``index // T`` / ``index % T`` round trip.

    The index CSE pass may bind those two subexpressions to locals, so the
    outer half is resolved through the program body when it is a bare symbol.
    """
    outer = _drop_parens(_index_symbol_expr(ctx.outer_index_expr or "", ctx))
    inner = _drop_parens(_index_symbol_expr(ctx.inner_index_expr or "", ctx))

    if not outer or not inner:
        return None

    match = re.fullmatch(r"(?:index)//([A-Za-z_0-9]+)", outer)

    if match is None:
        return None

    tile = match.group(1)

    return tile if inner == f"index%{tile}" else None


def _flat_elementwise_roundtrip(
    info: _TensorInfo | None,
    ctx: _EmitContext,
    level: int,
    view_index: str,
) -> str | None:
    """Return the tile width when a flat access is an index round trip."""
    template = _flat_elementwise_layout(info, ctx, level)

    if template is None:
        return None

    offsets = tuple(str(value) for value in template.get("offsets", ()))

    if len(offsets) != 1:
        return None

    shape = tuple(str(dim) for dim in template.get("shape", ()))
    coords = _coords_from_linear(view_index, shape, ctx.target)

    if len(coords) != 1:
        return None

    tile = _flat_index_tile(ctx)

    if tile is None:
        return None

    roundtrip = re.fullmatch(
        rf"outer_index\*{re.escape(tile)}\+value_0", _drop_parens(offsets[0])
    )

    return tile if roundtrip is not None else None


def _resolve_index_locals(expr: str, ctx: _EmitContext) -> str:
    """Substitute index locals bound earlier in the body into ``expr``.

    The index CSE pass binds ``index // T`` and ``index % T`` to locals such as
    ``nt_outer_index``/``nt_i0``, and a flat tile address then reaches the
    emitter as ``outer_index * T + nt_i0``.  Resolving those names back to the
    arithmetic they were bound to is what lets the flat collapse fire.
    """
    index_name = ctx.target.index_name

    for _ in range(8):
        substituted = False

        for symbol in _expression_symbols(expr):
            if symbol == index_name:
                continue

            definition = _index_symbol_expr(symbol, ctx)

            if definition == symbol:
                continue

            expr = re.sub(rf"\b{re.escape(symbol)}\b", f"({definition})", expr)
            substituted = True

        if not substituted:
            break

    return expr


def _flat_index_bounds(ctx: _EmitContext) -> tuple[str, str, str | None]:
    tile = _flat_index_tile(ctx)

    if tile is None:
        return "", "", None

    outer = _drop_parens(_index_symbol_expr(ctx.outer_index_expr or "", ctx))
    inner = _drop_parens(_index_symbol_expr(ctx.inner_index_expr or "", ctx))

    return outer, inner, tile


def _flat_elementwise_source_index(
    expr: str,
    info: _TensorInfo | None,
    ctx: _EmitContext,
    level: int,
) -> str:
    """Collapse ``(index // T) * T + index % T`` to ``index``."""
    template = _flat_elementwise_layout(info, ctx, level)

    if template is None:
        return expr

    offsets = tuple(str(value) for value in template.get("offsets", ()))

    if len(offsets) != 1:
        return expr

    outer, inner, tile = _flat_index_bounds(ctx)

    if tile is None:
        return expr

    normalized = re.sub(r"\*1$", "", _drop_parens(_resolve_index_locals(expr, ctx)))

    if normalized == f"{outer}*{tile}+{inner}":
        return ctx.target.index_name

    return expr


def _flat_elementwise_source_coord(
    expr: str,
    info: _TensorInfo | None,
    ctx: _EmitContext,
    level: int,
) -> str:
    """Collapse a flat source coordinate ``index % T`` to ``index``."""
    if _flat_elementwise_layout(info, ctx, level) is None:
        return expr

    outer, inner, tile = _flat_index_bounds(ctx)

    if tile is None:
        return expr

    normalized = re.sub(r"\*1$", "", _drop_parens(_resolve_index_locals(expr, ctx)))

    if normalized in {
        f"index%{tile}",
        inner,
        f"{outer}*{tile}+{inner}",
    }:
        return ctx.target.index_name

    return expr


def _flat_elementwise_mask(
    info: _TensorInfo | None,
    ctx: _EmitContext,
    view_index: str,
    base: str | None,
    *,
    level: int | None = None,
) -> str | None:
    """Simplify bounds checks for flat-contiguous elementwise vector programs.

    In an elementwise-grid vector program, a tensor is read through a single
    one-dimensional tile template whose logical offset is
    ``outer_index * tile + value_0``.  With ``outer_index = index // tile`` and
    ``value_0 = index % tile`` this is exactly the program's flat ``index``.
    Consequently every per-coordinate check in the template mask is redundant
    and the source-extent check alone is sufficient.  Dropping the redundant
    conjuncts removes a large amount of integer division and comparison work
    from every element of every pointwise kernel.

    Returns ``None`` when the shape of the access does not match this pattern,
    in which case the caller keeps the original (conservative) mask.
    """
    if not ctx.target.vector_value_semantics:
        return None
    if ctx.block_program or ctx.native_block_program or ctx.vector_program:
        return None
    if ctx.cooperative_reduction_program or ctx.reduce_axis is not None:
        return None

    ssa_program = getattr(ctx.kernel, "ssa", None)
    schedule = dict(getattr(ssa_program, "metadata", {}).get("schedule", {}))

    if schedule.get("granularity") != "elementwise-grid":
        return None
    if info is None or not info.source_shape:
        return None
    if info.view_linear_offset and not _zero_offset_expr(info.view_linear_offset):
        return None
    if info.attrs and info.attrs.get("jagged_offsets_param"):
        return None

    layout_ops = tuple(info.attrs.get("layout_operations", ())) if info.attrs else ()
    # An expanded/broadcast tensor reuses one source element for many program
    # indices, so the flat program index is *not* its logical index.
    if any(op != "tile" for op in layout_ops):
        return None

    dtype_level = _dtype_level(info.name, ctx) if level is None else int(level or 0)
    template = _access_template(info, dtype_level)

    if template is None:
        return None

    offsets = tuple(str(value) for value in template.get("offsets", ()))

    if len(offsets) != 1:
        return None

    shape = tuple(str(dim) for dim in template.get("shape", ()))
    coords = _coords_from_linear(view_index, shape, ctx.target)

    if len(coords) != 1:
        return None

    replacements = {"outer_index": ctx.outer_index_expr}
    replacements.update(
        {f"value_{index}": coord for index, coord in enumerate(coords)}
    )
    # A flat-contiguous elementwise program decodes the flat program index
    # into ``index // T`` / ``index % T`` and the template then re-linearizes
    # it as ``outer_index * T + value_0``.  Only when the template offset has
    # exactly this shape (and the two halves use the same T) is the round trip
    # the flat index; otherwise keep the general expression.
    tile = _flat_index_tile(ctx)
    roundtrip = (
        tile is not None
        and re.fullmatch(
            rf"outer_index\*{re.escape(tile)}\+value_0", _drop_parens(offsets[0])
        )
        is not None
    )

    if roundtrip:
        logical_index = ctx.target.index_name
    else:
        logical_index = _replace_symbols(offsets[0], replacements)

    extent = _product(tuple(str(dim) for dim in info.source_shape))
    check = f"(({logical_index}) < ({extent}))"

    return f"({base}) & {check}" if base else check


def _access_template(info: _TensorInfo | None, level: int) -> Mapping[str, Any] | None:
    if info is None or info.attrs is None:
        return None

    for template in info.attrs.get("access_templates", ()):
        if int(template.get("level", -1)) == level:
            return template
    return None


def _dtype_level(name: str, ctx: _EmitContext) -> int:
    type_ = ctx.value_types.get(name)

    if type_ is None:
        return 0
    return int(type_.attrs.get("dtype_level", 0))


def _coords_from_linear(
    index: str, axes: tuple[str, ...], target: _Target
) -> tuple[str, ...]:
    if not axes:
        return ()
    return tuple(
        _axis_offset_expr(axes, dim, index, target) for dim in range(len(axes))
    )


def _target_index_expr(target: _Target, expr: str) -> str:
    return _rewrite_index_math(expr, c_style=target.c_style_syntax)


def _materialize_index_expr(
    expr: str, ctx: _EmitContext, *, threshold: int = 96
) -> str:
    if ctx.target.vector_value_semantics:
        return expr

    if len(expr) < threshold or _valid_symbol(expr):
        return expr

    cache_key = ("index", expr)

    if ctx.materialized is not None and cache_key in ctx.materialized:
        return ctx.materialized[cache_key]

    local = _fresh_temp(ctx, "nt_idx")
    ctx.lines.append(
        ctx.target.local_decl(ssa.Type(kind="index", dtype="index"), local, expr)
    )

    if ctx.materialized is not None:
        ctx.materialized[cache_key] = local
    return local


def _materialize_bool_expr(
    expr: str | None, ctx: _EmitContext, *, threshold: int = 96
) -> str | None:
    if expr is None:
        return None

    if len(expr) < threshold or _valid_symbol(expr):
        return expr

    cache_key = ("bool", expr)

    if ctx.materialized is not None and cache_key in ctx.materialized:
        return ctx.materialized[cache_key]

    local = _fresh_temp(ctx, "nt_pred")
    ctx.lines.append(
        ctx.target.local_decl(ssa.Type(kind="scalar", dtype="bool"), local, expr)
    )

    if ctx.materialized is not None:
        ctx.materialized[cache_key] = local
    return local


def _fresh_temp(ctx: _EmitContext, prefix: str) -> str:
    if ctx.temp_counter is None:
        ctx.temp_counter = [0]

    value = ctx.temp_counter[0]
    ctx.temp_counter[0] += 1

    return f"{prefix}_{value}"


def _default_tensor_index(name: str, ctx: _EmitContext) -> str:
    info = ctx.tensor_infos.get(name, _TensorInfo(name=name))
    axes = _value_axes(name, ctx)

    if info.ndim <= 1 and not (ctx.vector_program or ctx.block_program):
        if (
            len(ctx.output_axes) >= 2
            and name != ctx.output
            and ctx.col_expr is not None
        ):
            return ctx.col_expr
        return ctx.index_expr

    coords = _current_coords(axes, ctx)

    return _linearized_index(coords, axes) if coords else ctx.index_expr


def _store_index(op: ssa.Operation, ctx: _EmitContext) -> str:
    indices = op.attrs.get("indices", ())

    if isinstance(indices, str):
        indices = (indices,)

    if indices:
        rendered = tuple(_emit_index_value(str(index), ctx) for index in indices)

        return _linearized_index(rendered, _value_axes(op.operands[1], ctx))

    if ctx.vector_program:
        axes = _value_axes(op.operands[1], ctx)
        coords = _current_coords(axes, ctx)

        return _linearized_index(coords, axes) if coords else "0"

    if ctx.block_program and ctx.coordinate_exprs:
        return _linearized_index(ctx.coordinate_exprs, ctx.output_axes)
    return ctx.index_expr


def _emit_store_index_value(
    name: str, result_axes: tuple[str, ...], ctx: _EmitContext
) -> str:
    type_ = ctx.value_types.get(name)

    if type_ is None or type_.kind != "tensor":
        return _emit_index_value(name, ctx)

    coords = _current_coords(result_axes, ctx)
    operand_axes = _value_axes(name, ctx)
    value = _emit_element(
        name, _broadcast_coords(coords, result_axes, operand_axes), ctx
    )

    if ctx.target.c_style_syntax and not _integer_expr(value):
        return ctx.target.index_cast(value)
    return value


def _emit_index_value(name: str, ctx: _EmitContext) -> str:
    value = _emit_value(name, ctx)

    if ctx.target.c_style_syntax and not _integer_expr(value):
        return ctx.target.index_cast(value)
    return value


def _logical_ssa_audit(kernel: Kernel, target: _Target) -> str:
    if kernel.ssa is None:
        return ""

    operations = tuple(
        operation
        for block in kernel.ssa.blocks
        for operation in _walk_ops(block.operations)
    )
    by_result = {
        result.name: operation
        for operation in operations
        for result in operation.results
    }
    tensor_names = {tensor.name for tensor in kernel.tensors if tensor.ndim > 0}

    def operand(name: str, index: str) -> str:
        return (
            f"{target.tensor_ref(name)}[{index}]"
            if name in tensor_names
            else target.symbol(name)
        )

    lines = []

    for operation in operations:
        if operation.opcode.startswith("arith.") and operation.results:
            operator = operation.opcode[len("arith.") :]

            if operator not in _BINARY or len(operation.operands) != 2:
                continue

            operands = tuple(operand(name, "index") for name in operation.operands)
            lines.append(
                f"# {target.symbol(operation.results[0].name)} = "
                f"({operands[0]} {_BINARY[operator]} {operands[1]})"
            )
            continue

        if not operation.opcode.startswith("reduce.") or not operation.results:
            continue

        producer = by_result.get(operation.operands[0])

        if producer is None or not producer.opcode.startswith("arith."):
            continue

        operator = producer.opcode[len("arith.") :]

        if operator not in _BINARY or len(producer.operands) != 2:
            continue

        loop_index = f"{target.symbol(operation.results[0].name)}_i"
        operands = tuple(operand(name, loop_index) for name in producer.operands)
        lines.append(f"# {operands[0]} {_BINARY[operator]} {operands[1]}")
    return "\n".join(lines)


def _resolved_dot_operand_dtype(name: str, ctx: _EmitContext) -> str:
    producer = ctx.operations.get(name)

    if producer is None:
        info = ctx.tensor_infos.get(name)
        type_ = ctx.value_types.get(name)
        dtype = (
            info.dtype
            if info is not None
            else type_.dtype
            if type_ is not None
            else None
        )

        return _normalize_dtype(dtype)

    if producer.opcode == "tensor.cast":
        return _normalize_dtype(_resolved_cast_dtype(producer, ctx))

    if (
        producer.opcode
        in {
            "tensor.extract",
            "tensor.view",
            "linalg.transpose",
        }
        and producer.operands
    ):
        return _resolved_dot_operand_dtype(producer.operands[0], ctx)

    if producer.results and producer.results[0].type.dtype:
        return _normalize_dtype(producer.results[0].type.dtype)

    if producer.operands:
        return _resolved_dot_operand_dtype(producer.operands[0], ctx)
    return "float32"


def _value_axes_from_types(
    name: str, value_types: Mapping[str, ssa.Type]
) -> tuple[str, ...]:
    type_ = value_types.get(name)

    return () if type_ is None else tuple(str(dim) for dim in type_.shape)


def _tensor_info(tensor: TensorSpec) -> _TensorInfo:
    attrs = dict(tensor.attrs)
    source_shape = tuple(str(dim) for dim in attrs.get("source_shape", ()))
    source_strides = tuple(str(dim) for dim in attrs.get("source_strides", ()))

    return _TensorInfo(
        ndim=(
            0
            if tensor.constexpr and attrs.get("source_ndim", tensor.ndim) == 0
            else max(tensor.ndim, len(tensor.shape))
        ),
        shape=tuple(str(dim) for dim in tensor.shape),
        dtype=_normalize_dtype(tensor.dtype or "float32"),
        name=tensor.name,
        source_name=str(attrs.get("source_name")) if attrs.get("source_name") else None,
        source_shape=source_shape,
        source_strides=source_strides,
        view_linear_offset=str(attrs.get("view_linear_offset"))
        if attrs.get("view_linear_offset")
        else None,
        view_mask=str(attrs.get("view_mask")) if attrs.get("view_mask") else None,
        attrs=attrs,
    )


def _auxiliary_pointer_bindings(
    tensors: tuple[TensorSpec, ...],
) -> tuple[Mapping[str, str], ...]:
    bindings = []

    for tensor in tensors:
        offsets_param = tensor.attrs.get("jagged_offsets_param")

        if offsets_param:
            bindings.append(
                {
                    "name": str(offsets_param),
                    "kind": "jagged_offsets",
                    "source": tensor.name,
                    "dtype": "int64",
                    "storage_extent": str(
                        tensor.attrs.get("jagged_offsets_numel_param", "n")
                    ),
                }
            )
    return tuple(bindings)


def _tensor_axes(
    info: _TensorInfo | None, *, fallback: tuple[str, ...]
) -> tuple[str, ...]:
    if info is None:
        return fallback

    shape = tuple(axis for axis in info.shape if axis != "")

    if shape:
        return shape

    if info.ndim > 0:
        return tuple(f"dim{i}" for i in range(info.ndim))
    return fallback


def _source_axes(
    info: _TensorInfo | None, *, fallback: tuple[str, ...]
) -> tuple[str, ...]:
    if info is None:
        return fallback

    shape = tuple(axis for axis in info.source_shape if axis != "")

    if shape:
        return shape
    return _tensor_axes(info, fallback=fallback)


def _shape_params(
    tensors: tuple[TensorSpec, ...],
    operations: tuple[ssa.Operation, ...] = (),
) -> tuple[str, ...]:
    include_source_shape = any(
        op.opcode == "shape.dim" and bool(op.attrs.get("source"))
        for op in _walk_ops(operations)
    )
    params: list[str] = []
    computed_symbols = {
        str(tensor.attrs["jagged_seq_len_param"])
        for tensor in tensors
        if tensor.attrs.get("jagged_seq_len_param")
    }
    referenced_values = {
        operand for operation in _walk_ops(operations) for operand in operation.operands
    }

    for tensor in tensors:
        if (
            tensor.constexpr
            and tensor.attrs.get("source_ndim", tensor.ndim) == 0
            and (tensor.ndim == 0 or tensor.name in referenced_values)
            and tensor.name not in params
        ):
            params.append(tensor.name)

        for attr_name in (
            "jagged_values_numel_param",
            "jagged_offsets_numel_param",
        ):
            for symbol in _symbols_in_text(str(tensor.attrs.get(attr_name) or "")):
                if symbol not in params:
                    params.append(symbol)

        dims = list(tensor.shape)
        dims.extend(tuple(tensor.attrs.get("source_shape", ())))
        dims.extend(tuple(tensor.attrs.get("application_shape", ())))

        for dtype_shape in tensor.attrs.get("dtype_shapes", ()):
            dims.extend(tuple(dtype_shape))

        for template in tensor.attrs.get("access_templates", ()):
            dims.append(str(template.get("linear_offset", "")))
            dims.append(str(template.get("mask", "")))
            dims.extend(str(offset) for offset in template.get("offsets", ()))

        for attr_name in ("view_linear_offset", "view_mask"):
            value = tensor.attrs.get(attr_name)

            if value:
                dims.append(str(value))

        if include_source_shape:
            dims.extend(tuple(tensor.attrs.get("source_shape", ())))

        for dim in dims:
            text = str(dim)

            for symbol in _symbols_in_text(text):
                if symbol not in computed_symbols and symbol not in params:
                    params.append(symbol)
    return tuple(params)


def _axis_extent(ctx: _EmitContext, axis: int) -> str:
    if axis < len(ctx.output_axes):
        return ctx.output_axes[axis]

    for info in ctx.tensor_infos.values():
        axes = _tensor_axes(info, fallback=ctx.output_axes)

        if axis < len(axes):
            return axes[axis]
    return "n"


def _value_axes(name: str, ctx: _EmitContext) -> tuple[str, ...]:
    type_ = ctx.value_types.get(name)

    if type_ is not None:
        shape = _value_type_axes(type_)

        if shape:
            return shape

        if type_.kind == "scalar":
            return ()

    operation = ctx.operations.get(name)

    if operation is not None and operation.results:
        shape = tuple(str(dim) for dim in operation.results[0].type.shape if str(dim))

        if shape:
            return shape

    if name in ctx.tensor_infos:
        return _tensor_axes(ctx.tensor_infos[name], fallback=ctx.output_axes)
    return ctx.output_axes


def _value_type_axes(type_: ssa.Type | None) -> tuple[str, ...]:
    if type_ is None:
        return ()
    return tuple(str(dim) for dim in type_.shape if str(dim))


def _store_value_axes(
    store: ssa.Operation | None, value_types: Mapping[str, ssa.Type]
) -> tuple[str, ...] | None:
    if store is None:
        return None

    if not store.attrs.get("source") and "target_shape" in store.attrs:
        return tuple(str(dim) for dim in store.attrs.get("target_shape", ()))

    if store.operands:
        axes = _value_type_axes(value_types.get(store.operands[0]))

        if axes:
            return axes
    return None


def _operation_domain_axes(
    operations: tuple[ssa.Operation, ...], value_types: Mapping[str, ssa.Type]
) -> tuple[str, ...]:
    candidates = []

    for operation in operations:
        if operation.opcode.startswith("reduce.") and operation.operands:
            axes = _value_type_axes(value_types.get(operation.operands[0]))

            if axes:
                candidates.append(axes)

    if not candidates:
        return ()
    return max(
        candidates,
        key=lambda axes: (
            sum(axis.strip("() ") != "1" for axis in axes),
            len(axes),
        ),
    )


def _axis_offset_expr(
    axes: tuple[str, ...], dim: Any, index: str, target: _Target
) -> str:
    dim = int(dim or 0)

    if len(axes) <= 1:
        return index

    # A modulo by a unit extent is always zero, and an axis whose extent is
    # one has the single coordinate zero.  Rendering ``index % 1`` (or
    # ``(index // stride) % 1``) leaves a runtime modulo in every address and
    # every bounds check of a broadcast tile.
    if int(dim) > 0 and _is_one_expr(axes[int(dim)]):
        return "0"

    index_expr = index if _valid_symbol(str(index)) else f"({index})"

    if dim == len(axes) - 1:
        return _target_index_expr(target, f"({index_expr} % {axes[dim]})")

    stride = _product(axes[dim + 1 :])
    div = "/" if target.c_style_syntax else "//"
    base = f"({index_expr} {div} ({stride}))"
    expr = base if dim == 0 else f"({base} % {axes[dim]})"

    return _target_index_expr(target, expr)


def _indent_lines(lines: list[str], target: _Target) -> list[str]:
    prefix = _indent_unit(target)

    return [_indent_block(line, prefix) if line else line for line in lines]


def _indent_block(text: str, prefix: str) -> str:
    return "\n".join(prefix + line if line else line for line in text.splitlines())


def _indent_unit(target: _Target) -> str:
    return "    " if not target.c_style_syntax else "    "


def _if_header(condition: str, target: _Target) -> str:
    if target.c_style_syntax:
        return f"if ({condition}) {{"
    return f"if {condition}:"


def _empty_block_lines(target: _Target) -> list[str]:
    return ["/* no-op */"] if target.c_style_syntax else ["pass"]


def _zero_value(type_: ssa.Type, target: _Target) -> str:
    if type_.kind == "index" or _normalize_dtype(type_.dtype) in {
        "index",
        "int64",
        "int32",
    }:
        return "0"

    if _normalize_dtype(type_.dtype) == "bool":
        return "false" if target.c_style_syntax else "False"
    return target.literal(0.0)


def _uses_mutable_scalar_slots(target: _Target) -> bool:
    return target.uses_mutable_scalar_slots()


def _mutable_scalar_decl_lines(
    target: _Target,
    type_: ssa.Type,
    name: str,
    init: str,
) -> list[str]:
    return target.mutable_scalar_decl(type_, name, init)


def _mutable_scalar_read(target: _Target, name: str) -> str:
    return target.mutable_scalar_read(name)


def _assign_scalar(
    target: _Target, name: str, value: str, *, mutable: bool = False
) -> str:
    return target.assign_scalar(name, value, mutable=mutable)


def _resolved_cast_dtype(op: ssa.Operation, ctx: _EmitContext) -> str:
    dtype = op.results[0].type.dtype
    info = ctx.tensor_infos.get(op.attrs.get("dtype_ref"))

    if dtype is None and len(op.operands) > 1:
        dtype = _resolve_dtype(op.operands[1], ctx).dtype

    if dtype is None and info is not None:
        dtype = info.dtype

    if dtype is None:
        raise ValueError("Cast dtype requires type specialization.")
    return _normalize_dtype(dtype)


def _cast_value(op: ssa.Operation, value: str, ctx: _EmitContext) -> str:
    ref = op.operands[1] if len(op.operands) > 1 else op.attrs.get("dtype_ref")

    if ref is not None:
        source = _resolve_dtype(ref, ctx)

        return (
            ctx.target.cast(source.dtype, value)
            if source.dtype is not None
            else ctx.target.cast_like(value, source.sample)
        )
    return ctx.target.cast(_resolved_cast_dtype(op, ctx), value)


# Public analysis and traversal hooks used by backend strategies.  Keeping this
# boundary explicit lets the shared walker move between modules without making
# backend implementations depend on private implementation names.
access_axes = _access_axes
buffer_storage_extent = _buffer_storage_extent
combined_mask = _combined_mask
current_coords = _current_coords
default_strides = _default_strides
dot_accumulator_dtype = _dot_accumulator_dtype
dtype_level = _dtype_level
emit_element = _emit_element
emit_loop_bound = _emit_loop_bound
emit_operation = _emit_operation
emit_value = _emit_value
coords_from_linear = _coords_from_linear
resolve_value_dtype = _resolve_dtype
fresh_temp = _fresh_temp
indent_block = _indent_block
indent_lines = _indent_lines
linearized_index = _linearized_index
load_other = _load_other
local_symbol = _local_symbol
logical_ssa_audit = _logical_ssa_audit
materialize_bool_expr = _materialize_bool_expr
materialize_index_expr = _materialize_index_expr
nested_local_suffix = _nested_local_suffix
normalize_dtype = _normalize_dtype
product = _product
reduction_identity = _reduction_identity
reduction_input_mask = _reduction_input_mask
resolved_dot_operand_dtype = _resolved_dot_operand_dtype
rewrite_index_math = _rewrite_index_math
schedule_int = _schedule_int
source_index_for_value = _source_index_for_value
source_strides = _source_strides
replace_symbols = _replace_symbols
target_index_expr = _target_index_expr
value_axes = _value_axes
value_axes_from_types = _value_axes_from_types
view_base_coords = _view_base_coords

__all__ = [
    "access_axes",
    "buffer_storage_extent",
    "combined_mask",
    "current_coords",
    "coords_from_linear",
    "default_strides",
    "dot_accumulator_dtype",
    "dtype_level",
    "emit",
    "emit_element",
    "emit_loop_bound",
    "emit_operation",
    "emit_value",
    "fresh_temp",
    "indent_block",
    "indent_lines",
    "linearized_index",
    "load_other",
    "local_symbol",
    "logical_ssa_audit",
    "materialize_bool_expr",
    "materialize_index_expr",
    "nested_local_suffix",
    "normalize_dtype",
    "product",
    "reduction_identity",
    "resolve_value_dtype",
    "reduction_input_mask",
    "resolved_dot_operand_dtype",
    "rewrite_index_math",
    "schedule_int",
    "source_index_for_value",
    "source_strides",
    "replace_symbols",
    "target_index_expr",
    "value_axes",
    "value_axes_from_types",
    "view_base_coords",
]
