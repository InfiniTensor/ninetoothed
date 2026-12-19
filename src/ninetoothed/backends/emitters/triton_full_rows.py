"""Guarded MLU lowering of independent full rows with shared reductions."""

from dataclasses import replace

from ninetoothed.backends.emitters import ssa as common
from ninetoothed.backends.emitters.context import EmitContext

_TILE_ELEMENTS = 16384


def _full_row(tensor, params):
    attrs = tensor.attrs
    shape = tuple(map(str, attrs.get("source_shape", ())))
    strides = tuple(map(str, attrs.get("source_strides", ())))

    return (
        len(shape) == len(strides) == 2
        and all(dim in params for dim in (*shape, *strides))
        and tensor.jagged_dim is None
        and not tensor.constexpr
        and tensor.layout is not None
        and len(tensor.layout.levels) == 1
        and attrs.get("layout_operations") == ("tile",)
        and not attrs.get("custom_tiling", True)
        and attrs.get("application_shape") == ("1", shape[1])
    )


def _domain(op, args, definitions):
    """Prove how the value transforms when grouping rows along a new axis."""
    code = op.opcode

    if (
        code == "tensor.cast"
        and args == ("matrix",)
        and op.attrs == {"dtype": "float32"}
    ):
        return "matrix"

    if code == "arith.constant" and op.results[0].type.dtype == "float32":
        return "scalar"

    if code in {"reduce.max", "reduce.sum"} and args == ("matrix",):
        if op.attrs != {"axis": 1}:
            return None

        # Avoid changing the summation order of arbitrary signed inputs.
        if code == "reduce.sum":
            source = definitions.get(op.operands[0])

            if source is None or source.opcode != "math.exp":
                return None

        return "vector"

    if (
        code == "tensor.view"
        and args == ("vector",)
        and op.attrs == {"subscript": "(:, None)", "source": False}
    ):
        return "column"

    if code == "math.exp" and args == ("matrix",):
        return "matrix"

    if code == "math.log" and args == ("vector",):
        return "vector"

    if code in {"arith.sub", "arith.div"} and args == ("matrix", "column"):
        return "matrix"

    if code == "cmp.eq" and args == ("column", "scalar"):
        return "predicate"

    if (
        code == "select.where"
        and args[:2] == ("predicate", "scalar")
        and args[2] in {"matrix", "column"}
    ):
        return args[2]

    return None


def schedule_full_rows(context):
    kernel = context.kernel
    options = kernel.compiler_options

    if not options.get("backend_options", {}).get("experimental_mlu_full_rows"):
        return context

    schedule = kernel.ssa.metadata.get("schedule", {})

    if (
        options["target"].get("platform") != "cambricon-mlu590"
        or schedule.get("reduction", {}).get("mode") != "scalar-fallback"
        or schedule.get("row_group", {}).get("enabled")
        or context.block_program
        or context.scalar_program
        or context.vector_program
        or context.private_meta_parameters
        or len(context.variables) != 1
        or len(context.outputs) != 1
        or len(kernel.tensors) != 2
        or not all(_full_row(t, context.shape_params) for t in kernel.tensors)
    ):
        return context

    source, output = context.variables[0], context.outputs[0]

    if any(
        name.startswith(("_nt_rows_", "NT_ROWS_"))
        for name in (source, output, *context.shape_params)
    ):
        return context

    *ops, store = kernel.ssa.blocks[0].operations

    if (
        store.opcode != "mem.store"
        or store.regions
        or len(store.operands) != 2
        or store.operands[1] != output
        or store.attrs != {"target": output}
    ):
        return context

    domains = {source: "matrix"}
    reductions = []

    for op in ops:
        if op.regions or len(op.results) != 1:
            return context

        args = tuple(domains.get(arg) for arg in op.operands)
        domain = _domain(op, args, context.operations)

        if domain is None:
            return context

        domains[op.results[0].name] = domain

        if op.opcode.startswith("reduce."):
            reductions.append(op.opcode)

    if not reductions or domains.get(store.operands[0]) != "matrix":
        return context

    plan = {
        "layout": "column-first",
        "tile_elements": _TILE_ELEMENTS,
        "widths": (32, 64, 128),
        "dtype": "float32",
        "reductions": tuple(reductions),
        "fallback": "scalar-fallback",
    }

    return replace(
        context,
        scheduled_metadata=dict(context.scheduled_metadata)
        | {"guarded_full_rows": plan},
    )


def _block_body(target, context, rows):
    # Keep logical SSA intact. Only the reduction and broadcast axes change
    # in this physical `[width, rows]` block. All arithmetic uses the SSA emitter.
    operations = dict(context.operations)

    for key, op in operations.items():
        if op.opcode.startswith("reduce."):
            operations[key] = replace(op, attrs={"axis": 0})
        elif op.opcode == "tensor.view":
            operations[key] = replace(
                op, attrs={"subscript": "(None, :)", "source": False}
            )

    source, output = context.variables[0], context.outputs[0]
    mask = f"_nt_rows_id[None, :] < {rows}"
    index = "_nt_rows_index"
    lines = [
        "_nt_rows_id = _nt_rows_pid * NT_ROWS_TILE + tl.arange(0, NT_ROWS_TILE)",
        f"{index} = tl.arange(0, NT_ROWS_WIDTH)[:, None] + _nt_rows_id[None, :] * NT_ROWS_WIDTH",
        f"_nt_rows_input = {target.load(source, index, mask=mask)}",
    ]
    state = EmitContext(
        target=target,
        kernel=context.kernel,
        program=context.kernel.ssa,
        operations=operations,
        value_types=context.value_types,
        tensor_infos=context.tensors,
        lines=lines,
        memo={source: "_nt_rows_input"},
        output=output,
        output_axes=context.axes,
        index_expr=index,
        outer_index_expr="_nt_rows_pid",
        inner_index_expr=index,
        mask_expr=None,
        block_program=True,
        local_suffix="_nt_rows",
        temp_counter=[0],
    )
    result = common.emit_value(context.stores[0].operands[0], state)
    lines.append(target.store(output, index, result, mask=mask))

    return "\n".join(lines)


def render_full_rows(target, context, grid_limit, kernel_body, launch_grid):
    plan = context.scheduled_metadata["guarded_full_rows"]
    source, output = context.variables[0], context.outputs[0]
    tensors = {tensor.name: tensor.attrs for tensor in context.kernel.tensors}
    rows, width = tensors[source]["source_shape"]
    out_rows, out_width = tensors[output]["source_shape"]
    sx, sy = tensors[source]["source_strides"]
    ox, oy = tensors[output]["source_strides"]
    elements = plan["tile_elements"]
    # Row padding must also fit `int32`. Flattening preserves `data_ptr` including
    # storage offsets, so equal shapes and compact strides prove byte extents.
    guard = (
        f"    _nt_rows_ok = (str({source}.dtype) == 'torch.float32' and "
        f"{output}.dtype == {source}.dtype\n"
        f"        and {width} == {out_width} and {width} in {plan['widths']}\n"
        f"        and {rows} == {out_rows} and 0 < {rows} <= {2**31 - elements} // {width}\n"
        f"        and {sx} == {ox} == {width} and {sy} == {oy} == 1\n"
        f"        and abs({source}.data_ptr() - {output}.data_ptr()) >= 4 * {rows} * {width})\n"
        f"    _nt_rows_tile = {elements} // {width} if _nt_rows_ok else 1\n"
    )
    params = ",\n    NT_ROWS_WIDTH: tl.constexpr,\n    NT_ROWS_TILE: tl.constexpr"
    args = (
        f"\n        NT_ROWS_WIDTH={width} if _nt_rows_ok else 0,"
        "\n        NT_ROWS_TILE=_nt_rows_tile,"
    )
    grid = (
        f"(min(48, triton.cdiv({rows}, _nt_rows_tile), {grid_limit} // _ninetoothed_num_warps),)"
        f" if _nt_rows_ok else {launch_grid}"
    )
    body = (
        "if NT_ROWS_WIDTH > 0:\n"
        f"    for _nt_rows_pid in tl.range(tl.program_id(0), tl.cdiv({rows}, NT_ROWS_TILE), tl.num_programs(0)):\n"
        + common.indent_block(_block_body(target, context, rows), "        ")
        + "\nelse:\n"
        + common.indent_block(kernel_body, "    ")
    )

    return params, args, guard, grid, body
