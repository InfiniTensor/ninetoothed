"""Effect boundary shared by legality analyses and optional transforms."""

_POINTWISE_CALLS = frozenset(
    {
        "abs",
        "ceil",
        "cos",
        "erf",
        "exp",
        "exp2",
        "expm1",
        "floor",
        "log",
        "log2",
        "log1p",
        "pow",
        "reciprocal",
        "round",
        "rsqrt",
        "sigmoid",
        "sin",
        "sqrt",
        "tanh",
        "trunc",
    }
)


def is_full_tile(type_):
    """Whether tile coordinates identify the same elements as source coordinates."""
    attrs = type_.attrs
    return (
        not attrs.get("custom_tiling")
        and attrs.get("jagged_dim") is None
        and set(attrs.get("layout_operations", ())) <= {"tile"}
        and all(str(dim) == "1" for dim in attrs.get("view_shape", ()))
        and tuple(map(str, attrs.get("source_shape", type_.shape)))
        == tuple(map(str, type_.shape))
    )


def broadcast_view_parts(operation):
    """Recognize full slices and inserted singleton axes without reindexing."""
    if operation.opcode != "tensor.view":
        return None

    parts = tuple(
        part.strip()
        for part in str(operation.attrs.get("subscript", "")).strip("()").split(",")
        if part.strip()
    )

    return parts if parts and all(part in {":", "None"} for part in parts) else None


def is_pointwise_expression(operation):
    """Identify value operations whose coordinates follow ordinary broadcasting."""
    return not operation.regions and (
        operation.opcode.startswith(("arith.", "cmp."))
        or (operation.opcode.startswith("math.") and operation.opcode != "math.rand")
        or operation.opcode in {"tensor.cast", "select.where"}
        or operation.opcode.startswith("call.")
        and operation.opcode[5:] in _POINTWISE_CALLS
    )


def pure_expression(operation):
    """Whitelist deterministic expressions; unknown operations are barriers."""
    return not operation.regions and (
        operation.opcode.startswith(("arith.", "cmp.", "reduce."))
        or (operation.opcode.startswith("math.") and operation.opcode != "math.rand")
        or operation.opcode
        in {
            "dtype.constant",
            "dtype.of",
            "dtype.select",
            "select.where",
            "shape.dim",
            "tensor.stride",
            "tensor.cast",
            "tensor.extract",
            "tensor.view",
            "tensor.zeros",
            "tensor.full",
            "index.offset",
        }
    )


def walk_operations(operations):
    for operation in operations:
        yield operation

        for region in operation.regions:
            yield from walk_operations(region.operations)


def identity_sensitive_values(program):
    # A later write can distinguish otherwise identical producers.
    protected = {value.name for value in program.outputs}
    views = []

    for block in program.blocks:
        for op in walk_operations(block.operations):
            if op.opcode in {"mem.store", "mem.data_ptr"}:
                protected.add(op.operands[-1])
            elif op.opcode in {"tensor.view", "tensor.extract", "linalg.transpose"}:
                views.append((op.results[0].name, op.operands[0]))

    # Walk uses before definitions so nested writable views protect their bases.
    for view, base in reversed(views):
        if view in protected:
            protected.add(base)
    return protected


def operation_value_references(operation):
    """List explicit SSA uses, including value-bearing operation attributes."""
    result = list(operation.operands)

    for key in (
        "indices",
        "shape_values",
        "dtype_ref",
        "dtype_source",
        "dtype_operand",
        "preserve_dtype",
    ):
        values = operation.attrs.get(key, ())
        values = (values,) if isinstance(values, str) else values

        if isinstance(values, (tuple, list)):
            result.extend(value for value in values if isinstance(value, str))
    return tuple(result)
