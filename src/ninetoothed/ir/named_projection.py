"""Check the physical coordinate meaning of the S1 named projection.

This is a frontend-module boundary check, not a post-optimization SSA matcher.
It consumes only immutable IR; no Tensor, AST builder or backend is re-entered.
"""

import operator
from functools import cache

import sympy

from ninetoothed.errors import LoweringError
from ninetoothed.ir import IndexExpr


def verify_projection(module):
    """Require named block coordinates to address the declared source axes."""
    contract = module.named_layout
    specs = {spec.name: spec for spec in module.tensors}
    bindings = contract["parameters"]

    if any(specs[name].layout is None for name in bindings):
        raise LoweringError("Named projection requires a physical layout.")

    output = specs[contract["output"]]
    output_binding = bindings[output.name]
    output_axes = tuple(output_binding["axes"][i] for i in output_binding["order"])
    extents = {}
    sizes = {}
    coordinates_names = {"index", "outer_index", "value_0", "value_1", "extract_0_0"}

    if coordinates_names & set(module.symbols):
        raise LoweringError(
            "Named source symbols cannot shadow projection coordinates."
        )

    for name, binding in bindings.items():
        for axis, dimension, tile in zip(
            (binding["axes"][i] for i in binding["order"]),
            binding["order"],
            binding["tile"],
        ):
            extent = IndexExpr.parse(specs[name].attrs["source_shape"][dimension])
            extents.setdefault(axis, []).append(extent)
            sizes[axis] = IndexExpr.parse(tile)

    # The same source expression may describe more than one logical axis.
    # Equal sizes do not merge axis identity, but their size substitutions agree.
    groups = []

    for axis, expressions in extents.items():
        members = set(expressions)
        axes = {axis}
        disjoint = []

        for prior_axes, prior_members in groups:
            if members & prior_members:
                members |= prior_members
                axes |= prior_axes
            else:
                disjoint.append((prior_axes, prior_members))

        groups = disjoint + [(axes, members)]

    aliases = {}

    for axes, expressions in groups:
        constants = {item.value for item in expressions if item.op == "constant"}

        if len(constants) > 1:
            raise LoweringError("Named source extent equations are inconsistent.")

        extent = (
            sympy.Integer(next(iter(constants)))
            if constants
            else sympy.Dummy("extent", integer=True, positive=True)
        )

        for expression in expressions:
            if expression.op != "constant":
                aliases[expression] = extent

        for axis in axes:
            extents[axis] = extent

    positive_symbols = {
        item.value for item in sizes.values() if item.op == "symbol"
    } | {
        stride.value
        for name in bindings
        for stride in specs[name].layout.source_strides
        if stride.op == "symbol"
    }

    @cache
    def expression(value):
        value = IndexExpr.parse(value)

        if value in aliases:
            return aliases[value]

        if value.op == "constant":
            if type(value.value) is bool:
                return sympy.true if value.value else sympy.false

            if type(value.value) is not int:
                raise LoweringError(
                    "Named projection constants must be integers or booleans."
                )

            return sympy.Integer(value.value)

        if value.op == "symbol":
            assumptions = {"integer": True}

            if value.value in coordinates_names:
                assumptions["nonnegative"] = True
            elif value.value in positive_symbols:
                assumptions["positive"] = True

            return sympy.Symbol(value.value, **assumptions)

        args = tuple(expression(item) for item in value.operands)
        operations = {
            "add": operator.add,
            "sub": operator.sub,
            "mul": operator.mul,
            "div": operator.truediv,
            "floordiv": lambda a, b: sympy.floor(a / b),
            "mod": sympy.Mod,
            "pow": operator.pow,
            "neg": operator.neg,
            "pos": operator.pos,
            "lt": sympy.Lt,
            "le": sympy.Le,
            "gt": sympy.Gt,
            "ge": sympy.Ge,
            "eq": sympy.Eq,
            "ne": sympy.Ne,
            "and": sympy.And,
            "bitand": sympy.And,
            "or": sympy.Or,
            "bitor": sympy.Or,
            "not": sympy.Not,
        }

        if value.op == "call" and value.value in {"floor", "Mod"}:
            return {"floor": sympy.floor, "Mod": sympy.Mod}[value.value](*args)

        if value.op not in operations:
            raise LoweringError("Unsupported named projection expression.")

        return operations[value.op](*args)

    tiles = {axis: expression(size) for axis, size in sizes.items()}
    counts = {
        axis: sympy.floor((extents[axis] - 1) / tiles[axis]) + 1 for axis in extents
    }
    grid = tuple(counts[axis] for axis in output_axes)
    outer = expression("outer_index")
    coordinates = tuple(
        sympy.floor(outer / sympy.prod(grid[i + 1 :]))
        if i == 0
        else sympy.Mod(outer, grid[i])
        for i in range(len(grid))
    )
    output_coordinates = dict(zip(output_axes, coordinates))

    def equal(actual, expected, name, field):
        if actual != expected and sympy.simplify(actual - expected) != 0:
            raise LoweringError(
                f"Named projection for {name!r} disagrees with its {field}."
            )

    for name, binding in bindings.items():
        spec = specs[name]
        layout = spec.layout
        names = tuple(binding["axes"][i] for i in binding["order"])
        stream = name in contract["streams"]
        block_axes = names if stream else output_axes
        expected_shape = tuple(tiles[axis] for axis in block_axes)

        if layout is None or len(layout.value_accesses) != 1 or not layout.levels:
            raise LoweringError("Named projection requires one physical block access.")

        if len(layout.view_shape) != len(grid):
            raise LoweringError(f"Named output-grid rank differs for {name!r}.")

        for actual, expected in zip(layout.view_shape, grid):
            equal(expression(actual), expected, name, "output grid")

        if layout.view_access is not None:
            for coordinate in layout.view_access.source_indices:
                equal(expression(coordinate), 0, name, "outer view coordinates")

            equal(
                expression(layout.view_access.linear_index),
                0,
                name,
                "outer view address",
            )
            index_coordinates = tuple(
                value.subs(outer, expression("index")) for value in coordinates
            )
            view_mask = sympy.And(
                *(
                    sympy.Lt(coordinate, count)
                    for coordinate, count in zip(index_coordinates, grid)
                )
            )

            if expression(layout.view_access.predicate) != view_mask:
                raise LoweringError(f"Named outer view mask differs for {name!r}.")

        extra = tuple(axis for axis in names if axis not in output_axes)
        expected_levels = (
            ((counts[extra[0]],), expected_shape) if stream else (expected_shape,)
        )

        if len(layout.application_shape) != len(expected_levels[0]):
            raise LoweringError(f"Named application rank differs for {name!r}.")

        for actual, expected in zip(layout.application_shape, expected_levels[0]):
            equal(expression(actual), expected, name, "application shape")

        if len(layout.levels) != len(expected_levels):
            raise LoweringError(f"Named hierarchy depth differs for {name!r}.")

        for level, expected in zip(layout.levels, expected_levels):
            if len(level.shape) != len(expected):
                raise LoweringError(f"Named hierarchy rank differs for {name!r}.")

            for actual, size in zip(level.shape, expected):
                equal(expression(actual), size, name, "hierarchy shape")

        expected_targets = (
            (
                (next(i for i, axis in enumerate(output_axes) if axis not in names),),
                tuple(range(len(names))),
            )
            if stream
            else (
                tuple(
                    (0 if len(names) == 1 else i) if axis in names else None
                    for i, axis in enumerate(output_axes)
                ),
            )
        )

        for level, expected in zip(layout.levels, expected_targets):
            actual = tuple(
                None if item is None else expression(item) for item in level.target_dims
            )

            if actual != expected:
                raise LoweringError(f"Named target dimensions differ for {name!r}.")

        values = dict(
            zip(block_axes, (expression(f"value_{i}") for i in range(len(block_axes))))
        )
        source_indices = []

        for axis in binding["axes"]:
            block = output_coordinates.get(axis, expression("extract_0_0"))
            source_indices.append(block * tiles[axis] + values[axis])

        access = layout.value_accesses[0]

        for actual, expected in zip(access.source_indices, source_indices):
            equal(expression(actual), expected, name, "source coordinates")

        linear = sum(
            coordinate * expression(stride)
            for coordinate, stride in zip(source_indices, layout.source_strides)
        )
        equal(expression(access.linear_index), linear, name, "linear address")

        bounds = [
            sympy.Lt(coordinate, count) for coordinate, count in zip(coordinates, grid)
        ]
        bounds.extend(sympy.Lt(values[axis], tiles[axis]) for axis in block_axes)
        bounds.extend(
            sympy.Lt(coordinate, extents[axis])
            for axis, coordinate in zip(binding["axes"], source_indices)
        )

        if stream:
            bounds.append(sympy.Lt(expression("extract_0_0"), counts[extra[0]]))

        expected_mask = sympy.And(*bounds)
        actual_mask = expression(access.predicate)

        if actual_mask != expected_mask:
            raise LoweringError(f"Named validity mask differs for {name!r}.")
