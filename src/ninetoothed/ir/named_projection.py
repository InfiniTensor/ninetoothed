"""Check the physical coordinate meaning of the S1 named projection.

This is a frontend-module boundary check, not a post-optimization SSA matcher.
It consumes only immutable IR; no Tensor, AST builder or backend is re-entered.
"""

from collections import Counter
from functools import cache

from ninetoothed.errors import LoweringError
from ninetoothed.ir.module import evaluate_index_expression


def _add(x, y, sign=1):
    """Cancel additive terms from tiled extents without evaluating symbolic ratios."""

    # A sum is a set of (term, coefficient) pairs. The unit term holds
    # the constant part, so (extent - tile + tile - 1) becomes extent - 1.
    def terms(value):
        if isinstance(value, int):
            return {1: value}

        if isinstance(value, frozenset):
            return dict(value)
        return {value: 1}

    total = Counter(terms(x))

    for term, coefficient in terms(y).items():
        total[term] += sign * coefficient

    items = frozenset((key, n) for key, n in total.items() if n)

    if not items:
        return 0

    if len(items) == 1:
        ((key, n),) = items

        if key == 1:
            return n

        if n == 1:
            return key
    return items


def _mul(x, y):
    if x == 0 or y == 0:
        return 0

    if x == 1:
        return y

    if y == 1:
        return x

    if isinstance(x, int) and isinstance(y, int):
        return x * y
    return ("mul", x, y)


def verify_projection(module, groups, output_axes):
    """Require named block coordinates to address the declared source axes."""
    contract = module.named_layout
    specs = {spec.name: spec for spec in module.tensors}
    bindings = contract["parameters"]

    positive = set()

    def is_positive(x):
        return x > 0 if isinstance(x, int) else x in positive

    @cache
    def apply(op, x, y):
        if op == "add":
            return _add(x, y)

        if op == "sub":
            return _add(x, y, -1)

        if op == "mul":
            return _mul(x, y)

        # Only divide by a proven extent, tile size or tile count.
        if not is_positive(y):
            raise LoweringError("Named projection requires a positive divisor.")

        if isinstance(x, int) and isinstance(y, int):
            return x // y if op == "floordiv" else x % y

        if y == 1:
            return x if op == "floordiv" else 0
        # A tile covering a whole axis creates one block.

        if op == "floordiv" and x == _add(y, -1):
            return 0
        return (op, x, y)

    source_terms = set()

    def expression(value, *, source=False):
        if value.op == "constant":
            if type(value.value) is not int:
                raise LoweringError("Named coordinates require integer constants.")

            return value.value

        # A complete source extent is an input to the projection. Its
        # components do not inherit the positive extent assumption.
        if value.op == "symbol":
            return value.value

        if source_terms and value in source_terms:
            return value

        if value.op in {"add", "sub", "mul", "floordiv", "mod"}:
            if not source:
                return apply(value.op, *map(expression, value.operands))

            x, y = (expression(arg, source=True) for arg in value.operands)

            if (
                value.op not in {"floordiv", "mod"}
                or isinstance(y, int)
                or is_positive(y)
            ):
                return apply(value.op, x, y)

        if source:
            source_terms.add(value)

            return value

        if value.op == "call" and value.value == "floor":
            return apply("floordiv", *map(expression, value.operands[0].operands))

        if value.op == "call" and value.value == "Mod":
            return apply("mod", *map(expression, value.operands))

        # Specialization can fold the source shape while leaving its constant
        # expression in a mask. Keep the IR's integer semantics in that case.
        try:
            result = evaluate_index_expression(value, {})
        except (ArithmeticError, KeyError, TypeError, ValueError) as error:
            raise LoweringError("Unsupported named coordinate expression.") from error

        if type(result) is not int:
            raise LoweringError("Named coordinates require integer expressions.")
        return result

    def bounds_of(predicate, coordinates):
        # Only conjunctions of bounds are canonical. Never interpret an
        # integer bitwise operation as a boolean connective.
        if predicate.op in {"and", "bitand"}:
            for item in predicate.operands:
                yield from bounds_of(item, coordinates)
            return

        if predicate.op == "constant" and predicate.value is True:
            return

        if predicate.op == "lt":
            yield tuple(map(expression, predicate.operands))

            return

        if predicate.op == "ge":
            lhs, rhs = map(expression, predicate.operands)

            if rhs == 0 and (lhs == 0 or lhs in coordinates):
                return

        raise LoweringError("Unsupported named validity mask.")

    def check_mask(predicate, expected, name):
        # Compare upper bounds once. Broadcast padding can add trivial
        # bounds of the form 0 < size or duplicate an existing bound.
        expected = set(expected)
        coordinates = {x for x, _ in expected}
        actual = set(bounds_of(predicate, coordinates))

        def bounds(items):
            return {(x, n) for x, n in items if x != 0 or not is_positive(n)}

        if bounds(actual) != bounds(expected):
            raise LoweringError(f"Named validity mask differs for {name!r}.")

    # Each parameter addresses its own source. Only missing (broadcast)
    # axes inherit the output grid. Equal runtime sizes do not make raw
    # subexpressions interchangeable across different axis formulas.
    tiles = {axis: expression(items[0][2]) for axis, items in groups.items()}
    positive.update(tiles.values())
    extents = {name: {} for name in bindings}
    counts = {name: {} for name in bindings}

    equalities = []

    for axis, items in groups.items():
        sizes = set()

        for name, _, _, extent in items:
            n = expression(extent, source=True)
            sizes.add(n)
            extents[name][axis] = n
            positive.add(n)
            count = _add(apply("floordiv", _add(n, -1), tiles[axis]), 1)
            counts[name][axis] = count
            positive.add(count)

        # Shared dimensions can connect several axes. Check their constraints
        # without substituting a size into unrelated coordinate expressions.
        for other in equalities:
            if not sizes.isdisjoint(other):
                sizes.update(other)

        equalities = [other for other in equalities if sizes.isdisjoint(other)]
        equalities.append(sizes)
        constants = {n for n in sizes if isinstance(n, int)}

        if len(constants) > 1 or any(n <= 0 for n in constants):
            raise LoweringError("Named source extent equations are inconsistent.")

    def unpack(index, grid):
        if len(grid) == 1:
            return (index,)
        return apply("floordiv", index, grid[1]), apply("mod", index, grid[1])

    def equal(actual, expected, name, field):
        if actual != expected:
            raise LoweringError(
                f"Named projection for {name!r} disagrees with its {field}."
            )

    for name, binding in bindings.items():
        layout = specs[name].layout
        names = tuple(binding["axes"][i] for i in binding["order"])
        stream = name in contract["streams"]
        block_axes = names if stream else output_axes
        expected_shape = tuple(tiles[axis] for axis in block_axes)

        if (
            layout is None
            or len(layout.value_accesses) != 1
            or not layout.levels
            or specs[name].attrs["access_templates"][0]["level"]
            != len(layout.levels) - 1
        ):
            raise LoweringError(
                "Named projection requires one access to the innermost block."
            )

        blocks = counts[contract["output"]] | counts[name]
        grid = tuple(blocks[axis] for axis in output_axes)
        coordinates = unpack("outer_index", grid)
        output_coordinates = dict(zip(output_axes, coordinates))
        equal(tuple(map(expression, layout.view_shape)), grid, name, "output grid")

        view = layout.view_access

        if view is not None:
            for index in (*view.source_indices, view.linear_index):
                equal(expression(index), 0, name, "outer view address")

            check_mask(view.predicate, zip(unpack("index", grid), grid), name)

        extra = tuple(axis for axis in names if axis not in output_axes)
        expected_levels = (
            ((blocks[extra[0]],), expected_shape) if stream else (expected_shape,)
        )

        equal(
            tuple(map(expression, layout.application_shape)),
            expected_levels[0],
            name,
            "application shape",
        )
        equal(
            tuple(tuple(map(expression, level.shape)) for level in layout.levels),
            expected_levels,
            name,
            "hierarchy shape",
        )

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

        values = {axis: f"value_{i}" for i, axis in enumerate(block_axes)}
        source_indices = []

        for axis in binding["axes"]:
            block = output_coordinates.get(axis, "extract_0_0")
            source_indices.append(_add(_mul(block, tiles[axis]), values[axis]))

        access = layout.value_accesses[0]

        equal(
            tuple(map(expression, access.source_indices)),
            tuple(source_indices),
            name,
            "source coordinates",
        )

        linear = 0

        for index, stride in zip(source_indices, layout.source_strides):
            linear = _add(linear, _mul(index, expression(stride)))

        equal(expression(access.linear_index), linear, name, "linear address")

        bounds = list(zip(coordinates, grid))
        bounds.extend((values[axis], tiles[axis]) for axis in block_axes)
        bounds.extend(
            (coordinate, extents[name][axis])
            for axis, coordinate in zip(binding["axes"], source_indices)
        )

        if stream:
            bounds.append(("extract_0_0", blocks[extra[0]]))

        check_mask(access.predicate, bounds, name)
