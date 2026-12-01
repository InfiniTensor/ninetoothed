"""Common-subexpression elimination for target-neutral SSA.

Two pure operations with the same opcode, operands, attributes and result
types compute the same value, so later duplicates are replaced by the first
definition.  Besides removing redundant work, this lets the emitters reuse an
already materialized value: for example ``x - m[:, None]`` written twice in a
log-softmax used to re-run the row maximum inside the row-sum loop because the
second ``m[:, None]`` view had a different SSA name.
"""

from __future__ import annotations

import struct
from dataclasses import replace
from typing import Any, Mapping

from ninetoothed.ir import ssa

# Opcode prefixes whose operations are pure and deterministic.
_PURE_PREFIXES = (
    "arith.",
    "math.",
    "cmp.",
    "select.",
    "reduce.",
    "dtype.",
)
_PURE_OPCODES = frozenset(
    {
        "tensor.view",
        "tensor.cast",
        "tensor.expand",
        "tensor.broadcast",
        "tensor.reshape",
        "tensor.permute",
        "tensor.trans",
        "tensor.squeeze",
        "tensor.unsqueeze",
    }
)
# Never merged even if the prefix matches.
_IMPURE_HINTS = ("rand", "atomic", "program_id", "num_programs", "clock")
# Memory operations that only read.  Every other ``mem.*`` operation, and any
# operation whose regions contain one, may write memory.
_READ_ONLY_MEMORY = frozenset({"mem.load", "mem.data_ptr"})


def _is_pure(operation: ssa.Operation) -> bool:
    opcode = operation.opcode

    if operation.regions or not operation.results:
        return False

    if any(hint in opcode for hint in _IMPURE_HINTS):
        return False

    callee = str(operation.attrs.get("callee", "")) if operation.attrs else ""

    if any(hint in callee for hint in _IMPURE_HINTS):
        return False

    return opcode in _PURE_OPCODES or opcode.startswith(_PURE_PREFIXES)


def _may_write(operation: ssa.Operation) -> bool:
    opcode = operation.opcode

    if opcode.startswith("mem.") and opcode not in _READ_ONLY_MEMORY:
        return True

    if "atomic" in opcode:
        return True

    return any(
        _may_write(inner) for region in operation.regions for inner in region.operations
    )


def _memory_dependent(program: ssa.Program) -> set[str]:
    """Names whose value may depend on memory contents.

    Program inputs are tensors (or values derived from them), and emitters may
    evaluate an SSA value lazily at its use, so anything reachable from an
    input, a region argument or an impure operation is treated as reading
    memory.  Operations are visited in program order, so an operand that is
    not yet known to be memory-independent counts as dependent.
    """
    independent: set[str] = set()
    dependent: set[str] = set()

    def visit(block: ssa.Block) -> None:
        for operation in block.operations:
            for region in operation.regions:
                visit(region)

            pure = _is_pure(operation) and all(
                operand in independent for operand in operation.operands
            )

            for result in operation.results:
                (independent if pure else dependent).add(result.name)

    for block in program.blocks:
        visit(block)

    return dependent


def _invalidate(available: dict[tuple, ssa.Operation], dependent: set[str]) -> None:
    for key in [
        key
        for key, operation in available.items()
        if any(result.name in dependent for result in operation.results)
    ]:
        del available[key]


def _freeze(value: Any) -> Any:
    # Tag scalars by type and floats by bit pattern so that ``0.0`` and
    # ``-0.0`` (equal under ``==``) or ``1``, ``1.0`` and ``True`` never collide.
    if isinstance(value, float):
        return ("float", struct.pack(">d", value))

    if isinstance(value, (bool, int)):
        return (type(value).__name__, value)

    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))

    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)

    if isinstance(value, set):
        return tuple(sorted(repr(v) for v in value))

    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _key(operation: ssa.Operation) -> tuple:
    return (
        operation.opcode,
        operation.operands,
        _freeze(operation.attrs or {}),
        tuple(_freeze(result.type) for result in operation.results),
    )


def _rename(names: tuple[str, ...], mapping: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(mapping.get(name, name) for name in names)


# Attributes that hold SSA value names (see ``ir/instantiation.py``).
_NAME_ATTRS = ("dtype_ref", "dtype_operand", "preserve_dtype")
_NAME_TUPLE_ATTRS = ("indices", "shape_values")


def _rename_attrs(attrs: Mapping[str, Any], mapping: Mapping[str, str]):
    if not attrs or not mapping:
        return attrs

    attrs = dict(attrs)

    for name in _NAME_ATTRS:
        if isinstance(attrs.get(name), str):
            attrs[name] = mapping.get(attrs[name], attrs[name])

    for name in _NAME_TUPLE_ATTRS:
        if name in attrs:
            value = attrs[name]
            attrs[name] = (
                mapping.get(value, value)
                if isinstance(value, str)
                else tuple(
                    mapping.get(item, item) if isinstance(item, str) else item
                    for item in value
                )
            )

    if "iter_args" in attrs:
        attrs["iter_args"] = tuple(
            dict(item) | {"initial": mapping.get(item["initial"], item["initial"])}
            for item in attrs["iter_args"]
        )

    return attrs


def _rename_type(value: ssa.Value, mapping: Mapping[str, str]) -> ssa.Value:
    shape = getattr(value.type, "shape", None)

    if not shape or not mapping:
        return value

    renamed = tuple(
        mapping.get(dim, dim) if isinstance(dim, str) else dim for dim in shape
    )

    if renamed == tuple(shape):
        return value

    return replace(value, type=replace(value.type, shape=renamed))


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _strings(item)


def _pinned_names(program: ssa.Program) -> set[str]:
    """Names referenced from places CSE does not rewrite; never eliminated."""
    pinned: set[str] = set()
    renamed = set(_NAME_ATTRS) | set(_NAME_TUPLE_ATTRS) | {"iter_args"}

    def visit(block: ssa.Block) -> None:
        for arg in block.args:
            pinned.update(_strings(getattr(arg.type, "attrs", None)))
            pinned.update(_strings(getattr(arg.type, "shape", None)))

        for operation in block.operations:
            for key, value in (operation.attrs or {}).items():
                if key not in renamed:
                    pinned.update(_strings(value))

            for result in operation.results:
                pinned.update(_strings(getattr(result.type, "attrs", None)))

            for region in operation.regions:
                visit(region)

    for block in program.blocks:
        visit(block)

    pinned.update(_strings(program.metadata))

    for value in program.inputs + program.outputs:
        pinned.update(_strings(getattr(value.type, "shape", None)))
        pinned.update(_strings(getattr(value.type, "attrs", None)))

    return pinned


def _cse_block(
    block: ssa.Block,
    mapping: dict[str, str],
    available: dict[tuple, ssa.Operation],
    dependent: set[str],
    pinned: set[str],
) -> tuple[ssa.Block, int]:
    operations: list[ssa.Operation] = []
    removed = 0

    for operation in block.operations:
        operation = replace(
            operation,
            operands=_rename(operation.operands, mapping),
            attrs=_rename_attrs(operation.attrs, mapping),
            results=tuple(_rename_type(value, mapping) for value in operation.results),
        )
        writes = _may_write(operation)

        if writes:
            # A store (or a loop/branch containing one) may change what any
            # memory-derived value evaluates to, both inside a loop body on
            # later iterations and after the operation.
            _invalidate(available, dependent)

        if operation.regions:
            regions = []

            for region in operation.regions:
                # Values defined outside dominate the region; values defined
                # inside the region must not leak out of it.
                region_block, count = _cse_block(
                    region, mapping, dict(available), dependent, pinned
                )
                regions.append(region_block)
                removed += count

            operation = replace(operation, regions=tuple(regions))

        if _is_pure(operation):
            key = _key(operation)
            previous = available.get(key)

            if previous is not None and not any(
                result.name in pinned for result in operation.results
            ):
                for old, new in zip(operation.results, previous.results):
                    mapping[old.name] = new.name

                removed += 1
                continue

            available.setdefault(key, operation)

        operations.append(operation)

    return replace(block, operations=tuple(operations)), removed


def eliminate_common_subexpressions(program: ssa.Program) -> tuple[ssa.Program, int]:
    mapping: dict[str, str] = {}
    blocks = []
    removed = 0

    dependent = _memory_dependent(program)
    pinned = _pinned_names(program)

    for block in program.blocks:
        new_block, count = _cse_block(block, mapping, {}, dependent, pinned)
        blocks.append(new_block)
        removed += count

    if not removed:
        return program, 0

    outputs = tuple(
        replace(value, name=mapping.get(value.name, value.name))
        for value in program.outputs
    )

    return replace(program, blocks=tuple(blocks), outputs=outputs), removed
