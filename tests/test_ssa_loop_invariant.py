"""Tests for the loop-invariant code motion pass (standalone, no GPU)."""

from ninetoothed.compiler.loop_invariant import LoopInvariantMotion
from ninetoothed.ir import ssa


def _scalar_type():
    return ssa.Type(kind="scalar", dtype="float32")


def _index_type():
    return ssa.Type(kind="index")


def _program_with_loop(invariant_ops):
    """Build a program: one scf.for body containing ``invariant_ops``."""
    x = ssa.Value(name="x", type=_scalar_type())
    out = ssa.Value(name="out", type=_scalar_type())
    iv = ssa.Value(name="%iv", type=_index_type())
    acc = ssa.Value(name="%acc", type=_scalar_type())
    result = ssa.Value(name="%loop_res", type=_scalar_type())

    body_ops = list(invariant_ops) + [
        ssa.Operation(opcode="scf.yield", operands=("%acc_next",))
    ]
    loop = ssa.Operation(
        opcode="scf.for",
        operands=("%zero", "%bound", "%one", "%acc"),
        results=(result,),
        regions=(ssa.Block(name="loop", args=(iv, acc), operations=tuple(body_ops)),),
    )
    store = ssa.Operation(opcode="mem.store", operands=(result.name, out.name))
    entry = ssa.Block(name="entry", operations=(loop, store))

    return ssa.Program(
        kind="test_licm", inputs=(x, out), outputs=(out,), blocks=(entry,)
    )


def _opcodes(program):
    result = []

    for block in program.blocks:
        for op in block.operations:
            result.append(op.opcode)

            for region in op.regions:
                result.extend(inner.opcode for inner in region.operations)
    return result


def test_hoists_invariant_expression_before_loop():
    """A shape.dim depending only on a program input must move out."""
    dim = ssa.Operation(
        opcode="shape.dim",
        operands=("x",),
        results=(ssa.Value(name="%dim", type=_index_type()),),
        attrs={"dim": 0},
    )
    loop_body = [
        dim,
        ssa.Operation(
            opcode="scf.yield",
            operands=("%acc",),
        ),
    ]
    program = _program_with_loop(loop_body)

    moved = LoopInvariantMotion().run(program, None)

    # Shape.dim now appears in the entry block before scf.for.
    entry_ops = [op.opcode for op in moved.blocks[0].operations]
    assert "shape.dim" in entry_ops
    assert entry_ops.index("shape.dim") < entry_ops.index("scf.for")
    # It is gone from inside the loop.
    loop = moved.blocks[0].operations[entry_ops.index("scf.for")]
    assert "shape.dim" not in [op.opcode for op in loop.regions[0].operations]
    assert moved.metadata["loop_invariant_motion"]["hoisted"] == 1


def test_keeps_induction_dependent_expression_in_loop():
    """An arith op consuming the induction variable must NOT be hoisted."""
    dep = ssa.Operation(
        opcode="arith.mul",
        operands=("%iv", "%acc"),
        results=(ssa.Value(name="%acc_next", type=_scalar_type()),),
    )
    program = _program_with_loop([dep])

    moved = LoopInvariantMotion().run(program, None)

    assert moved.metadata["loop_invariant_motion"]["hoisted"] == 0
    loop = next(op for op in moved.blocks[0].operations if op.opcode == "scf.for")
    assert "arith.mul" in [op.opcode for op in loop.regions[0].operations]


def test_hoists_chain_in_order():
    """A chain of invariant ops moves out in original relative order."""
    a = ssa.Operation(
        opcode="shape.dim",
        operands=("x",),
        results=(ssa.Value(name="%dim", type=_index_type()),),
        attrs={"dim": 1},
    )
    b = ssa.Operation(
        opcode="arith.mul",
        operands=("%dim", "%dim"),
        results=(ssa.Value(name="%sq", type=_index_type()),),
    )
    program = _program_with_loop([a, b])

    moved = LoopInvariantMotion().run(program, None)

    entry_ops = [op.opcode for op in moved.blocks[0].operations]
    assert (
        entry_ops.index("shape.dim")
        < entry_ops.index("arith.mul")
        < entry_ops.index("scf.for")
    )
    assert moved.metadata["loop_invariant_motion"]["hoisted"] == 2
