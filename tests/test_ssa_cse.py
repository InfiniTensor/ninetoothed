import struct
from dataclasses import replace

import pytest
import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.compiler.cse import eliminate_common_subexpressions
from ninetoothed.ir import ssa

F32 = ssa.Type(kind="tensor", shape=("4",), dtype="float32")


def _op(opcode, operands, result=None, **attrs):
    results = (ssa.Value(name=result, type=F32),) if result else ()

    return ssa.Operation(opcode=opcode, operands=operands, results=results, attrs=attrs)


def _program(*operations):
    return ssa.Program(
        kind="test",
        inputs=(ssa.Value(name="x", type=F32), ssa.Value(name="y", type=F32)),
        blocks=(ssa.Block(operations=operations),),
    )


def _ops(program):
    return program.blocks[0].operations


def test_duplicate_pure_operations_are_merged_and_uses_renamed():
    program, removed = eliminate_common_subexpressions(
        _program(
            _op("arith.add", ("x", "y"), "%1"),
            _op("arith.add", ("x", "y"), "%2"),
            _op("tensor.view", ("%1",), "%3", subscript="(:, None)"),
            _op("tensor.view", ("%2",), "%4", subscript="(:, None)"),
            _op("arith.mul", ("%3", "%4"), "%5"),
            _op("mem.store", ("%5", "out")),
        )
    )

    assert removed == 2
    assert [op.results[0].name for op in _ops(program) if op.results] == [
        "%1",
        "%3",
        "%5",
    ]
    assert _ops(program)[2].operands == ("%3", "%3")


def test_cse_keeps_distinct_public_results():
    first = _op("arith.add", ("x", "y"), "%first")
    second = _op("arith.add", ("x", "y"), "%second")
    program = replace(_program(first, second), outputs=first.results + second.results)
    ssa.verify_program(program, strict_types=True)
    optimized, _ = eliminate_common_subexpressions(program)
    ssa.verify_program(optimized, strict_types=True)
    assert optimized.outputs == program.outputs


def test_different_attributes_or_effects_are_not_merged():
    program, removed = eliminate_common_subexpressions(
        _program(
            _op("tensor.view", ("x",), "%1", subscript="(:, None)"),
            _op("tensor.view", ("x",), "%2", subscript="(None, :)"),
            _op("mem.store", ("%1", "out")),
            _op("mem.store", ("%1", "out")),
            _op("math.rand", ("x",), "%3"),
            _op("math.rand", ("x",), "%4"),
        )
    )

    assert removed == 0
    assert len(_ops(program)) == 6


def test_values_defined_in_a_region_do_not_leak_out():
    inner = ssa.Block(operations=(_op("arith.add", ("x", "y"), "%2"),))
    loop = ssa.Operation(opcode="scf.for", operands=(), regions=(inner,))
    program, removed = eliminate_common_subexpressions(
        _program(
            _op("arith.add", ("x", "y"), "%1"),
            loop,
            _op("arith.add", ("x", "y"), "%3"),
            _op("mem.store", ("%3", "out")),
        )
    )

    # The region reuses the dominating outer value; the outer duplicate is
    # merged with the first outer definition, never with the region value.
    assert removed == 2
    assert _ops(program)[-1].operands == ("%1", "out")


def test_sibling_branches_only_reuse_their_own_definitions():
    condition = ssa.Value(name="condition", type=ssa.Type(kind="scalar", dtype="bool"))

    def branch(first, second):
        return ssa.Block(
            operations=(
                _op("arith.add", ("x", "y"), first),
                _op("arith.add", ("x", "y"), second),
                _op("scf.yield", (second,)),
            )
        )

    select = ssa.Operation(
        opcode="scf.if",
        operands=("condition",),
        results=(ssa.Value(name="%r", type=F32),),
        regions=(branch("%left", "%left2"), branch("%right", "%right2")),
    )
    program = _program(select)
    program = replace(
        program, inputs=(*program.inputs, condition), outputs=select.results
    )
    ssa.verify_program(program, strict_types=True)
    optimized, removed = eliminate_common_subexpressions(program)
    ssa.verify_program(optimized, strict_types=True)
    assert removed == 2
    assert [b.operations[-1].operands for b in _ops(optimized)[0].regions] == [
        ("%left",),
        ("%right",),
    ]


def test_memory_reads_are_not_merged_across_stores():
    inner = ssa.Block(
        operations=(
            _op("mem.store", ("%1", "x"), target="x"),
            _op("arith.add", ("x", "y"), "%3"),
        )
    )
    loop = ssa.Operation(opcode="scf.for", operands=(), regions=(inner,))
    program, removed = eliminate_common_subexpressions(
        _program(
            _op("arith.constant", (), "%0", value=1),
            _op("arith.add", ("x", "y"), "%1"),
            _op("mem.store", ("%1", "y"), target="y"),
            _op("arith.constant", (), "%4", value=1),
            _op("arith.add", ("x", "y"), "%2"),
            loop,
            _op("arith.add", ("x", "y"), "%5"),
        )
    )

    # Only the memory-independent constant is merged; every read of ``x`` or
    # ``y`` after a store (including inside a loop that stores) is kept.
    assert removed == 1
    assert [op.opcode for op in _ops(program)].count("arith.add") == 3
    assert [op.opcode for op in _ops(program)[4].regions[0].operations] == [
        "mem.store",
        "arith.add",
    ]


def test_opaque_external_call_invalidates_memory_dependent_expressions():
    update = _op("call.update", ("x",), "%updated", callee="extension.update")
    program = replace(
        _program(
            _op("arith.add", ("x", "y"), "%before"),
            update,
            _op("arith.add", ("x", "y"), "%after"),
        ),
        metadata={"external_calls": ((update.opcode, update.attrs["callee"], 1),)},
    )
    ssa.verify_program(program, strict_types=True)
    optimized, _ = eliminate_common_subexpressions(program)
    assert _ops(optimized) == _ops(program)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reads_after_writing_back_a_parameter_see_the_new_value():
    def arrangement(x, y):
        return x.tile((4,)), y.tile((4,))

    def application(x, y):
        y = x + 1  # noqa: F841
        x = y * 2  # noqa: F841
        y = x + 1  # noqa: F841

    kernel = ninetoothed.make(
        arrangement, application, (Tensor(1), Tensor(1)), kernel_name="cse_rw"
    )
    x = torch.arange(8.0, device="cuda")
    y = torch.zeros(8, device="cuda")
    expected_x = (x + 1) * 2

    kernel(x, y)

    torch.testing.assert_close(x, expected_x)
    torch.testing.assert_close(y, expected_x + 1)


def _row_kernel(application, name):
    def arrangement(x, out):
        return x.tile((1, -1)), out.tile((1, -1))

    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(2, other=float("-inf")), Tensor(2)),
        kernel_name=name,
    )


def _log_softmax(x, out):
    value = x.to(ntl.float32)
    m = ntl.max(value, axis=1)
    e = ntl.exp(value - m[:, None])
    out = value - m[:, None] - ntl.log(ntl.sum(e, axis=1))[:, None]  # noqa: F841


def _softmax(x, out):
    value = x.to(ntl.float32)
    e = ntl.exp(value - ntl.max(value, axis=1)[:, None])
    out = e / ntl.sum(e, axis=1)[:, None]  # noqa: F841


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(7, 3), (64, 32), (100, 1000)])
@pytest.mark.parametrize(
    "application, reference",
    [(_log_softmax, torch.log_softmax), (_softmax, torch.softmax)],
)
def test_row_normalizations_match_torch(application, reference, shape):
    kernel = _row_kernel(application, f"cse_{application.__name__.strip('_')}")
    x = torch.randn(shape, device="cuda")
    out = torch.empty_like(x)

    kernel(x, out)

    torch.testing.assert_close(out, reference(x, dim=1), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_row_normalization_rejects_mismatched_output_rows():
    kernel = _row_kernel(_softmax, "cse_softmax_guard")
    x = torch.randn(64, 32, device="cuda")

    with pytest.raises(ValueError, match="do not match"):
        kernel(x, torch.empty(64, 16, device="cuda"))


def test_signed_zero_constants_are_not_merged():
    program, removed = eliminate_common_subexpressions(
        _program(
            _op("arith.constant", (), "%0", value=0.0),
            _op("arith.constant", (), "%1", value=-0.0),
            _op("arith.constant", (), "%2", value=0),
            _op("arith.constant", (), "%3", value=False),
        )
    )

    assert removed == 0
    assert len(_ops(program)) == 4


def test_nan_constants_keep_their_sign_and_payload():
    bits = ("7ff8000000000001", "fff8000000000001", "7ff8000000000002")
    scalar = ssa.Type(kind="scalar", dtype="float64")
    constants = tuple(
        ssa.Operation(
            opcode="arith.constant",
            results=(ssa.Value(name=f"%{i}", type=scalar),),
            attrs={"value": struct.unpack(">d", bytes.fromhex(pattern))[0]},
        )
        for i, pattern in enumerate((*bits, bits[0]))
    )
    program, removed = eliminate_common_subexpressions(_program(*constants))

    assert removed == 1
    actual = tuple(struct.pack(">d", op.attrs["value"]).hex() for op in _ops(program))
    assert actual == bits


def test_names_held_in_attributes_are_renamed():
    body = ssa.Block(
        operations=(_op("mem.store", ("x", "out"), target="out", indices=("%1",)),)
    )
    loop = ssa.Operation(
        opcode="scf.for",
        operands=("%1",),
        attrs={"iter_args": ({"name": "acc", "initial": "%1"},)},
        regions=(body,),
    )
    program, removed = eliminate_common_subexpressions(
        _program(
            _op("arith.constant", (), "%0", value=1),
            _op("arith.constant", (), "%1", value=1),
            loop,
        )
    )

    assert removed == 1
    loop = _ops(program)[1]
    assert loop.operands == ("%0",)
    assert loop.attrs["iter_args"][0]["initial"] == "%0"
    assert loop.regions[0].operations[0].attrs["indices"] == ("%0",)


def _vector_kernel(application, name):
    def arrangement(x, out):
        return x.tile((16,)), out.tile((16,))

    return ninetoothed.make(
        arrangement, application, (Tensor(1), Tensor(1)), kernel_name=name
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_duplicate_loop_initial_values_and_store_indices_compile():
    def accumulators(x, out):
        s = 0.0
        t = 0.0

        for _ in range(4):
            s = s + 1.0
            t = t + 2.0

        out = x + s * t  # noqa: F841

    def shifted_copy(x, out):
        for i in range(3):
            out[i + 1] = x[i + 1]

    def generic_dtype(x, out):
        out = x.to(out.dtype) + ntl.zeros((16,), dtype=out.dtype)  # noqa: F841

    x = torch.arange(16.0, device="cuda")

    out = torch.zeros(16, device="cuda")
    _vector_kernel(accumulators, "cse_accumulators")(x, out)
    torch.testing.assert_close(out, x + 32)

    out = torch.zeros(16, device="cuda")
    _vector_kernel(shifted_copy, "cse_shifted_copy")(x, out)
    torch.testing.assert_close(out[:4], torch.tensor([0.0, 1.0, 2.0, 3.0]).cuda())

    out = torch.zeros(16, device="cuda")
    _vector_kernel(generic_dtype, "cse_generic_dtype")(x, out)
    torch.testing.assert_close(out, x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_row_normalization_checks_every_symbolic_dimension():
    def arrangement(x, out):
        return x.tile((1, -1, -1)), out.tile((1, -1, -1))

    def application(x, out):
        out = x - ntl.max(x, axis=-1)[:, :, None]  # noqa: F841

    kernel = ninetoothed.make(
        arrangement,
        application,
        (Tensor(3, other=float("-inf")), Tensor(3)),
        kernel_name="cse_rows_3d",
    )
    x = torch.randn(2, 4, 8, device="cuda")

    # Equal products (4 * 8 == 8 * 4) but different tile shapes.
    with pytest.raises(ValueError, match="do not match"):
        kernel(x, torch.empty(2, 8, 4, device="cuda"))

    out = torch.empty_like(x)
    kernel(x, out)
    torch.testing.assert_close(out, x - x.amax(-1, keepdim=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_rows_wider_than_the_vector_limit_use_the_scalar_fallback():
    kernel = _row_kernel(_softmax, "cse_softmax_wide")
    x = torch.randn(2, (1 << 20) + 1, device="cuda")
    out = torch.empty_like(x)

    kernel(x, out)

    torch.testing.assert_close(out, torch.softmax(x, dim=1), atol=1e-6, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("output_shape", [(2, 1), (1, (1 << 20) + 1)])
def test_wide_rows_validate_output_before_scalar_fallback(monkeypatch, output_shape):
    from ninetoothed.compiler.driver import DEFAULT_COMPILER

    kernel = _row_kernel(_softmax, "cse_wide_shape_guard")
    x = torch.empty(2, (1 << 20) + 1, device="cuda")
    out = torch.empty(output_shape, device="cuda")
    monkeypatch.setattr(
        DEFAULT_COMPILER,
        "materialize",
        lambda *a, **kw: pytest.fail("Entered fallback."),
    )

    with pytest.raises(ValueError, match="do not match"):
        kernel(x, out)


def test_aot_does_not_emit_a_row_schedule_that_requires_jit_shape_checks(
    tmp_path, monkeypatch
):
    from ninetoothed.backends.materializers import triton
    from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest

    def arrangement(x, out):
        return x.tile((1, -1)), out.tile((1, -1))

    request = CompileRequest(
        arrangement=arrangement,
        application=_softmax,
        tensors=(Tensor(2, dtype="float32"), Tensor(2, dtype="float32")),
        backend="triton",
        num_warps=4,
        num_stages=1,
        max_num_configs=1,
    )
    compilation = DEFAULT_COMPILER.compile(request)
    reduction = compilation.artifact.metadata["ssa_schedule"]["reduction"]
    assert reduction["shape_constraints"]

    class SignatureReady(Exception):
        pass

    def check_signature(compilation, source, library):
        triton._compile_signature(compilation)
        reduction = compilation.artifact.metadata["ssa_schedule"]["reduction"]
        assert reduction["mode"] == "scalar-fallback"
        raise SignatureReady

    monkeypatch.setattr(triton, "_ensure_aot_library", check_signature)

    with pytest.raises(SignatureReady):
        DEFAULT_COMPILER.materialize(compilation, output_dir=tmp_path, mode="aot")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_row_vector_launch_checks_are_cached_across_tuning_candidates(monkeypatch):
    import sympy

    kernel = _row_kernel(_softmax, "cse_softmax_cached_checks")
    x = torch.randn(64, 32, device="cuda")
    out = torch.empty_like(x)

    for _ in range(3):
        kernel(x, out)

    calls = []
    original = sympy.Basic.subs
    monkeypatch.setattr(
        sympy.Basic, "subs", lambda *a, **k: calls.append(1) or original(*a, **k)
    )

    for _ in range(5):
        kernel(x, out)

    assert not calls
    torch.testing.assert_close(out, torch.softmax(x, dim=1))
