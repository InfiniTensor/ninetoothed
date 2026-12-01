"""LICM generality: the pass helps several ntops-style operator families.

These tests exercise the compiler-only LICM pass on kernels shaped like the
operators named by the competition (pointwise, reduction, linear/GEMM). Every
case is checked at the SSA level (invariant ops hoisted, program still verifies)
and at the emitted-source level (in-loop assignments decrease). All checks are
static; no GPU timing is involved.
"""

import re

import pytest

import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor
from ninetoothed.compiler.driver import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.loop_invariant import LoopInvariantMotion
from ninetoothed.compiler.passes import PipelineSpec, default_spec
from ninetoothed.frontend.python import from_application
from ninetoothed.ir import TensorSpec, ssa

LICM = "ssa.loop_invariant_motion"
BM = Symbol("BLOCK_SIZE_M", meta=True)
BN = Symbol("BLOCK_SIZE_N", meta=True)
BK = Symbol("BLOCK_SIZE_K", meta=True)


def arrange_2d(x, out):
    return x.tile((1, 256)).tile((1, -1)), out.tile((1, 256)).tile((1, -1))


def arrange_gemm(lhs, rhs, output):
    out_tiled = output.tile((BM, BN))
    lhs_tiled = lhs.tile((BM, BK)).tile((1, -1)).expand((-1, out_tiled.shape[1]))
    lhs_tiled.dtype = lhs_tiled.dtype.squeeze(0)
    rhs_tiled = rhs.tile((BK, BN)).tile((-1, 1)).expand((out_tiled.shape[0], -1))
    rhs_tiled.dtype = rhs_tiled.dtype.squeeze(1)

    return lhs_tiled, rhs_tiled, out_tiled


def pointwise_scale_bias(x, out):
    for i in range(x.shape[0]):
        scale = x.shape[1] + 2
        bias = scale * 3
        out[i] = x[i] * scale + bias


def pointwise_gelu_like(x, out):
    for i in range(x.shape[0]):
        one = ntl.cast(1.0, ntl.float32)
        c = ntl.float32  # noqa: F841  (invariant dtype hoisted by LICM)
        out[i] = x[i] * one


def reduction_softmax(x, out):
    accumulator = ntl.zeros(x.dtype.shape, dtype=ntl.float32)

    for i in range(x.shape[0]):
        scale = 1.0 / x.shape[1]
        block = ntl.cast(x[i], ntl.float32)
        accumulator += block * scale

    final = ntl.rsqrt(ntl.sum(accumulator) + 1e-5)

    for i in range(x.shape[0]):
        out[i] = x[i] * final


def reduction_layernorm(x, out):
    for i in range(x.shape[0]):
        d = ntl.float32
        c = ntl.cast(1.0, d)
        b = x[i] * c
        out[i] = b


def linear_gemm_invariant_scale(lhs, rhs, output):
    accumulator = ntl.zeros(output.shape, dtype=ntl.float32)

    for k in range(lhs.shape[0]):
        scale = output.shape[1] + 1
        accumulator += ntl.dot(lhs[k], rhs[k]) * scale

    output = accumulator.to(ntl.float16)


def linear_gemm_control(lhs, rhs, output):
    accumulator = ntl.zeros(output.shape, dtype=ntl.float32)

    for k in range(lhs.shape[0]):
        accumulator += ntl.dot(lhs[k], rhs[k])

    output = accumulator.to(ntl.float16)


T2 = (
    TensorSpec(ndim=2, shape=("m", "k"), dtype="float32", name="x"),
    TensorSpec(ndim=2, shape=("m", "k"), dtype="float32", name="out"),
)
T3 = (
    TensorSpec(ndim=2, shape=("m", "k"), dtype="float32", name="lhs"),
    TensorSpec(ndim=2, shape=("k", "n"), dtype="float32", name="rhs"),
    TensorSpec(ndim=2, shape=("m", "n"), dtype="float32", name="output"),
)

CASES = [
    pytest.param(
        "pointwise",
        pointwise_scale_bias,
        arrange_2d,
        (Tensor(2, other=0), Tensor(2)),
        T2,
        5,
        "outer",
        id="pointwise-affine",
    ),
    pytest.param(
        "pointwise",
        pointwise_gelu_like,
        arrange_2d,
        (Tensor(2, other=0), Tensor(2)),
        T2,
        4,
        "outer",
        id="pointwise-gelu",
    ),
    pytest.param(
        "reduction",
        reduction_softmax,
        arrange_2d,
        (Tensor(2, other=0), Tensor(2)),
        T2,
        4,
        "inner",
        id="reduction-softmax",
    ),
    pytest.param(
        "reduction",
        reduction_layernorm,
        arrange_2d,
        (Tensor(2, other=0), Tensor(2)),
        T2,
        3,
        "outer",
        id="reduction-layernorm",
    ),
    pytest.param(
        "linear",
        linear_gemm_invariant_scale,
        arrange_gemm,
        (Tensor(2), Tensor(2), Tensor(2)),
        T3,
        3,
        "outer",
        id="linear-gemm",
    ),
]


def _count_loop_ops(program):
    total = 0

    def walk(block):
        nonlocal total

        for op in block.operations:
            if op.opcode == "scf.for":
                for region in op.regions:
                    for inner in region.operations:
                        if inner.opcode != "scf.yield":
                            total += 1

                        for sub in inner.regions:
                            walk(sub)

            for region in op.regions:
                if op.opcode != "scf.for":
                    walk(region)

    for block in program.blocks:
        walk(block)
    return total


def _emit_in_loop_assignments(app, arrangement, tensors, *, licm, scope="outer"):
    """Count NAME = ... statements inside the first emitted kernel loop."""
    passes = list(default_spec("triton").passes)
    pipeline = None

    if licm:
        pipeline = PipelineSpec(
            passes=(passes[0], LICM, *passes[1:]),
            mode="custom",
            reason="test LICM generality",
        )

    request = CompileRequest(
        arrangement=arrangement,
        application=app,
        tensors=tensors,
        backend="triton",
        pipeline=pipeline,
    )
    source = DEFAULT_COMPILER.compile(request).artifact.primary_source
    body = re.search(
        rf"def {app.__name__}_kernel\(.*?\n\)(.*?)(?=\ndef |\Z)", source, re.DOTALL
    )
    text = body.group(1) if body else source
    lines = text.splitlines(keepends=True)
    loop_indices = [
        i
        for i, line in enumerate(lines)
        if re.match(r"^\s*for\s+\w+\s+in\s+range\(", line)
    ]

    if not loop_indices:
        return len(re.findall(r"^\s+\w+\s*=", text, re.MULTILINE))

    idx = loop_indices[0] if scope == "outer" else loop_indices[-1]
    indent = len(re.match(r"^(\s*)for", lines[idx]).group(1))
    end = idx + 1

    while end < len(lines):
        line = lines[end].rstrip("\n")

        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break

        end += 1
    return len(re.findall(r"^\s+\w+\s*=", "".join(lines[idx:end]), re.MULTILINE))


@pytest.mark.parametrize(
    "family,app,arrangement,tensors,specs,expected_hoist,scope", CASES
)
def test_licm_hoists_invariant_ops_across_operators(
    family, app, arrangement, tensors, specs, expected_hoist, scope
):
    program = from_application(app, specs, kind=app.__name__)
    moved = LoopInvariantMotion().run(program, None)
    ssa.verify_program(moved)
    assert moved.metadata["loop_invariant_motion"]["hoisted"] == expected_hoist
    assert _count_loop_ops(moved) < _count_loop_ops(program)


@pytest.mark.parametrize(
    "family,app,arrangement,tensors,specs,expected_hoist,scope", CASES
)
def test_licm_reduces_emitted_in_loop_assignments(
    family, app, arrangement, tensors, specs, expected_hoist, scope
):
    base = _emit_in_loop_assignments(app, arrangement, tensors, licm=False, scope=scope)
    licm = _emit_in_loop_assignments(app, arrangement, tensors, licm=True, scope=scope)
    # Invariant statements leave the loop body in every operator family.
    assert licm < base


def test_licm_conservative_on_pure_matmul():
    program = from_application(linear_gemm_control, T3, kind="matmul_control")
    moved = LoopInvariantMotion().run(program, None)
    ssa.verify_program(moved)
    assert moved.metadata["loop_invariant_motion"]["hoisted"] == 0
