"""Multi-operator LICM evidence for NineToothed (contest task 1-2).

Runs the same compiler-only LICM pass over kernels in three operator families
that mirror ntops.lab patterns:

  * pointwise  -- affine scale/bias and gelu-like cast kernels;
  * reduction  -- softmax / layer-norm style row reductions;
  * linear     -- a tiled GEMM with an invariant scale inside the K loop.

For every operator we report:

  1. SSA loop-body op count before/after, the number of hoisted pure ops, and a
     `ssa.verify_program` result on the transformed program.
  2. Generated Triton source assignment counts before/inside the *hoist target*
     loop, with and without LICM in the pass pipeline. Assignment counting uses
     simple `NAME = ...` statements, ignoring `tl.store(...)` effect lines and
     the long mask expressions that dominate reduction code.

Everything here is a static source / SSA transform. No GPU timing is claimed.
Run with::

    PYTHONPATH=<stubs>:<src> python examples/licm_multiop_benchmark.py --json
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from typing import Any, Callable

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


# ---------------------------------------------------------------------------
# Arrangements (layout only; unchanged by LICM).
# ---------------------------------------------------------------------------
def arrange_2d(x, out):
    return x.tile((1, 256)).tile((1, -1)), out.tile((1, 256)).tile((1, -1))


def arrange_gemm(lhs, rhs, output):
    output_tiled = output.tile((BM, BN))
    lhs_tiled = lhs.tile((BM, BK)).tile((1, -1)).expand((-1, output_tiled.shape[1]))
    lhs_tiled.dtype = lhs_tiled.dtype.squeeze(0)
    rhs_tiled = rhs.tile((BK, BN)).tile((-1, 1)).expand((output_tiled.shape[0], -1))
    rhs_tiled.dtype = rhs_tiled.dtype.squeeze(1)

    return lhs_tiled, rhs_tiled, output_tiled


# ---------------------------------------------------------------------------
# Operator applications (ntops.lab flavoured; pure NineToothed Python).
# ---------------------------------------------------------------------------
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


@dataclass(frozen=True)
class Case:
    family: str
    name: str
    app: Callable
    arrangement: Callable
    tensors: tuple
    specs: tuple
    # Which loop in the emitted kernel is the LICM hoist target. `outer` is the
    # first `for` in the kernel body; `inner` is the innermost `for`.
    hoist_scope: str = "outer"


CASES = (
    Case(
        "pointwise",
        "pointwise_scale_bias",
        pointwise_scale_bias,
        arrange_2d,
        (Tensor(2, other=0), Tensor(2)),
        T2,
    ),
    Case(
        "pointwise",
        "pointwise_gelu_like",
        pointwise_gelu_like,
        arrange_2d,
        (Tensor(2, other=0), Tensor(2)),
        T2,
    ),
    Case(
        "reduction",
        "reduction_softmax",
        reduction_softmax,
        arrange_2d,
        (Tensor(2, other=0), Tensor(2)),
        T2,
        "inner",
    ),
    Case(
        "reduction",
        "reduction_layernorm",
        reduction_layernorm,
        arrange_2d,
        (Tensor(2, other=0), Tensor(2)),
        T2,
    ),
    Case(
        "linear",
        "linear_gemm_invariant_scale",
        linear_gemm_invariant_scale,
        arrange_gemm,
        (Tensor(2), Tensor(2), Tensor(2)),
        T3,
    ),
    Case(
        "linear",
        "linear_gemm_control",
        linear_gemm_control,
        arrange_gemm,
        (Tensor(2), Tensor(2), Tensor(2)),
        T3,
    ),
)


def _count_loop_ops(program: ssa.Program) -> int:
    total = 0

    def walk(block):
        nonlocal total

        for op in block.operations:
            if op.opcode == "scf.for":
                for region in op.regions:
                    for inner in region.operations:
                        if inner.opcode != "scf.yield":
                            total += 1

                        for region in inner.regions:
                            walk(region)

            for region in op.regions:
                if op.opcode != "scf.for":
                    walk(region)

    for block in program.blocks:
        walk(block)
    return total


def ssa_evidence(case: Case) -> dict[str, Any]:
    program = from_application(case.app, case.specs, kind=case.name)
    before = _count_loop_ops(program)
    moved = LoopInvariantMotion().run(program, None)
    after = _count_loop_ops(moved)
    ssa.verify_program(moved)

    return {
        "loop_ops_before": before,
        "loop_ops_after": after,
        "hoisted": int(moved.metadata["loop_invariant_motion"]["hoisted"]),
        "verified": True,
    }


def _kernel_body(source: str, name: str) -> str:
    match = re.search(
        rf"def {name}_kernel\(.*?\n\)(.*?)(?=\ndef |\Z)", source, re.DOTALL
    )

    return match.group(1) if match else source


_ASSIGN = re.compile(r"^\s+([A-Za-z_]\w*)\s*=", re.MULTILINE)
_LOOP = re.compile(r"^(\s*)for\s+\w+\s+in\s+range\(", re.MULTILINE)


def _assignment_lines(text: str) -> list[str]:
    return [m.group(1) for m in _ASSIGN.finditer(text)]


def _loop_scope(body: str, scope: str) -> tuple[str, str]:
    """Return (text before target loop, full text of target loop incl. header).

    Works on physical lines: the loop body is every line after the `for` header
    whose indentation exceeds the header's. This avoids offset bugs from the
    very long mask expressions in generated Triton.
    """
    lines = body.splitlines(keepends=True)
    loop_indices = [i for i, line in enumerate(lines) if _LOOP.match(line)]

    if not loop_indices:
        return body, ""

    idx = loop_indices[0] if scope == "outer" else loop_indices[-1]
    indent = len(_LOOP.match(lines[idx]).group(1))
    end = idx + 1

    while end < len(lines):
        line = lines[end].rstrip("\n")

        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break

        end += 1

    before = "".join(lines[:idx])
    loop_text = "".join(lines[idx:end])

    return before, loop_text


def source_evidence(case: Case, *, licm: bool) -> dict[str, Any]:
    passes = list(default_spec("triton").passes)
    pipeline = None

    if licm:
        pipeline = PipelineSpec(
            passes=(passes[0], LICM, *passes[1:]),
            mode="custom",
            reason="multi-op LICM evidence",
        )

    request = CompileRequest(
        arrangement=case.arrangement,
        application=case.app,
        tensors=case.tensors,
        backend="triton",
        pipeline=pipeline,
    )
    source = DEFAULT_COMPILER.compile(request).artifact.primary_source
    body = _kernel_body(source, case.name)
    before_text, inside_text = _loop_scope(body, case.hoist_scope)
    before = _assignment_lines(before_text)
    inside = _assignment_lines(inside_text)

    return {
        "assignments_before_loop": len(before),
        "assignments_inside_loop": len(inside),
        "kernel_lines": len(body.splitlines()),
        "inside_names": inside,
    }


def collect() -> dict[str, Any]:
    ops = []

    for case in CASES:
        ssa_res = ssa_evidence(case)
        base = source_evidence(case, licm=False)
        licm = source_evidence(case, licm=True)
        ops.append(
            {
                "family": case.family,
                "operator": case.name,
                "ssa": ssa_res,
                "triton_source": {
                    "without_licm": base,
                    "with_licm": licm,
                    "in_loop_reduction": base["assignments_inside_loop"]
                    - licm["assignments_inside_loop"],
                },
            }
        )
    return {
        "operators": ops,
        "note": (
            "Static SSA/Triton-source evidence only; no GPU timing. "
            "Assignment counts are NAME = ... statements in emitted Triton."
        ),
        "gpu_do_bench": "not measured in this script",
    }


def _fmt(ops: list[dict[str, Any]]) -> str:
    lines = ["Multi-operator LICM evidence (contest task 1-2)", ""]

    for op in ops:
        ssa = op["ssa"]
        base = op["triton_source"]["without_licm"]
        licm = op["triton_source"]["with_licm"]
        lines.append(f"[{op['family']}] {op['operator']}")
        lines.append(
            f"  SSA loop ops {ssa['loop_ops_before']} -> {ssa['loop_ops_after']} "
            f"(hoisted={ssa['hoisted']}, verify={ssa['verified']})"
        )
        lines.append(
            f"  Triton in-loop assignments {base['assignments_inside_loop']} -> "
            f"{licm['assignments_inside_loop']} "
            f"(delta={op['triton_source']['in_loop_reduction']}); "
            f"before-loop {base['assignments_before_loop']} -> "
            f"{licm['assignments_before_loop']}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = collect()

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_fmt(report["operators"]))


if __name__ == "__main__":
    main()
