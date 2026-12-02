"""Integration tests for LICM's effect on generated Triton source.

These tests run without a GPU or a Triton installation: source emission is a
pure text transform in NineToothed.  They assert that values hoisted by the
SSA pass are not silently rematerialized inside the loop by the demand-driven
emitter.
"""

import re

from ninetoothed import Tensor
from ninetoothed.compiler.driver import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.passes import PipelineSpec, default_spec

LICM = "ssa.loop_invariant_motion"


def _arrangement(x, out):
    return x.tile((1, 256)).tile((1, -1)), out.tile((1, 256)).tile((1, -1))


def _application(x, out):
    for i in range(x.shape[0]):
        scale = x.shape[1] + 2  # Invariant across iterations.
        out[i] = x[i] + scale


def _source(licm: bool) -> str:
    passes = list(default_spec("triton").passes)
    pipeline = None

    if licm:
        pipeline = PipelineSpec(
            passes=(passes[0], LICM, *passes[1:]),
            mode="custom",
            reason="test LICM source emission",
        )

    request = CompileRequest(
        arrangement=_arrangement,
        application=_application,
        tensors=(Tensor(2, other=0), Tensor(2)),
        backend="triton",
        pipeline=pipeline,
    )

    return DEFAULT_COMPILER.compile(request).artifact.primary_source


def _assignments(text: str) -> int:
    return len(re.findall(r"^\s+\w+\s*=", text, re.MULTILINE))


def _kernel_parts(source: str) -> tuple[str, str]:
    match = re.search(
        r"def _application_kernel\(.*?\n\)(.*?)(?=\ndef |\Z)", source, re.DOTALL
    )
    body = match.group(1) if match else source
    before, separator, inside = body.partition("for loop_i")

    return before, inside if separator else ""


def test_licm_moves_invariant_assignments_out_of_triton_loop():
    base_before, base_inside = _kernel_parts(_source(licm=False))
    licm_before, licm_inside = _kernel_parts(_source(licm=True))

    assert _assignments(licm_inside) < _assignments(base_inside)
    assert _assignments(licm_before) > _assignments(base_before)


def test_licm_keeps_invariant_assignments_total_unchanged():
    """LICM relocates work; it must not add or drop emitted statements."""
    base_before, base_inside = _kernel_parts(_source(licm=False))
    licm_before, licm_inside = _kernel_parts(_source(licm=True))

    total_base = _assignments(base_before) + _assignments(base_inside)
    total_licm = _assignments(licm_before) + _assignments(licm_inside)
    assert total_licm == total_base
