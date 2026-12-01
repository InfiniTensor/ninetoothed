"""Integration check: LICM keeps real decomposed programs verifiable."""

from ninetoothed.backends.core import Target
from ninetoothed.compiler.loop_invariant import LoopInvariantMotion
from ninetoothed.compiler.passes import (
    HARDWARE_INDEPENDENT,
    lower_for_target,
    registered,
)
from ninetoothed.frontend.python import from_source
from ninetoothed.ir import TensorSpec, ssa


def _matmul_program():
    src = "\ndef matmul(a, b, out):\n    out = a @ b\n"
    tensors = (
        TensorSpec(ndim=2, shape=("m", "k"), dtype="float32", name="a"),
        TensorSpec(ndim=2, shape=("k", "n"), dtype="float32", name="b"),
        TensorSpec(ndim=2, shape=("m", "n"), dtype="float32", name="out"),
    )

    return from_source(src, tensors, kind="matmul")


def test_registered_as_default_disabled_hardware_independent():
    names = {d.name for d in registered(category=HARDWARE_INDEPENDENT)}
    assert "ssa.loop_invariant_motion" in names
    desc = next(d for d in registered() if d.name == "ssa.loop_invariant_motion")
    assert desc.default_enabled is False
    # Instantiating through the registry works.
    assert isinstance(desc.create(), LoopInvariantMotion)


def test_licm_preserves_verification_on_decomposed_matmul():
    lowered = lower_for_target(_matmul_program(), backend=Target.CUDA)
    moved = LoopInvariantMotion().run(lowered, None)
    # Must still satisfy every structured-SSA invariant.
    ssa.verify_program(moved)
    # No change to inputs/outputs/structure counts beyond hoisting.
    assert moved.inputs == lowered.inputs
    assert moved.outputs == lowered.outputs


def _tiled_normalize_program():
    """Build a real reduction kernel with an invariant dtype op in its first loop."""
    src = (
        "\ndef normalize(x, out):\n"
        "    accumulator = ntl.zeros(x.dtype.shape, dtype=ntl.float32)\n"
        "    for i in range(x.shape[0]):\n"
        "        block = ntl.cast(x[i], ntl.float32)\n"
        "        accumulator += block * block\n"
        "    scale = ntl.rsqrt(ntl.sum(accumulator) / x.source.shape[1] + 1e-5)\n"
        "    for i in range(x.shape[0]):\n"
        "        out[i] = x[i] * scale\n"
    )
    tensors = (
        TensorSpec(ndim=2, shape=("m", "k"), dtype="float32", name="x"),
        TensorSpec(ndim=2, shape=("m", "k"), dtype="float32", name="out"),
    )

    return from_source(src, tensors, kind="tiled_normalize")


def test_licm_hoists_invariant_dtype_in_real_reduction():
    """ntops-style reduction: one dtype.constant is cross-iteration invariant."""
    program = _tiled_normalize_program()
    moved = LoopInvariantMotion().run(program, None)
    ssa.verify_program(moved)
    assert moved.metadata["loop_invariant_motion"]["hoisted"] == 1
    # The hoisted value is a scalar dtype constant from the first loop body.
    assert moved.metadata["loop_invariant_motion"]["values"]
