"""Tests for Triton emitter index/mask simplification and block sizing."""

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor, block_size


def _abs_kernel():
    tile = block_size()

    def arrangement(x, out):
        return x.tile((tile,)), out.tile((tile,))

    def application(x, out):
        out = ntl.where(x < 0.0, -x, x)

    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(1), Tensor(1)),
        kernel_name="test_emit_simplify_abs",
    )


def _reduce_kernel():
    def arrangement(x, out):
        return x.tile((-1, 32)), out.tile((-1,))

    def application(x, out):
        out = ntl.sum(x, axis=1)

    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(2), Tensor(1)),
        kernel_name="test_emit_simplify_reduce",
    )


def test_elementwise_kernel_uses_larger_block_and_simple_mask():
    source = _abs_kernel()._compilation.artifact.primary_source

    assert "block = 1024" in source
    # The bounds check is a single flat-index comparison, not a conjunction
    # of six per-coordinate checks with a tile round-trip.
    assert "mask=(mask) & ((index) < (" in source
    assert source.count("(index) >= 0") == 0


def test_generated_source_is_syntactically_valid():
    for kernel in (_abs_kernel(), _reduce_kernel()):
        source = kernel._compilation.artifact.primary_source
        compile(source, kernel._compilation.artifact.kernel_name, "exec")


def test_reduction_kernel_keeps_default_block():
    source = _reduce_kernel()._compilation.artifact.primary_source

    assert "block = 256" in source


def test_multidimensional_kernel_keeps_default_block():
    import ninetoothed

    tile = block_size()

    def arrangement(x, out):
        return x.tile((tile, tile)), out.tile((tile, tile))

    def application(x, out):
        out = ntl.where(x < 0.0, -x, x)

    kernel = ninetoothed.make(
        arrangement,
        application,
        (Tensor(2), Tensor(2)),
        kernel_name="test_emit_simplify_2d",
    )
    source = kernel._compilation.artifact.primary_source

    assert "block = 256" in source
