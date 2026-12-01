import pytest
import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor


def test_whole_dimension_tiles_have_one_tile():
    assert str(Tensor(2).tile((1, -1)).shape[1]) == "1"
    assert [str(size) for size in Tensor(2).tile((-1, -1)).shape] == ["1", "1"]


def test_explicit_strides_and_dilation_keep_the_general_formula():
    assert "//" in str(Tensor(2).tile((1, -1), strides=(1, 2)).shape[1])
    assert "//" in str(Tensor(2).tile((-1, -1), dilation=(1, 2)).shape[1])


def test_literal_zero_symbol_keeps_the_static_zero_stride_contract():
    static = Tensor(shape=(0,)).tile((-1,))
    symbolic_literal = Tensor(shape=(Symbol("0"),)).tile((-1,))
    assert symbolic_literal.shape == static.shape


def _make(arrangement, application, name, other=0):
    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(2, other=other), Tensor(2)),
        kernel_name=name,
    )


def _softmax(x, out):
    e = ntl.exp(x - ntl.max(x, axis=1)[:, None])
    out = e / ntl.sum(e, axis=1)[:, None]  # noqa: F841


def _column_centre(x, out):
    out = x - ntl.sum(x, axis=0)[None, :]  # noqa: F841


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_whole_empty_reduction_writes_the_sum_identity():
    def arrangement(x, out):
        return x.tile((1, -1)), out.tile((1, 1))

    def application(x, out):
        out = ntl.sum(x, axis=1)[:, None]  # noqa: F841

    kernel = _make(arrangement, application, "empty_whole_sum")
    x = torch.empty(3, 0, device="cuda")
    out = torch.full((3, 1), 7.0, device="cuda")
    kernel(x, out)
    torch.testing.assert_close(out, x.sum(1, keepdim=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(5, 7), (33, 1), (1, 300), (64, 64), (0, 5), (3, 0)])
def test_whole_dimension_tiles_match_torch(shape):
    rows = _make(
        lambda x, out: (x.tile((1, -1)), out.tile((1, -1))),
        _softmax,
        "whole_rows",
        other=float("-inf"),
    )
    columns = _make(
        lambda x, out: (x.tile((-1, 1)), out.tile((-1, 1))),
        _column_centre,
        "whole_columns",
    )
    x = torch.randn(shape, device="cuda")

    out = torch.zeros_like(x)
    rows(x, out)
    torch.testing.assert_close(out, torch.softmax(x, dim=1))

    out = torch.zeros_like(x)
    columns(x, out)
    torch.testing.assert_close(out, x - x.sum(dim=0, keepdim=True))
