"""Regression test for the generic parallel prefix-scan primitive."""

import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor
from tests.utils import get_available_devices


def _arrangement(x, out):
    return x.tile((16,)), out.tile((16,))


def _application(x, out):
    out = ntl.associative_scan(x)


def _make():
    return ninetoothed.make(
        _arrangement,
        _application,
        (Tensor(1), Tensor(1)),
        kernel_name="test_associative_scan",
        block_size=16,
        max_num_configs=1,
    )


def test_lowers_to_triton_associative_scan():
    kernel = _make()
    source = open(kernel._source).read()

    assert "tl.associative_scan(" in source
    assert "combine_fn=_nt_add" in source
    assert "def _nt_add(left, right):" in source
    assert "block = 16" in source


def test_prefix_scan_matches_cumsum():
    (device,) = get_available_devices()

    kernel = _make()
    x = torch.arange(64, device=device, dtype=torch.float32)
    out = torch.empty_like(x)
    kernel(x, out)

    expected = torch.cat(
        [torch.cumsum(chunk, dim=0) for chunk in x.reshape(4, 16)]
    )
    assert torch.allclose(out, expected)
