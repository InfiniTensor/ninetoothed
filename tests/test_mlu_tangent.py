"""Select the MLU math intrinsic only for explicit tangent operations."""

import pytest

import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.compiler import lower, make


def _tile(data, out):
    return data.tile((256,)), out.tile((256,))


def _tangent(data, out):
    out = ntl.tan(data)  # noqa: F841


def _quotient(data, out):
    out = ntl.sin(data) / ntl.cos(data)  # noqa: F841


def _source(application, platform):
    return lower(
        _tile,
        application,
        (Tensor(1), Tensor(1)),
        backend="triton",
        platform=platform,
    ).primary_source


def test_mlu_tan_does_not_change_quotients_or_other_targets():
    assert "tl.tan(" in _source(_tangent, "generic")
    text = _source(_tangent, "cambricon-mlu590")
    assert "libdevice.tan(" in text and "tl.tan(" not in text
    division = _source(_quotient, "cambricon-mlu590")
    assert "tl.sin(" in division and "tl.cos(" in division
    assert "libdevice.tan(" not in division


def test_tangent_on_mlu():
    import torch

    pytest.importorskip("torch_mlu")

    if not torch.mlu.is_available():
        pytest.skip("requires MLU")

    x = torch.tensor(
        [
            0.0,
            -0.0,
            1.5707905292510986,
            -1.5707966089248657,
            1.5707943439483643,
            0.3,
            -3.5,
        ],
        dtype=torch.float32,
    ).repeat(39)
    kernel = make(
        _tile,
        _tangent,
        (Tensor(1), Tensor(1)),
        backend="triton",
        platform="cambricon-mlu590",
    )
    buf = torch.full((x.numel() + 26,), -9191.0, device="mlu")
    kernel(x.to("mlu"), buf[13:-13])
    host = buf.cpu()
    assert (host[:13] == -9191).all() and (host[-13:] == -9191).all()
    torch.testing.assert_close(
        host[13:-13], torch.tan(x.double()).float(), atol=1e-4, rtol=1e-4
    )
