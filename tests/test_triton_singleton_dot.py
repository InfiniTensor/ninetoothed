from dataclasses import replace

import pytest
import torch

import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.passes import default_spec
from tests.utils import get_available_devices

PASS = "ssa.triton.singleton_dot"


def _arrangement(a, b, out):
    return a.tile((-1, -1)), b.tile((-1, -1)), out.tile((-1, -1))


def _application(a, b, out):
    out = ntl.dot(a.to(a.dtype), b).to(ntl.float32)  # noqa: F841


def _request(m=1, k=32, n=16, dtype="float16"):
    passes = list(default_spec("triton").passes)
    passes.insert(passes.index("ssa.decompose_linalg"), PASS)

    return CompileRequest(
        arrangement=_arrangement,
        application=_application,
        tensors=(
            Tensor(shape=(m, k), dtype=dtype),
            Tensor(shape=(k, n), dtype=dtype),
            Tensor(shape=(m, n), dtype="float32"),
        ),
        backend="triton",
        pipeline=tuple(passes),
        num_warps=4,
        max_num_configs=1,
    )


def test_singleton_dot_legality():
    request = _request()
    limited = replace(
        request,
        pass_options={"ssa.triton.block_reductions": {"max_block_elements": 16}},
    )

    for candidate, enabled in (
        (request, True),
        (limited, False),
        (_request(m=16), False),
    ):
        compilation = DEFAULT_COMPILER.compile(candidate)
        schedule = compilation.artifact.metadata["ssa_metadata"]["schedule"]
        assert schedule["singleton_dot"]["enabled"] is enabled
        assert ("tl.dot(" in compilation.artifact.primary_source) is not enabled


@pytest.mark.parametrize("device", get_available_devices())
def test_singleton_dot_runtime(device):
    for m, n, dtype in (
        (1, 16, torch.float16),
        (16, 1, torch.bfloat16),
        (1, 1, torch.float32),
    ):
        a = torch.randn(m, 64, device=device, dtype=dtype)[:, ::2]
        b = torch.randn(32, n, device=device, dtype=dtype)
        out = torch.empty((m, n), device=device, dtype=torch.float32)
        compilation = DEFAULT_COMPILER.compile(
            _request(m=m, n=n, dtype=str(dtype).split(".")[-1])
        )
        assert "tl.dot(" not in compilation.artifact.primary_source
        kernel = DEFAULT_COMPILER.materialize(compilation)
        assert (
            kernel._compilation.artifact.primary_source
            == compilation.artifact.primary_source
        )
        kernel(a, b, out)
        torch.testing.assert_close(
            out, (a.double() @ b.double()).float(), rtol=2e-5, atol=2e-5
        )
