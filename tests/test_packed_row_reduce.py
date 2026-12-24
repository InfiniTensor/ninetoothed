"""Tests for the packed short-row reduction.

The geometry helpers are pure Python and always run. The kernel tests are
skipped when triton or CUDA is unavailable.
"""

import pytest

from ninetoothed.packed_row_reduce import (
    OPS,
    choose_rows_per_cta,
    row_reduce,
    should_pack,
)


def test_op_table_is_stable():
    assert OPS == {"max": 0, "min": 1, "sum": 2, "l2": 3, "l1": 4, "mean": 5}


@pytest.mark.parametrize(
    "rows,width,expected",
    [
        (1024, 64, 16),
        (8192, 64, 16),
        (8193, 64, 32),
        (262144, 64, 32),
        (262144, 8, 32),
        (262144, 128, 8),
        (262144, 512, 8),
    ],
)
def test_choose_rows_per_cta(rows, width, expected):
    assert choose_rows_per_cta(rows, width) == expected


@pytest.mark.parametrize(
    "rows,width,expected",
    [
        # Width 8 is bandwidth-bound, where torch stays ahead.
        (262144, 8, False),
        (262144, 16, True),
        (262144, 64, True),
        # Too few rows to fill a packed grid.
        (256, 64, False),
        (1024, 64, True),
    ],
)
def test_should_pack(rows, width, expected):
    assert should_pack(rows, width) == expected


torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA.")

REF = {
    "max": lambda x: torch.amax(x, dim=-1),
    "min": lambda x: torch.amin(x, dim=-1),
    "sum": lambda x: x.sum(dim=-1),
    "l2": lambda x: x.pow(2).sum(dim=-1).sqrt(),
    "l1": lambda x: x.abs().sum(dim=-1),
    "mean": lambda x: x.mean(dim=-1),
}


@cuda_only
@pytest.mark.parametrize("op", sorted(REF))
@pytest.mark.parametrize("width", [8, 16, 32, 64])
def test_row_reduce_matches_torch(op, width):
    rows = 4096
    x = torch.randn(rows, width, device="cuda", dtype=torch.float32)

    got = row_reduce(x, op)
    want = REF[op](x)

    assert torch.allclose(got, want, atol=1e-3, rtol=1e-3), f"Op {op} at width {width}."


@cuda_only
@pytest.mark.parametrize("rows", [1000, 4096, 65536])
def test_row_reduce_handles_non_multiple_of_group(rows):
    """The tail group must not write past the end or drop rows."""
    width = 32
    x = torch.randn(rows, width, device="cuda", dtype=torch.float32)

    got = row_reduce(x, "max")

    assert got.shape == (rows,)
    assert torch.allclose(got, torch.amax(x, dim=-1), atol=1e-3)


@cuda_only
def test_row_reduce_explicit_group_size():
    rows, width = 5000, 64
    x = torch.randn(rows, width, device="cuda", dtype=torch.float32)

    for R in (1, 7, 16, 32, 64):
        got = row_reduce(x, "sum", rows_per_cta=R)

        assert torch.allclose(got, x.sum(dim=-1), atol=1e-2, rtol=1e-3), (
            f"Group size {R}."
        )


@cuda_only
def test_row_reduce_rejects_bad_input():
    x = torch.randn(64, 64, device="cuda")

    with pytest.raises(ValueError):
        row_reduce(x, "nope")

    with pytest.raises(ValueError):
        row_reduce(x.reshape(8, 8, 64), "max")
