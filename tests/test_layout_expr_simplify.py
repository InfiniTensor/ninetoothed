"""Tests for structural simplification of arranged shape expressions."""

from ninetoothed import Tensor
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.specialization import _simplify_index_expr
from ninetoothed.ir import IndexExpr

import ninetoothed.language as ntl


def _expression(text):
    return _simplify_index_expr(IndexExpr.parse(text)).render()


def test_folds_full_tile_division():
    dim = "ninetoothed_dim_1"

    assert _expression(f"({dim} - ({dim} - 1) - 1 + {dim} - 1) // {dim} + 1") == "1"
    assert _expression(f"({dim} - 1) // {dim}") == "0"


def test_folds_trivial_division_and_modulo():
    assert _expression("(index // 1)") == "index"
    assert _expression("(index % 1)") == "0"


def test_preserves_runtime_dependent_arithmetic():
    dim_a, dim_b = "size_a", "size_b"

    assert _expression(f"({dim_a} - 1) // {dim_b}") == f"(({dim_a} - 1) // {dim_b})"
    assert _expression(f"index // {dim_a}") == f"(index // {dim_a})"


def _softmax_arrangement(x, out):
    return x.tile((1, -1)), out.tile((1, -1))


def _softmax_application(x, out):
    maximum = ntl.max(x, axis=1)
    numerator = ntl.exp(x - maximum[:, None])
    out = numerator / ntl.sum(numerator, axis=1)[:, None]


def test_dynamic_softmax_emits_no_runtime_tile_division():
    compilation = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=_softmax_arrangement,
            application=_softmax_application,
            tensors=(Tensor(2), Tensor(2)),
            backend="triton",
            max_num_configs=1,
        )
    )
    source = compilation.artifact.primary_source
    assert "tl.max(" in source and "tl.sum(" in source
    assert "// ninetoothed_ninetoothed_tensor" not in source
