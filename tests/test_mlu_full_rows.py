"""Checks for guarded batching of independently sized dynamic rows."""

import ast
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.compiler import CompileRequest, compile_kernel, lower, make
from ninetoothed.compiler.cache import compilation_cache_key


def _rows(data, result):
    return data.tile((1, -1)), result.tile((1, -1))


def _overlap(data, result):
    return data.tile((1, -1), strides=(1, 1)), result.tile((1, -1))


def _fixed(data, result):
    return data.tile((1, 32)), result.tile((1, 32))


def _log_probabilities(data, result):
    z = data.to(ntl.float32)
    maximum = ntl.max(z, axis=1)
    exp = ntl.exp(z - maximum[:, None])
    result = z - maximum[:, None] - ntl.log(ntl.sum(exp, axis=1))[:, None]  # noqa: F841


def _probabilities(data, result):
    shifted = data - ntl.max(data, axis=1)[:, None]
    numerator = ntl.exp(shifted)
    result = numerator / ntl.sum(numerator, axis=1)[:, None]  # noqa: F841


def _masked(data, result):
    maximum = ntl.max(data, axis=1)
    shifted = ntl.where(
        maximum[:, None] == float("-inf"), float("-inf"), data - maximum[:, None]
    )
    numerator = ntl.exp(shifted)
    denominator = ntl.sum(numerator, axis=1)[:, None]
    result = numerator / ntl.where(denominator == 0.0, 1.0, denominator)  # noqa: F841


def _signed_sum(data, result):
    result = data - ntl.sum(data, axis=1)[:, None]  # noqa: F841


def _wrong_axis(data, result):
    result = data - ntl.max(data, axis=0)[None, :]  # noqa: F841


def _reads_result(data, result):
    result = result - ntl.max(data, axis=1)[:, None]  # noqa: F841


def _inputs():
    return Tensor(2, name="a", other=float("-inf")), Tensor(2, name="b")


def _lower(
    application=_log_probabilities,
    arrangement=_rows,
    platform="cambricon-mlu590",
    **kw,
):
    return lower(
        arrangement,
        application,
        _inputs(),
        backend="triton",
        platform=platform,
        kernel_name="arbitrary",
        **kw,
    )


def _functions(artifact):
    return {
        fn.name: fn
        for fn in ast.parse(artifact.primary_source).body
        if isinstance(fn, ast.FunctionDef)
    }


@pytest.mark.parametrize("application", [_log_probabilities, _probabilities, _masked])
def test_unmodified_fallback_and_shared_reductions(application):
    old = _lower(application)
    off = _lower(application, experimental_mlu_full_rows=False)
    assert old.primary_source == off.primary_source
    assert "guarded_full_rows" not in old.metadata
    candidate = _lower(application, experimental_mlu_full_rows=True)
    assert tuple(candidate.metadata["guarded_full_rows"]["reductions"]) == (
        "reduce.max",
        "reduce.sum",
    )
    branch = _functions(candidate)["arbitrary_kernel"].body[0]
    assert ast.unparse(branch.orelse) == ast.unparse(
        _functions(old)["arbitrary_kernel"].body
    )
    fast = ast.unparse(branch.body)

    for call in ("tl.max(", "tl.sum(", "tl.load(", "tl.store("):
        assert fast.count(call) == 1

    assert fast.count("axis=0") == 2
    assert " in range(" not in fast
    assert "tl.num_programs(0)" in fast
    assert "tl.program_id(1)" not in fast


@pytest.mark.parametrize(
    ("application", "layout", "platform"),
    [
        (_log_probabilities, _rows, "generic"),
        (_log_probabilities, _fixed, "cambricon-mlu590"),
        (_probabilities, _overlap, "cambricon-mlu590"),
        (_signed_sum, _rows, "cambricon-mlu590"),
        (_wrong_axis, _rows, "cambricon-mlu590"),
        (_reads_result, _rows, "cambricon-mlu590"),
    ],
)
def test_other_domains_are_unchanged(application, layout, platform):
    original = _lower(application, layout, platform)
    opt_in = _lower(application, layout, platform, experimental_mlu_full_rows=True)
    assert original.primary_source == opt_in.primary_source
    assert "NT_ROWS_WIDTH" not in opt_in.primary_source


def test_non_boolean_and_cache_identity():
    with pytest.raises(ValueError, match="must be a boolean"):
        _lower(experimental_mlu_full_rows=1)

    def key(enabled):
        compilation = compile_kernel(
            CompileRequest(
                arrangement=_rows,
                application=_probabilities,
                tensors=_inputs(),
                backend="triton",
                platform="cambricon-mlu590",
                kernel_name="cache_check",
                backend_options={"experimental_mlu_full_rows": enabled},
            )
        )

        return compilation_cache_key(compilation)

    assert key(True) == key(True)
    assert key(True) != key(False)


def test_guard_and_grid_before_launch():
    artifact = _lower(experimental_mlu_full_rows=True)
    function = _functions(artifact)["launch_arbitrary"]
    kernel = MagicMock()
    triton = SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d)
    namespace = {"arbitrary_kernel": kernel, "triton": triton}
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "<launch>", "exec"),
        namespace,
    )
    first, second = artifact.metadata["tensors"]

    def launch(
        rows=32768,
        width=32,
        out_rows=None,
        out_width=None,
        strides=None,
        out_strides=None,
        dtype="torch.float32",
        out_dtype="torch.float32",
        distance=1 << 40,
        warps=4,
    ):
        args = {
            "data": SimpleNamespace(data_ptr=lambda: 256, dtype=dtype),
            "result": SimpleNamespace(data_ptr=lambda: 256 + distance, dtype=out_dtype),
        }

        for tensor, shape, stride in (
            (first, (rows, width), strides or (width, 1)),
            (
                second,
                (out_rows or rows, out_width or width),
                out_strides or (width, 1),
            ),
        ):
            args.update(zip(tensor["attrs"]["source_shape"], shape))
            args.update(zip(tensor["attrs"]["source_strides"], stride))

        kernel.reset_mock()
        namespace["launch_arbitrary"](**args, _ninetoothed_num_warps=warps)
        grid = kernel.__getitem__.call_args.args[0]
        kernel.__getitem__.return_value.assert_called_once()
        meta = kernel.__getitem__.return_value.call_args.kwargs

        return meta["NT_ROWS_WIDTH"], meta["NT_ROWS_TILE"], grid

    assert launch() == (32, 512, (48,))
    assert launch(rows=257, width=64) == (64, 256, (2,))
    assert launch(rows=128, width=128) == (128, 128, (1,))
    assert launch(distance=4 * 32768 * 32)[0] == 32
    assert launch(warps=32768)[2] == (1,)

    for changes in (
        dict(out_rows=2),
        dict(out_width=64),
        dict(strides=(33, 1)),
        dict(out_strides=(64, 2)),
        dict(width=33),
        dict(width=1),
        dict(dtype="torch.float16"),
        dict(out_dtype="torch.bfloat16"),
        dict(rows=0),
        dict(rows=2**26),
        dict(distance=0),
        dict(distance=-64),
        dict(distance=4 * 32768 * 32 - 4),
    ):
        assert launch(**changes)[:2] == (0, 1), f"Expected fallback for {changes}."


@pytest.mark.parametrize("application", [_log_probabilities, _probabilities, _masked])
def test_full_rows_on_mlu(application):
    import torch

    pytest.importorskip("torch_mlu")

    if not torch.mlu.is_available():
        pytest.skip("requires MLU")

    handle = make(
        _rows,
        application,
        _inputs(),
        backend="triton",
        platform="cambricon-mlu590",
        experimental_mlu_full_rows=True,
    )

    for rows, width in ((513, 32), (257, 64), (129, 128), (17, 31), (9, 1)):
        x = torch.randn((rows, width), dtype=torch.float32)

        if application is _masked:
            x[0] = float("-inf")

        expected = (
            torch.log_softmax(x, dim=1)
            if application is _log_probabilities
            else torch.softmax(x, dim=1)
        )

        if application is _masked:
            expected[0] = 0

        buf = torch.full((rows * width + 26,), -9191.0, device="mlu")
        out = buf[13:-13].view(rows, width)
        assert handle(x.to("mlu"), out) is out
        host = buf.cpu()
        assert (host[:13] == -9191).all() and (host[-13:] == -9191).all()
        assert (host[13:-13] != -9191).all()
        torch.testing.assert_close(out.cpu(), expected, atol=1e-5, rtol=1e-5)
