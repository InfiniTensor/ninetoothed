"""Bounded MLU590 Triton grid lowering for row and column vector reductions."""

import ast
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import ninetoothed.language as ntl
from ninetoothed import Symbol, Tensor
from ninetoothed.compiler import lower, make

GROUP = Symbol("GROUP", constexpr=True)


def _row_reduced_arrangement(source, out):
    return source.tile((1, 32)), out.tile((1,))


def _row_arrangement(source, out):
    return source.tile((1, 32)), out.tile((1, 32))


def _tiled_rows(source, out, GROUP=GROUP):
    return source.tile((GROUP, 5)), out.tile((GROUP,))


def _row_max(source, out):
    out = ntl.max(source, axis=1)  # noqa: F841


def _row_min(source, out):
    out = ntl.min(source, axis=1)  # noqa: F841


def _row_sum(source, out):
    out = ntl.sum(source, axis=1)  # noqa: F841


def _row_normalize(source, out):
    out = source - ntl.max(source, axis=1)[:, None]  # noqa: F841


def _source_store_sum(source, out):
    out.source[out.offsets(0)] = ntl.sum(source, axis=1)


def _indexed_max(source, out):
    out.source[out.offsets(0)] = ntl.max(source, axis=1)


def _module(platform, application, arrangement=_row_reduced_arrangement, rank=1):
    return ast.parse(
        lower(
            arrangement,
            application,
            (Tensor(2, name="source"), Tensor(rank, name="out")),
            backend="triton",
            platform=platform,
            kernel_name="grid_test",
        ).primary_source
    )


@pytest.mark.parametrize("application", [_row_max, _row_min])
def test_overflow_dispatch_uses_actual_warp_count(application):
    module = _module("cambricon-mlu590", application)
    functions = {
        node.name: node for node in module.body if isinstance(node, ast.FunctionDef)
    }
    branch = functions["grid_test_kernel"].body[0]
    assert isinstance(branch, ast.If)
    assert ast.unparse(branch.test) == "NINETOOTHED_GRID_STRIDE"
    assert "tl.num_programs(0)" in ast.unparse(branch.body)
    assert "tl.range" not in ast.unparse(branch.orelse)
    launch = functions["launch_grid_test"]
    kernel = MagicMock()
    namespace = {"grid_test_kernel": kernel, "triton": MagicMock()}
    code = compile(ast.Module(body=[launch], type_ignores=[]), "<launch>", "exec")
    exec(code, namespace)

    for warps in (1, 4, 8):
        capacity = 65535 // warps

        for rows in (capacity, capacity + 1):
            params = {
                arg.arg: rows if "size_0" in arg.arg else 32
                for arg in launch.args.args
                if not arg.arg.startswith("_ninetoothed_")
            }
            namespace["launch_grid_test"](**params, _ninetoothed_num_warps=warps)
            kernel.__getitem__.assert_called_once_with((capacity,))
            call = kernel.__getitem__.return_value.call_args
            assert call.kwargs["NINETOOTHED_GRID_STRIDE"] is (rows > capacity)
            kernel.reset_mock()


@pytest.mark.parametrize(
    ("platform", "application", "arrangement", "rank"),
    [
        ("generic", _row_min, _row_reduced_arrangement, 1),
        ("cambricon-mlu590", _source_store_sum, _row_reduced_arrangement, 1),
        ("cambricon-mlu590", _indexed_max, _row_reduced_arrangement, 1),
        ("cambricon-mlu590", _row_normalize, _row_arrangement, 2),
    ],
)
def test_unmatched_programs_keep_single_kernel(
    platform, application, arrangement, rank
):
    module = _module(platform, application, arrangement, rank)
    assert "NINETOOTHED_GRID_STRIDE" not in ast.unparse(module)


@pytest.mark.parametrize(
    ("platform", "application", "expected"),
    [
        ("cambricon-mlu590", _row_max, True),
        ("cambricon-mlu590", _row_min, True),
        ("cambricon-mlu590", _indexed_max, False),
        ("generic", _row_max, False),
    ],
)
def test_multirow_extrema_reuse_bounded_grid(platform, application, expected):
    code = ast.unparse(_module(platform, application, _tiled_rows))
    assert ("NINETOOTHED_GRID_STRIDE" in code) is expected

    if expected:
        assert "tl.num_programs(0)" in code
        assert "_ninetoothed_count > _ninetoothed_capacity" in code


@pytest.mark.parametrize(
    ("platform", "application", "split"),
    [
        ("cambricon-mlu590", _row_sum, True),
        ("cambricon-mlu590", _row_min, False),
        ("cambricon-mlu590", _source_store_sum, False),
        ("generic", _row_sum, False),
    ],
)
def test_tiled_row_sum_uses_two_dimensional_grid(platform, application, split):
    module = _module(platform, application, _tiled_rows)
    assert ("NINETOOTHED_GRID_2D" in ast.unparse(module)) is split


def test_row_grid_uses_second_axis_only_when_needed():
    module = _module("cambricon-mlu590", _row_normalize, _row_arrangement, 2)
    functions = {
        node.name: node for node in module.body if isinstance(node, ast.FunctionDef)
    }
    branch = functions["grid_test_kernel"].body[0]
    assert ast.unparse(branch.test) == "NINETOOTHED_GRID_2D"
    assert "tl.program_id(1)" in ast.unparse(branch.body)
    assert "tl.program_id(1)" not in ast.unparse(branch.orelse)
    assert not any(
        isinstance(node, ast.If) for stmt in branch.body for node in ast.walk(stmt)
    )
    kernel = MagicMock()
    triton = MagicMock()
    triton.cdiv.side_effect = lambda count, divisor: (count + divisor - 1) // divisor
    namespace = {"grid_test_kernel": kernel, "triton": triton}
    launch = functions["launch_grid_test"]
    exec(
        compile(ast.Module(body=[launch], type_ignores=[]), "<launch>", "exec"),
        namespace,
    )

    for warps, rows, grids in (
        (4, 16383, [(16383,)]),
        (4, 16384, [(8192, 2)]),
        (4, 65536, [(8192, 8)]),
        (4, 32769, [(8192, 4), (1,)]),
        (8, 8192, [(4096, 2)]),
        (1, 65536, [(65536,)]),
        (4, 8192 * 65536, [(8192 * 65536,)]),
    ):
        params = {
            arg.arg: rows if "size_0" in arg.arg else 32
            for arg in launch.args.args
            if not arg.arg.startswith("_ninetoothed_")
        }
        namespace["launch_grid_test"](**params, _ninetoothed_num_warps=warps)
        assert [call.args[0] for call in kernel.__getitem__.call_args_list] == grids
        calls = kernel.__getitem__.return_value.call_args_list
        assert all(
            call.kwargs["NINETOOTHED_GRID_2D"] is (len(grids[0]) == 2) for call in calls
        )
        assert [call.kwargs["NINETOOTHED_ROW_BASE"] for call in calls] == (
            [0, 32768] if len(grids) == 2 else [0]
        )
        kernel.reset_mock()


def _one_row(data, out):
    return data.tile((1, 5)), out.tile((1,))


def _many_rows(data, out):
    return data.tile((4, 5)), out.tile((4,))


def _overlap_rows(data, out):
    return data.tile((4, 5)), out.tile((4,), strides=(1,))


def _offset_row_sum(data, out):
    weight = data.offsets(1) - out.offsets(0)
    out = ntl.sum(data * weight, axis=1)  # noqa: F841


def _affine_row_sum(data, out):
    out = ntl.sum(data, axis=1) * 2.0 + 1.0  # noqa: F841


def _read_output_row_sum(data, out):
    out = ntl.sum(data, axis=1) + out  # noqa: F841


def _row_sum_source(layout, application, platform):
    return lower(
        layout,
        application,
        (Tensor(shape=(None, 5), name="data"), Tensor(1, name="out")),
        backend="triton",
        platform=platform,
        kernel_name="row_example",
    ).primary_source


@pytest.mark.parametrize(
    "layout,application,platform,enabled",
    [
        (_one_row, _offset_row_sum, "cambricon-mlu590", True),
        (_many_rows, _affine_row_sum, "cambricon-mlu590", True),
        (_one_row, _offset_row_sum, "generic", False),
        (_many_rows, _affine_row_sum, "generic", False),
        (_many_rows, _read_output_row_sum, "cambricon-mlu590", False),
        (_many_rows, _source_store_sum, "cambricon-mlu590", False),
        (_overlap_rows, _affine_row_sum, "cambricon-mlu590", False),
    ],
)
def test_independent_row_outputs(layout, application, platform, enabled):
    source = _row_sum_source(layout, application, platform)
    assert ("NINETOOTHED_GRID_2D" in source) is enabled


def test_coordinate_grid_uses_launch_width_and_disjoint_tail():
    module = ast.parse(_row_sum_source(_one_row, _offset_row_sum, "cambricon-mlu590"))
    launch = next(
        fn for fn in module.body if getattr(fn, "name", "") == "launch_row_example"
    )
    kernel = MagicMock()
    namespace = {
        "row_example_kernel": kernel,
        "triton": SimpleNamespace(next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
    }
    exec(
        compile(ast.Module(body=[launch], type_ignores=[]), "<launch>", "exec"),
        namespace,
    )

    for rows, warps, grids in (
        (16383, 4, [(16383,)]),
        (16384, 4, [(8192, 2)]),
        (16385, 4, [(8192, 2), (1,)]),
        (8193, 8, [(4096, 2), (1,)]),
    ):
        args = {
            arg.arg: rows if "size_0" in arg.arg else 1
            for arg in launch.args.args
            if not arg.arg.startswith("_ninetoothed_")
        }
        kernel.reset_mock()
        namespace["launch_row_example"](**args, _ninetoothed_num_warps=warps)
        assert [call.args[0] for call in kernel.__getitem__.call_args_list] == grids
        calls = kernel.__getitem__.return_value.call_args_list
        assert [call.kwargs["NINETOOTHED_ROW_BASE"] for call in calls] == (
            [0, rows - 1] if len(grids) == 2 else [0]
        )


def _dense_column_layout(x, out):
    x = x.tile((1, 5, 4))
    x.dtype = x.dtype.squeeze(0)
    out = out.tile((1, 4))
    out.dtype = out.dtype.squeeze(0)

    return x, out


def _dense_column_sum(x, out):
    out = ntl.sum(x, axis=0)  # noqa: F841


def _column_postprocess(x, out):
    out = ntl.sum(x, axis=0) + 1  # noqa: F841


@pytest.mark.parametrize("application", [_dense_column_sum, _column_postprocess])
def test_mlu_column_grid_switches_using_padded_columns_and_warp_count(application):
    module = ast.parse(
        lower(
            _dense_column_layout,
            application,
            (Tensor(3), Tensor(2)),
            backend="triton",
            platform="cambricon-mlu590",
            kernel_name="column_grid",
        ).primary_source
    )
    functions = {
        node.name: node for node in module.body if isinstance(node, ast.FunctionDef)
    }
    branch = functions["column_grid_kernel"].body[0]
    assert ast.unparse(branch.test) == "NINETOOTHED_GRID_2D"
    assert "tl.program_id(1)" in ast.unparse(branch.body)
    assert "tl.program_id(1)" not in ast.unparse(branch.orelse)

    launch = functions["launch_column_grid"]
    kernel = MagicMock()
    namespace = {"column_grid_kernel": kernel, "triton": MagicMock()}
    exec(
        compile(ast.Module(body=[launch], type_ignores=[]), "<launch>", "exec"),
        namespace,
    )

    for warps in (1, 2, 4, 8):
        capacity = 65535 // warps

        for rows in (capacity // 8, capacity // 8 + 1, capacity // 8 + 2):
            params = {
                arg.arg: rows if arg.arg.endswith("_size_0") else 5
                for arg in launch.args.args
                if not arg.arg.startswith("_ninetoothed_")
            }
            namespace["launch_column_grid"](**params, _ninetoothed_num_warps=warps)
            count = 8 * rows
            split = count > capacity

            if split:
                x = 1 << (capacity.bit_length() - 1)
                y, tail = divmod(count, x)
                expected = [(x, y)] + ([(tail,)] if tail else [])
                bases = [0] + ([x * y] if tail else [])
            else:
                expected, bases = [(count,)], [0]

            assert [
                call.args[0] for call in kernel.__getitem__.call_args_list
            ] == expected
            configs = kernel.__getitem__.return_value.call_args_list
            assert [call.kwargs["NINETOOTHED_ROW_BASE"] for call in configs] == bases
            assert all(call.kwargs["NINETOOTHED_GRID_2D"] is split for call in configs)
            kernel.reset_mock()


def _column_outputs(data, sums, maxima):
    data = data.tile((1, 5, 4))
    data.dtype = data.dtype.squeeze(0)
    sums, maxima = sums.tile((1, 4)), maxima.tile((1, 4))
    sums.dtype = sums.dtype.squeeze(0)
    maxima.dtype = maxima.dtype.squeeze(0)

    return data, sums, maxima


def _sum_max_epilogue(data, sums, maxima):
    sums = ntl.sum(data, axis=0) + 2.0  # noqa: F841
    maxima = ntl.max(data, axis=0) - 1.0  # noqa: F841


def _partial_scalar_store(data, sums, maxima):
    sums = ntl.sum(data, axis=0)  # noqa: F841
    maxima = 2.0  # noqa: F841


def _indexed_column_store(data, sums, maxima):
    sums.source[sums.offsets(0), sums.offsets(1)] = ntl.sum(data, axis=0)
    maxima = ntl.max(data, axis=0)  # noqa: F841


@pytest.mark.parametrize(
    ("application", "split"),
    [
        (_sum_max_epilogue, True),
        (_partial_scalar_store, False),
        (_indexed_column_store, False),
    ],
)
def test_column_split_requires_full_reduced_outputs(application, split):
    rows, columns = Symbol("rows"), Symbol("columns")
    tensors = (
        Tensor(shape=(rows, 3, columns), dtype="float32"),
        Tensor(shape=(rows, columns), dtype="float32"),
        Tensor(shape=(rows, columns), dtype="float32"),
    )
    artifact = lower(
        _column_outputs,
        application,
        tensors,
        backend="triton",
        platform="cambricon-mlu590",
    )
    assert ("NINETOOTHED_GRID_2D" in artifact.primary_source) is split


@pytest.mark.parametrize(
    "layout,application",
    [(_one_row, _offset_row_sum), (_many_rows, _affine_row_sum)],
)
def test_row_sum_with_tail_on_mlu(layout, application):
    import torch

    pytest.importorskip("torch_mlu")

    if not torch.mlu.is_available():
        pytest.skip("requires MLU")

    handle = make(
        layout,
        application,
        (Tensor(shape=(None, 5), name="data"), Tensor(1, name="out")),
        backend="triton",
        platform="cambricon-mlu590",
        num_warps=4,
        max_num_configs=1,
    )

    for rows in (16383, 16384, 16385):
        data = (torch.arange(rows * 5).reshape(rows, 5) % 11 - 5).float()

        if application is _offset_row_sum:
            expected = (data * (torch.arange(5) - torch.arange(rows)[:, None])).sum(1)
        else:
            expected = data.sum(1) * 2 + 1

        storage = torch.full((rows * 2 + 26,), -9191.0, device="mlu")
        out = storage[13:-13:2]
        handle(data.to("mlu"), out)
        reference = torch.full((rows * 2 + 26,), -9191.0)
        reference[13:-13:2] = expected
        torch.testing.assert_close(storage.cpu(), reference, atol=0, rtol=0)
