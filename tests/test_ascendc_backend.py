import pytest

import ninetoothed as nt
import ninetoothed.language as ntl
from ninetoothed.compiler import (
    DEFAULT_COMPILER,
    CompileRequest,
    load_built_artifact,
    lower,
)
from tests._native_backend_cases import (
    _arrangement,
    _conditional,
    _entropy,
    _loop_arrangement,
    _loop_matmul,
    _maximum,
    _row_arrangement,
    check_native_baseline,
)


def _increment(x, out):
    out = x + 1  # noqa: F841


def _row_sum(x, out):
    out = ntl.sum(x, axis=1)  # noqa: F841


def _copy(x, out):
    out = x  # noqa: F841


def _repeat_last_axis(x, out):
    expanded = x.unsqueeze(3).expand((-1, -1, -1, 2)).flatten(start_dim=2)
    return expanded.flatten().tile((256,)), out.flatten().tile((256,))


def test_ascendc_expanded_input_uses_scalar_launch_granularity():
    source = lower(
        _repeat_last_axis,
        _copy,
        (
            nt.Tensor(shape=(4, 8, 128), dtype=nt.float16),
            nt.Tensor(shape=(4, 8, 256), dtype=nt.float16),
        ),
        backend="ascendc",
    ).primary_source

    assert "AscendC::Copy(" not in source
    assert "int64_t nt_blocks = (((32) * (256)) + 32 - 1) / 32;" in source


def _scalar_arrangement(x, out, scale):
    return x.tile((128,)), out.tile((128,)), scale


def _scale(x, out, scale):
    out = x * scale  # noqa: F841


def _atomic(x, out):
    ntl.atomic_add(out.data_ptr(), ntl.sum(x))


def _matrix_arrangement(x, y, out):
    return tuple(tensor.tile((8, 8)) for tensor in (x, y, out))


def _matmul(x, y, out):
    out = ntl.dot(x, y)  # noqa: F841


def _compare(x, out):
    out = ntl.where(x > 0, x, ntl.where(x < 0, -x, ntl.where(x == 0, 1, 100)))  # noqa: F841


def _compare_scalar_left(x, out):
    out = ntl.where(0.5 < x, x, 0.0)  # noqa: F841


def _ub_budget_arrangement(x, target, out):
    return tuple(t.tile((256,)) for t in (x, target, out))


def _ub_budget(x, target, out):
    xc = ntl.minimum(ntl.maximum(x, 1.0e-7), 1.0 - 1.0e-7)
    out = 0.0 - (target * ntl.log(xc) + (1.0 - target) * ntl.log(1.0 - xc))  # noqa: F841


def _softmax_row_arrangement(x, out):
    return x.tile((1, -1)), out.tile((1, -1))


def _softmax_row(x, out):
    y = ntl.exp(x - ntl.max(x, axis=1)[:, None])
    out = y / ntl.sum(y, axis=1)[:, None]  # noqa: F841


def _pool_layout(x, out):
    x = x.tile((1, 1, 4, 4), strides=(-1, -1, 4, 4), floor_mode=True)
    x = x.ravel().flatten(end_dim=4).flatten(start_dim=1).tile((128, -1))
    out = out.tile((1, 1, 1, 1)).ravel().flatten(end_dim=4).flatten(start_dim=1).tile((128, -1))
    out.dtype = out.dtype.squeeze(1)
    return x, out


def _pool_mean(x, out):
    out = ntl.sum(x, axis=-1) / x.shape[-1]  # noqa: F841


def _absolute(x, out):
    out = ntl.abs(x)  # noqa: F841


def _where_boundary(x, out):
    out = ntl.where(x > 0, x, 257) - 256  # noqa: F841


def _math(x, logarithm, exponential, tangent, exp, sinh, cosh, error):
    logarithm = ntl.log1p(x)  # noqa: F841
    exponential = ntl.expm1(x)  # noqa: F841
    tangent = ntl.tanh(x)  # noqa: F841
    exp = ntl.exp(x)  # noqa: F841
    sinh = ntl.sinh(x)  # noqa: F841
    cosh = ntl.cosh(x)  # noqa: F841
    error = ntl.erf(x)  # noqa: F841


def _live_tiles(x, out):
    y = ntl.abs(x)
    z = ntl.abs(x + 1)
    out = ntl.sum(y) + ntl.max(z)  # noqa: F841


def _tile_arrangement(x, out):
    return x.tile((8,)), out.tile((1,))


def _power(x, y, out):
    out = ntl.pow(x, y)  # noqa: F841


def _math_arrangement(x, *outputs):
    return tuple(tensor.tile((32,)) for tensor in (x, *outputs))


def test_ascendc_source_and_launch_contract():
    artifact = lower(
        _arrangement,
        _increment,
        (
            nt.Tensor(shape=(257,), dtype=nt.float32),
            nt.Tensor(shape=(257,), dtype=nt.float32),
        ),
        backend="ascendc",
        kernel_name="ascendc_baseline",
    )
    source = artifact.primary_source
    assert "__aicore__" in source
    # All AIV sub-blocks cooperate on contiguous chunks of the flat domain.
    assert "GetBlockIdx()" in source
    assert "GetBlockNum()" in source
    assert "nt_chunk" in source
    assert "launch_ascendc_baseline" in source
    assert "<<<(uint32_t)nt_blocks, nullptr," in source
    assert "if (nt_blocks < 1)" in source
    # Scalar GM accesses are direct pointer reads/writes.  The previous
    # per-element DataCopyPad + flag synchronization was ~19x slower on 910B.
    assert "return base[index];" in source
    assert "base[index] = value;" in source
    assert "DataCopyPad" not in source

    artifact = lower(
        _loop_arrangement,
        _loop_matmul,
        tuple(nt.Tensor(shape=(8, 8), dtype=nt.float32) for _ in range(4)),
        backend="ascendc",
    )
    assert "nt_tile_arena" in artifact.primary_source
    assert "nt_scalar_task=nt_task_begin" in artifact.primary_source
    assert "nt_task_chunk" in artifact.primary_source
    artifact = lower(
        _arrangement,
        _conditional,
        tuple(nt.Tensor(shape=(8,), dtype=nt.float32) for _ in range(2)),
        backend="ascendc",
    )
    assert "nt_tile_index" not in artifact.primary_source
    artifact = lower(
        _row_arrangement,
        _entropy,
        (
            nt.Tensor(shape=(8, 32), dtype=nt.float32),
            nt.Tensor(shape=(8,), dtype=nt.float32),
        ),
        backend="ascendc",
    )
    assert "nt_tile_arena" in artifact.primary_source

    with pytest.raises(ValueError, match="atomic updates"):
        lower(_arrangement, _atomic, (nt.Tensor(1), nt.Tensor(1)), backend="ascendc")

    artifact = lower(
        _scalar_arrangement,
        _scale,
        (
            nt.Tensor(shape=(257,), dtype=nt.float16),
            nt.Tensor(shape=(257,), dtype=nt.float16),
            nt.Tensor(0, dtype=nt.float16),
        ),
        backend="ascendc",
    )
    assert artifact.metadata["ascendc_host_scalar_abi"]["version"] == "uint16-half-v1"
    assert "::memcpy" in artifact.primary_source
    assert "nt_trig_remainder" not in source


def _mask_conjunction(x, out):
    out = ntl.where((x > 0.0) & (x < 1.0), 1.0, 0.0)  # noqa: F841


def test_ascendc_flat_elementwise_vector_lowering():
    """Flat loop-free graphs lower to a double-buffered AscendC vector pipeline."""
    source = lower(
        _arrangement,
        _increment,
        (
            nt.Tensor(shape=(257,), dtype=nt.float32),
            nt.Tensor(shape=(257,), dtype=nt.float32),
        ),
        backend="ascendc",
        kernel_name="ascendc_vector_add",
    ).primary_source
    # CopyIn / Compute / CopyOut over contiguous tiles, not per-element GM access.
    assert "AscendC::GlobalTensor<float>" in source
    assert "AscendC::DataCopy(" in source
    assert "AscendC::Adds(" in source
    assert "AscendC::TQue<AscendC::TPosition::VECIN, 2>" in source
    assert "AscendC::TQue<AscendC::TPosition::VECOUT, 2>" in source
    assert "if (nt_next < nt_end)" in source
    assert ", 2, 4096 * sizeof(float)" in source
    # The champion FP32 Add tile is 4096 elements.
    assert "* 4096 - 1) / (nt_block_total * 4096)) * 4096" in source
    # A partial final block must use scalar fallback, not skip its tail.
    assert "% 4096 == 0 || nt_end" not in source
    # Scalar GM access remains available as the tail/unsupported fallback.
    assert "return base[index];" in source

    source = lower(
        _arrangement,
        _absolute,
        (
            nt.Tensor(shape=(257,), dtype=nt.float32),
            nt.Tensor(shape=(257,), dtype=nt.float32),
        ),
        backend="ascendc",
        kernel_name="ascendc_vector_abs",
    ).primary_source
    assert "AscendC::Abs(nt_out, nt_l_x, nt_n);" in source

    # Compare/Select use mode-2 bit masks (select src0 where the mask bit is 1).
    source = lower(
        _arrangement,
        _compare,
        (
            nt.Tensor(shape=(257,), dtype=nt.float32),
            nt.Tensor(shape=(257,), dtype=nt.float32),
        ),
        backend="ascendc",
        kernel_name="ascendc_vector_where",
    ).primary_source
    assert "AscendC::Compares(" in source
    assert "CMPMODE::GT" in source
    assert "AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE" in source

    source = lower(
        _arrangement,
        _compare_scalar_left,
        tuple(nt.Tensor(shape=(262143,), dtype=nt.float32) for _ in range(2)),
        backend="ascendc",
    ).primary_source
    assert "AscendC::Compares(" in source
    assert "CMPMODE::GT" in source

    # Mask buffers are uint8 bit vectors, so bitwise ops count bytes not elements.
    source = lower(
        _arrangement,
        _mask_conjunction,
        (
            nt.Tensor(shape=(257,), dtype=nt.float32),
            nt.Tensor(shape=(257,), dtype=nt.float32),
        ),
        backend="ascendc",
        kernel_name="ascendc_vector_mask_and",
    ).primary_source
    assert "AscendC::And(" in source
    assert "nt_n / 8" in source

    # Reductions keep the scalar/tiled route; only flat elementwise graphs vectorize.
    source = lower(
        _row_arrangement,
        _entropy,
        (
            nt.Tensor(shape=(8, 32), dtype=nt.float32),
            nt.Tensor(shape=(8,), dtype=nt.float32),
        ),
        backend="ascendc",
        kernel_name="ascendc_reduce",
    ).primary_source
    assert "nt_arena" not in source


def test_ascendc_vector_ub_budget_includes_queues():
    import re

    source = lower(
        _ub_budget_arrangement, _ub_budget,
        tuple(nt.Tensor(shape=(1048576,), dtype=nt.float32) for _ in range(3)),
        backend="ascendc",
    ).primary_source
    arena = int(re.search(r"pipe.InitBuffer\(nt_arena, (\d+)\)", source).group(1))
    queues = re.findall(r"pipe.InitBuffer\(nt_qe_\w+, 2, (\d+) \* sizeof\(float\)\)", source)
    assert len(queues) == 3
    assert arena + sum(2 * int(tile) * 4 for tile in queues) <= 176 * 1024


@pytest.mark.parametrize("application,result_lanes", [(_maximum, 2), (_row_sum, 1)])
@pytest.mark.parametrize("width", [32, 1024, 8192])
def test_ascendc_row_reduce_respects_ub_and_repeat_limits(application, result_lanes, width):
    import re

    source = lower(
        _row_arrangement,
        application,
        (nt.Tensor(shape=(513, width), dtype=nt.float32), nt.Tensor(shape=(513,), dtype=nt.float32)),
        backend="ascendc",
    ).primary_source
    queued_elements = int(re.search(r"InitBuffer\(nt_qe_row, 2, (\d+) \* sizeof\(float\)\)", source)[1])
    result_bytes = int(re.search(r"InitBuffer\(nt_reduce_buf, (\d+)\)", source)[1])
    assert 8 * queued_elements + result_bytes <= 176 * 1024
    repeats = queued_elements // width * max(1, width // 64)
    assert repeats <= 255
    assert result_bytes >= 4 * repeats * result_lanes
    assert (f"nt_part.GetValue(nt_i * {result_lanes})" if width == 32 else
            f"nt_k * {result_lanes})") in source


def test_ascendc_scalar_tiles_identify_complete_rows():
    source = lower(
        _softmax_row_arrangement, _softmax_row,
        tuple(nt.Tensor(shape=(32768, 32), dtype=nt.float32) for _ in range(2)),
        backend="ascendc",
    ).primary_source
    assert "const bool nt_task_parallel = (((uintptr_t)out % 32ULL) == 0)" in source


def test_ascendc_flattened_output_uses_aligned_partition():
    source = lower(
        _pool_layout, _pool_mean,
        (nt.Tensor(shape=(1, 3, 32, 32), dtype=nt.float32),
         nt.Tensor(shape=(1, 3, 8, 8), dtype=nt.float32)),
        backend="ascendc",
    ).primary_source
    assert "const int64_t nt_units" in source


def test_ascendc_vector_tail_and_scalar_left_on_npu():
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU device required")

    kernel = nt.make(
        _arrangement,
        _compare_scalar_left,
        (nt.Tensor(1, dtype=nt.float32),) * 2,
        backend="ascendc",
        max_num_configs=1,
    )
    increment = nt.make(
        _arrangement,
        _increment,
        (nt.Tensor(1, dtype=nt.float32),) * 2,
        backend="ascendc",
        max_num_configs=1,
    )
    for size in (262143, 262144, 262145, 524287, 524288, 524289):
        x = torch.linspace(0, 1, size, device="npu")
        out = torch.full_like(x, -123)
        increment(x, out)
        torch.npu.synchronize()
        torch.testing.assert_close(out, x + 1, rtol=0, atol=0)
    for size in (262143, 262144, 262145):
        x = torch.linspace(0, 1, size, device="npu")
        out = torch.empty_like(x)
        out.fill_(-123)
        kernel(x, out)
        torch.npu.synchronize()
        torch.testing.assert_close(out, torch.where(x > 0.5, x, 0), rtol=0, atol=0)


def test_ascendc_vector_strided_input_on_npu():
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU device required")
    kernel = nt.make(
        _arrangement, _increment,
        (nt.Tensor(1, dtype=nt.float32),) * 2,
        backend="ascendc", max_num_configs=1,
    )
    x = torch.arange(2 * 1048576, device="npu", dtype=torch.float32)[::2]
    out = torch.empty(2 * 1048576, device="npu", dtype=torch.float32)[::2]
    kernel(x, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out, x + 1, rtol=0, atol=0)


def test_ascendc_vector_ub_budget_on_npu():
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU device required")
    kernel = nt.make(
        _ub_budget_arrangement, _ub_budget,
        (nt.Tensor(1, dtype=nt.float32),) * 3,
        backend="ascendc", max_num_configs=1,
    )
    x = torch.rand(1048576, device="npu") * 0.8 + 0.1
    target = torch.rand_like(x)
    out = torch.empty_like(x)
    kernel(x, target, out)
    torch.npu.synchronize()
    torch.testing.assert_close(
        out, torch.nn.functional.binary_cross_entropy(x, target, reduction="none"),
        rtol=1e-3, atol=1e-3,
    )


def test_ascendc_scalar_tiles_parallel_rows_on_npu():
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU device required")
    kernel = nt.make(
        _row_arrangement, _entropy,
        (nt.Tensor(2, dtype=nt.float32), nt.Tensor(1, dtype=nt.float32)),
        backend="ascendc", max_num_configs=1,
    )
    for rows, width in ((1, 32), (127, 32), (259, 32), (259, 29)):
        x = torch.randn((rows, width), device="npu")
        out = torch.full((rows,), -1.0, device="npu")
        kernel(x, out)
        torch.npu.synchronize()
        p = x.softmax(dim=1)
        torch.testing.assert_close(out, -(p * (p + 1e-8).log()).sum(dim=1), rtol=1e-3, atol=1e-3)
    # Static tile shapes activate the materialized scalar-tile plan.
    for rows in (127, 259):
        x = torch.randn((rows, 32), device="npu")
        out = torch.full((rows,), -1.0, device="npu")
        static_kernel = nt.make(
            _row_arrangement, _entropy,
            (nt.Tensor(shape=(rows, 32), dtype=nt.float32),
             nt.Tensor(shape=(rows,), dtype=nt.float32)),
            backend="ascendc", max_num_configs=1,
        )
        static_kernel(x, out)
        torch.npu.synchronize()
        p = x.softmax(dim=1)
        torch.testing.assert_close(out, -(p * (p + 1e-8).log()).sum(dim=1), rtol=1e-3, atol=1e-3)


def test_ascendc_flattened_output_on_npu():
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU device required")
    kernel = nt.make(
        _pool_layout, _pool_mean,
        (nt.Tensor(4, dtype=nt.float32), nt.Tensor(4, dtype=nt.float32)),
        backend="ascendc", max_num_configs=1,
    )
    for batch, channels, height, width in ((1, 3, 32, 32), (1, 1, 16, 16), (2, 5, 20, 28)):
        x = torch.randn((batch, channels, height, width), device="npu")
        out = torch.full((batch, channels, height // 4, width // 4), -123.0, device="npu")
        kernel(x, out)
        torch.npu.synchronize()
        torch.testing.assert_close(out, torch.nn.functional.avg_pool2d(x, 4), rtol=1e-3, atol=1e-3)


def test_ascendc_vector_copy_pipeline_on_npu():
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU device required")
    for dtype in (torch.float16, torch.float32):
        kernel = nt.make(
            _arrangement, _copy,
            (nt.Tensor(1, dtype=str(dtype)),) * 2,
            backend="ascendc", max_num_configs=1,
        )
        x = torch.randn(1048576, device="npu", dtype=dtype)
        for _ in range(3):
            out = torch.full_like(x, -123)
            kernel(x, out)
            torch.npu.synchronize()
            torch.testing.assert_close(out, x, rtol=0, atol=0)


def test_ascendc_jit_aot_reload_and_numerics(tmp_path):
    import torch

    pytest.importorskip("torch_npu")

    if not torch.npu.is_available():
        pytest.skip("NPU device required")

    check_native_baseline(
        tmp_path,
        backend="ascendc",
        device="npu",
        # PyTorch MLU cannot transfer uint16 tensors; retain this NPU regression.
        extra_integer_pairs=(
            (
                torch.tensor([255, 0, 1], dtype=torch.uint8),
                torch.tensor([256, 0, 2], dtype=torch.uint16),
            ),
        ),
    )

    kernel = nt.make(
        _arrangement,
        _increment,
        (nt.Tensor(1, dtype=nt.float32), nt.Tensor(1, dtype=nt.float32)),
        backend="ascendc",
        max_num_configs=1,
    )
    x = torch.zeros(257).to("npu")

    for _ in range(8):
        kernel(x, x)

    torch.npu.synchronize()
    torch.testing.assert_close(x.cpu(), torch.full((257,), 8.0), rtol=0, atol=0)

    streams = (torch.npu.Stream(), torch.npu.Stream())
    inputs = tuple(torch.full((8,), float(i)).to("npu") for i in range(4))

    for iteration in range(50):
        storage = torch.full((18,), -123.0).to("npu")
        torch.npu.synchronize()

        for i, stream in enumerate(streams):
            with torch.npu.stream(stream):
                kernel(inputs[2 * i + iteration % 2], storage[1 + 8 * i : 9 + 8 * i])

        torch.npu.synchronize()
        expected = torch.cat(
            tuple(torch.full((8,), float(2 * i + iteration % 2 + 1)) for i in range(2))
        )
        torch.testing.assert_close(storage[1:-1].cpu(), expected, rtol=0, atol=0)
        assert storage[0].item() == storage[-1].item() == -123

    for dtype in (torch.float16, torch.bfloat16):
        tensors = (
            nt.Tensor(shape=(257,), dtype=str(dtype)),
            nt.Tensor(shape=(257,), dtype=str(dtype)),
            nt.Tensor(0, dtype=str(dtype)),
        )
        handle = DEFAULT_COMPILER.materialize(
            DEFAULT_COMPILER.compile(
                CompileRequest(
                    arrangement=_scalar_arrangement,
                    application=_scale,
                    tensors=tensors,
                    backend="ascendc",
                    max_num_configs=1,
                )
            ),
            output_dir=tmp_path / (str(dtype) + "-scalar"),
            mode="aot",
        )
        x = torch.ones(257, dtype=dtype).to("npu")
        out = torch.empty_like(x)
        load_built_artifact(handle._built_artifact)(x, out, 1.5)
        torch.npu.synchronize()
        torch.testing.assert_close(
            out.cpu(), torch.full((257,), 1.5, dtype=dtype), rtol=0, atol=0
        )

    left = torch.arange(35, dtype=torch.float32).reshape(5, 7) / 16
    right = torch.arange(21, dtype=torch.float32).reshape(7, 3) / 32
    output = torch.empty((5, 3), device="npu")
    kernel = nt.make(
        _matrix_arrangement,
        _matmul,
        (nt.Tensor(2), nt.Tensor(2), nt.Tensor(2)),
        backend="ascendc",
        max_num_configs=1,
    )
    kernel(left.to("npu"), right.to("npu"), output)
    torch.npu.synchronize()
    torch.testing.assert_close(output.cpu(), left @ right)

    host = torch.tensor([-0.75, -0.5, -0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.bfloat16)
    out = torch.empty_like(host).to("npu")
    nt.make(
        _arrangement,
        _compare,
        (nt.Tensor(1, dtype=nt.bfloat16),) * 2,
        backend="ascendc",
        max_num_configs=1,
    )(host.to("npu"), out)
    torch.npu.synchronize()
    torch.testing.assert_close(
        out.cpu(), torch.where(host == 0, 1, host.abs()), rtol=0, atol=0
    )
    nt.make(
        _arrangement,
        _where_boundary,
        (nt.Tensor(1, dtype=nt.bfloat16),) * 2,
        backend="ascendc",
        max_num_configs=1,
    )(host.to("npu"), out)
    torch.npu.synchronize()
    torch.testing.assert_close(
        out.cpu(), torch.where(host > 0, host, 257) - 256, rtol=0, atol=0
    )

    for dtype, large in ((torch.int32, 2**24 + 1), (torch.int64, 2**55 + 1)):
        host = torch.tensor([large, -large, torch.iinfo(dtype).min], dtype=dtype)
        out = torch.empty_like(host).to("npu")
        nt.make(
            _arrangement,
            _absolute,
            (nt.Tensor(1, dtype=str(dtype)),) * 2,
            backend="ascendc",
            max_num_configs=1,
        )(host.to("npu"), out)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), host.abs(), rtol=0, atol=0)

    host = torch.tensor(
        [
            -float("inf"),
            -89,
            -1,
            -0.5,
            -1e-7,
            -1e-8,
            -0.0,
            0.0,
            1e-8,
            1e-7,
            0.5,
            1,
            88.721,
            89,
            float("inf"),
            float("nan"),
        ]
    )
    outputs = tuple(torch.empty_like(host).to("npu") for _ in range(7))
    nt.make(
        _math_arrangement,
        _math,
        (nt.Tensor(1, dtype=nt.float32),) * 8,
        backend="ascendc",
        max_num_configs=1,
    )(host.to("npu"), *outputs)
    torch.npu.synchronize()

    for actual, function in zip(
        outputs,
        (
            torch.log1p,
            torch.expm1,
            torch.tanh,
            torch.exp,
            torch.sinh,
            torch.cosh,
            torch.erf,
        ),
    ):
        expected = function(host.double()).float()
        torch.testing.assert_close(
            actual.cpu(), expected, rtol=2e-6, atol=0, equal_nan=True
        )
        zeros = expected == 0
        assert torch.equal(
            torch.signbit(actual.cpu()[zeros]), torch.signbit(expected[zeros])
        )

    for dtype, declaration in ((torch.int64, nt.int64), (torch.uint64, nt.uint64)):
        host = torch.arange(1, 9).to(dtype)
        output = torch.empty(1, dtype=dtype).to("npu")
        nt.make(
            _tile_arrangement,
            _live_tiles,
            (
                nt.Tensor(shape=(8,), dtype=declaration),
                nt.Tensor(shape=(1,), dtype=declaration),
            ),
            backend="ascendc",
            max_num_configs=1,
        )(host.to("npu"), output)
        torch.npu.synchronize()
        assert output.cpu().item() == 45

    left = torch.tensor(
        [
            torch.finfo(torch.float32).max,
            1.8446742974197924e19,
            4294967040.0,
            -3.0,
            1625.4986572265625,
            5.232202238403261e-05,
        ]
    )
    right = torch.tensor([1.0, 2.0, 4.0, 3.0, 12.0, -9.0])
    output = torch.empty_like(left).to("npu")
    nt.make(
        _math_arrangement,
        _power,
        (nt.Tensor(1),) * 3,
        backend="ascendc",
        max_num_configs=1,
    )(left.to("npu"), right.to("npu"), output)
    torch.npu.synchronize()
    torch.testing.assert_close(
        output.cpu(), left.double().pow(right.double()).float(), rtol=2e-6, atol=0
    )
