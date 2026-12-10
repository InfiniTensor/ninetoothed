import pytest

import ninetoothed as nt
import ninetoothed.language as ntl
from ninetoothed.backends.toolchain import ascendc_compile_command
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


def test_ascendc_compile_selects_vector_device_code():
    kwargs = {"arch": "dav-c220", "ccec": "/opt/cann/bin/ccec"}
    assert "--cce-aicore-arch=dav-c220-vec" in ascendc_compile_command(
        "kernel.ascendc", "kernel.so", vector_only=True, **kwargs
    )
    assert "--cce-aicore-arch=dav-c220" in ascendc_compile_command(
        "kernel.ascendc", "kernel.so", **kwargs
    )


def _row_sum(x, out):
    out = ntl.sum(x, axis=1)  # noqa: F841


def _copy(x, out):
    out = x  # noqa: F841


def _repeat_last_axis(x, out):
    expanded = x.unsqueeze(3).expand((-1, -1, -1, 2)).flatten(start_dim=2)
    return expanded.flatten().tile((256,)), out.flatten().tile((256,))


def test_ascendc_dense_repeated_copy_uses_gather():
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
    assert "AscendC::Gather(y, x, offsets, 0, tile_size * 2);" in source
    assert "int64_t nt_blocks = (((32) * (256)) + 32 - 1) / 32;" in source


def test_ascendc_repeated_copy_on_npu():
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")

    kernel = nt.make(
        _repeat_last_axis, _copy, (nt.Tensor(3), nt.Tensor(3)), backend="ascendc"
    )
    data = torch.randn(4, 8, 128, dtype=torch.float16)
    data[0, 0, -1] = torch.nan
    output = torch.empty(4, 8, 256, dtype=data.dtype, device="npu")
    expected = data.repeat_interleave(2, dim=-1)
    kernel(data.npu(), output)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0, equal_nan=True)

    strided = torch.empty(4, 8, 256, dtype=data.dtype, device="npu")[..., ::2]
    strided.copy_(data)
    kernel(strided, output)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0, equal_nan=True)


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


def _small_addmm_arrangement(bias, left, right, out):
    destination = out.tile((64, 64))
    left = left.tile((64, 64)).tile((1, -1)).expand((-1, destination.shape[1]))
    right = right.tile((64, 64)).tile((-1, 1)).expand((destination.shape[0], -1))
    left.dtype = left.dtype.squeeze(0)
    right.dtype = right.dtype.squeeze(1)
    return bias.tile((64, 64)), left, right, destination


def _small_addmm(bias, left, right, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for i in range(left.shape[0]):
        acc += ntl.dot(left[i], right[i])
    out = (bias + acc).to(ntl.float16)  # noqa: F841


def _small_addmm_relu(bias, left, right, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for i in range(left.shape[0]):
        acc += ntl.dot(left[i], right[i])
    out = ntl.maximum(bias + acc, 0.0).to(ntl.float16)  # noqa: F841


def _small_addbmm_arrangement(bias, left, right, out):
    destination = out.tile((64, 64))
    left = left.permute((1, 0, 2)).flatten(start_dim=1).tile((64, -1))
    right = right.flatten(end_dim=2).tile((-1, 64))
    left = left.tile((1, -1)).expand((-1, destination.shape[1]))
    right = right.tile((-1, 1)).expand((destination.shape[0], -1))
    left.dtype = left.dtype.squeeze(0)
    right.dtype = right.dtype.squeeze(1)
    return bias.tile((64, 64)), left, right, destination


def _small_addbmm(bias, left, right, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for i in range(left.shape[0]):
        acc += ntl.dot(left[i], right[i])
    out = bias + acc  # noqa: F841


def test_ascendc_small_batched_matmul_accepts_implicit_fp16_store():
    shapes = ((32, 32), (4, 32, 32), (4, 32, 32), (32, 32))
    tensors = tuple(nt.Tensor(shape=shape, dtype=nt.float16) for shape in shapes)
    source = lower(
        _small_addbmm_arrangement, _small_addbmm, tensors, backend="ascendc"
    ).primary_source
    assert "constexpr int M = 32, N = 32, K = 128;" in source
    assert "AscendC::WholeReduceSum" in source
    assert "AscendC::Cast(output, sum, AscendC::RoundMode::CAST_RINT, nt_elements);" in source


def test_ascendc_small_matmul_uses_full_dense_tiles():
    shapes = ((16, 64), (16, 32), (32, 64), (16, 64))
    tensors = tuple(nt.Tensor(shape=shape, dtype=nt.float16) for shape in shapes)
    source = lower(
        _small_addmm_arrangement, _small_addmm_relu, tensors, backend="ascendc"
    ).primary_source
    assert "constexpr int M = 16, N = 64, K = 32;" in source
    assert "AscendC::TransDataTo5HD<half>" in source
    assert "AscendC::Maxs(ub_tile_0, sum, 0.0f, nt_elements);" in source
    assert "AscendC::WholeReduceSum" in source
    assert "int64_t nt_blocks = ((1024) + 64 - 1) / 64;" in source
    assert "first += stride" in source
    assert "SMALL_MATMUL_FALLBACK" not in source

    nonzero_padding = list(tensors)
    nonzero_padding[1] = nt.Tensor(shape=shapes[1], dtype=nt.float16, other=1)
    source = lower(
        _small_addmm_arrangement, _small_addmm_relu, tuple(nonzero_padding),
        backend="ascendc",
    ).primary_source
    assert "AscendC::TransDataTo5HD<half>" not in source


@pytest.mark.parametrize(
    "shape", [(32, 32, 32), (16, 64, 16), (64, 16, 64), (32, 32, 1), (64, 64, 32)]
)
def test_ascendc_small_matmul_numerics_on_npu(shape, monkeypatch):
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU device required")
    if shape == (64, 64, 32):
        monkeypatch.setenv("NINETOOTHED_ASCENDC_BLOCKS", "4")
    torch.manual_seed(20261203)
    m, n, k = shape
    shapes = ((m, n), (m, k), (k, n), (m, n))
    tensors = tuple(nt.Tensor(shape=shape, dtype=nt.float16) for shape in shapes)
    bias, left, right = (
        torch.randn(size, dtype=torch.float16) * 0.5 for size in shapes[:3]
    )
    bias[0, 0] = torch.nan
    expected = bias.float() + left.float() @ right.float()
    bias, left, right = (value.npu() for value in (bias, left, right))
    for application in (_small_addmm, _small_addmm_relu):
        kernel = nt.make(
            _small_addmm_arrangement, application, tensors,
            backend="ascendc", max_num_configs=1,
        )
        reference = expected.relu() if application is _small_addmm_relu else expected
        out = torch.empty_like(bias)
        kernel(bias, left, right, out)
        torch.npu.synchronize()
        torch.testing.assert_close(
            out.cpu(), reference.half(), atol=0.004, rtol=0.001, equal_nan=True
        )

        # A strided source must skip the packed transpose and use the SSA fallback.
        if shape == (32, 32, 32):
            strided = torch.empty((k, n * 2), dtype=right.dtype, device=right.device)[:, ::2]
            strided.copy_(right)
            kernel(bias, left, strided, out)
            torch.npu.synchronize()
            torch.testing.assert_close(
                out.cpu(), reference.half(), atol=0.004, rtol=0.001, equal_nan=True
            )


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


def _safe_softmax_row(x, out):
    maximum = ntl.max(x, axis=1)[:, None]
    shifted = ntl.where(maximum == float("-inf"), float("-inf"), x - maximum)
    numerator = ntl.exp(shifted)
    denominator = ntl.sum(numerator, axis=1)[:, None]
    out = numerator / ntl.where(denominator == 0.0, 1.0, denominator)  # noqa: F841


def _rms_norm_row(x, out):
    norm = ntl.rsqrt(ntl.sum(x * x, axis=1) / x.shape[1] + 1.0e-5)
    out = x * norm[:, None]  # noqa: F841


def _affine_row_arrangement(x, scale, out):
    scale = scale[None, :].expand((x.shape[0], -1))
    return x.tile((1, -1)), scale.tile((1, -1)), out.tile((1, -1))


def _affine_rms_row(x, scale, out):
    inv = ntl.rsqrt((ntl.sum(x * x, axis=1) / 32.0)[:, None] + 1.0e-5)
    value = x * inv * scale
    out = ntl.where(value < 0.0, 0.0 - value, value)  # noqa: F841


def test_ascendc_fused_row_graph_preserves_broadcast_and_mask_shapes():
    tensors = (
        nt.Tensor(shape=(259, 32), dtype=nt.float32),
        nt.Tensor(shape=(32,), dtype=nt.float32),
        nt.Tensor(shape=(259, 32), dtype=nt.float32),
    )
    source = lower(
        _affine_row_arrangement, _affine_rms_row, tensors, backend="ascendc"
    ).primary_source
    assert "AscendC::WholeReduceSum" in source
    assert "AscendC::Brcb" in source
    assert "AscendC::Sqrt" in source
    assert "nt_mask_elements = (nt_elements + 63) / 64 * 64" in source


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
    # CANN bitwise And only counts 16-bit lanes, so the mask is reinterpreted
    # as uint16 and the loop covers nt_n/16 lanes (= nt_n/8 bytes).
    assert "AscendC::And(" in source
    assert "nt_n / 16" in source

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
    result_buffer = (r"InitBuffer\(nt_output_queue, 1, (\d+)\)" if width == 32 else
                     r"InitBuffer\(nt_reduce_buf, (\d+)\)")
    result_bytes = int(re.search(result_buffer, source)[1])
    assert 8 * queued_elements + result_bytes <= 176 * 1024
    repeats = queued_elements // width * max(1, width // 64)
    assert repeats <= 255
    assert result_bytes >= 4 * repeats * (1 if width == 32 else result_lanes)
    assert ("AscendC::DataCopyPad(nt_go[nt_batch], nt_part" if width == 32 else
            f"nt_k * {result_lanes})") in source


def _padded_row_arrangement(x, out):
    return x.tile((1, 256)), out.tile((1,))


def _row_all(x, out):
    out = ntl.min((x != 0.0).to(ntl.float32), axis=1) != 0.0  # noqa: F841


def test_ascendc_padded_short_row_max_on_npu():
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")

    data = -torch.rand((513, 32)) - 1
    data[8, 3] = torch.nan
    data[16, :] = -torch.inf
    data[-1, -1] = torch.inf
    actual = torch.empty(513, dtype=torch.float32, device="npu")
    kernel = nt.make(
        _padded_row_arrangement, _maximum, (nt.Tensor(2), nt.Tensor(1)),
        backend="ascendc",
    )
    kernel(data.npu(), actual)
    torch.testing.assert_close(actual.cpu(), torch.amax(data, dim=1), equal_nan=True)


def test_ascendc_short_row_all_on_npu():
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")

    data = torch.randn(513, 32) - 0.5
    data[8, 3] = 0
    data[16, 7] = torch.nan
    data[16, 8] = -0.0
    data[17, 7] = torch.nan
    data[-1, -1] = -0.0
    actual = torch.empty(513, dtype=torch.bool, device="npu")
    kernel = nt.make(
        _row_arrangement, _row_all, (nt.Tensor(2), nt.Tensor(1)), backend="ascendc"
    )
    kernel(data.npu(), actual)
    torch.testing.assert_close(actual.cpu(), torch.all(data.bool(), dim=1))

    strided = torch.empty(1026, dtype=torch.bool, device="npu")[::2]
    kernel(data.npu(), strided)
    torch.testing.assert_close(strided.cpu(), torch.all(data.bool(), dim=1))


def _biased_row_dot_arrangement(bias, matrix, vector, out):
    column = vector[None, :].expand((matrix.shape[0], -1))
    return bias.tile((1,)), matrix.tile((1, -1)), column.tile((1, -1)), out.tile((1,))


def _biased_row_dot(bias, matrix, vector, out):
    out = bias + ntl.sum(matrix * vector, axis=1)  # noqa: F841


def test_ascendc_biased_row_dot_on_npu():
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")

    bias, matrix, vector = torch.randn(264), torch.randn(264, 32), torch.randn(32)
    actual = torch.empty(264, dtype=torch.float32, device="npu")
    kernel = nt.make(
        _biased_row_dot_arrangement, _biased_row_dot,
        (nt.Tensor(1), nt.Tensor(2), nt.Tensor(1), nt.Tensor(1)), backend="ascendc",
    )
    kernel(bias.npu(), matrix.npu(), vector.npu(), actual)
    torch.testing.assert_close(actual.cpu(), torch.addmv(bias, matrix, vector))


@pytest.mark.parametrize("width, rows_per_unit", [(96, 1), (28, 8), (29, 32)])
def test_ascendc_scalar_tiles_identify_complete_rows(width, rows_per_unit):
    source = lower(
        _softmax_row_arrangement, _softmax_row,
        tuple(nt.Tensor(shape=(2048, width), dtype=nt.float32) for _ in range(2)),
        backend="ascendc",
    ).primary_source
    assert "const bool nt_task_parallel = (((uintptr_t)out % 32ULL) == 0)" in source
    assert f"int64_t nt_blocks = (((2048) * (1)) + {rows_per_unit} - 1) / {rows_per_unit};" in source
    assert f"/ (int64_t)GetBlockNum()) * {rows_per_unit};" in source


@pytest.mark.parametrize("application", [_softmax_row, _safe_softmax_row])
def test_ascendc_short_row_softmax_lowers_to_batched_vector_instructions(application):
    source = lower(
        _softmax_row_arrangement,
        application,
        tuple(nt.Tensor(shape=(259, 32), dtype=nt.float32) for _ in range(2)),
        backend="ascendc",
    ).primary_source
    assert "AscendC::ReduceOrder::ORDER_ONLY_VALUE" in source
    assert "AscendC::WholeReduceSum(" in source
    assert source.count("AscendC::Brcb(") == 2
    clamps_denominator = "AscendC::Maxs(stat, stat, 1.0f, padded)" in source
    assert clamps_denominator == (application is _safe_softmax_row)
    assert "nt_task_parallel" in source


def test_ascendc_dynamic_rows_align_scalar_worker_boundaries():
    source = lower(
        _softmax_row_arrangement,
        _softmax_row,
        (nt.Tensor(2, dtype=nt.float32), nt.Tensor(2, dtype=nt.float32)),
        backend="ascendc",
    ).primary_source
    assert "((nt_units + nt_block_total - 1) / nt_block_total) * 32" in source


@pytest.mark.parametrize("width", [16, 32, 64])
def test_ascendc_short_row_softmax_numerics_on_npu(width):
    import torch

    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("NPU device required")

    rows = 259
    data = torch.randn((rows, width))
    data[0, :] = -torch.inf
    data[1, 0] = torch.nan
    data[7, -1] = torch.inf
    data[-1, 0] = -torch.inf

    for application in (_softmax_row, _safe_softmax_row):
        kernel = nt.make(
            _softmax_row_arrangement,
            application,
            (nt.Tensor(2, dtype=nt.float32), nt.Tensor(2, dtype=nt.float32)),
            backend="ascendc",
            max_num_configs=1,
        )
        expected = data.softmax(dim=1)
        if application is _safe_softmax_row:
            expected[0, :] = 0

        x = data.to("npu")
        out = torch.full_like(x, -1.0)
        kernel(x, out)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), expected, equal_nan=True)

        strided = torch.empty((rows, width * 2), device="npu")[:, ::2]
        strided.copy_(x)
        offset_out = torch.empty(rows * width + 1, device="npu")[1:].view_as(x)
        kernel(strided, offset_out)
        torch.npu.synchronize()
        torch.testing.assert_close(offset_out.cpu(), expected, equal_nan=True)


def test_ascendc_scalar_tiles_materialize_one_broadcast_reduction():
    source = lower(
        _softmax_row_arrangement, _rms_norm_row,
        tuple(nt.Tensor(shape=(2048, 32), dtype=nt.float32) for _ in range(2)),
        backend="ascendc",
    ).primary_source
    assert "const bool nt_task_parallel = (((uintptr_t)out % 32ULL) == 0)" in source
    assert "nt_tile_store" in source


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
