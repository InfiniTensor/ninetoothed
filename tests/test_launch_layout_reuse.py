import pytest
import torch

import ninetoothed
import ninetoothed.compiler.runtime as runtime
from ninetoothed import Tensor, block_size

BLOCK = block_size()


def _arrangement(x, y, out):
    return x.tile((BLOCK,)), y.tile((BLOCK,)), out.tile((BLOCK,))


def _add(x, y, out):
    out = x + y  # noqa: F841


def _kernel(name):
    return ninetoothed.make(
        _arrangement, _add, (Tensor(1), Tensor(1), Tensor(1)), kernel_name=name
    )


def _count_prepares(monkeypatch):
    counter = []
    original = runtime._bound_values

    def counted(*args, **kwargs):
        counter.append(1)

        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "_bound_values", counted)

    return counter


def test_recent_layout_guard_matches_fresh_views_and_checks_aliases():
    storage = torch.empty(64)
    x = storage[::2]
    y = torch.empty(64)[::2]
    args = (x, y)
    kwargs = {"scale": -0.0}
    key = runtime._runtime_layout_key(args, kwargs)
    matches = runtime._layout_replay_guard(key, args, kwargs)

    assert matches((torch.empty(64)[1::2], y), kwargs)
    assert not matches((x, storage[1::2]), kwargs)
    assert not matches((x, x), kwargs)
    assert not matches((x, torch.empty(32)), kwargs)
    assert not matches((x, torch.empty(64, dtype=torch.double)[::2]), kwargs)
    assert not matches(args, {"scale": 0.0})
    assert not matches(args, {"other": -0.0})

    alias_args = (x, x)
    alias_key = runtime._runtime_layout_key(alias_args, {})
    alias_matches = runtime._layout_replay_guard(alias_key, alias_args, {})
    assert alias_matches((y, y), {})
    assert not alias_matches((x, storage[::2]), {})


def test_recent_layout_declines_tensor_without_accessible_storage():
    x = torch.empty(4)
    guard = runtime._layout_replay_guard(
        runtime._runtime_layout_key((x,), {}), (x,), {}
    )

    def check(row):
        assert type(row) is torch.Tensor
        assert runtime._runtime_layout_key((row,), {}) is None
        assert not guard((row,), {})

        return row

    torch.vmap(check)(torch.empty(2, 4))


def test_recent_guard_agrees_with_layout_key_for_mixed_argument_slots():
    buf = torch.empty(32)
    x = buf[:8]
    args = (1, x)
    kwargs = {"other": buf[4:12], "scale": -0.0}
    key = runtime._runtime_layout_key(args, kwargs)
    matches = runtime._layout_replay_guard(key, args, kwargs)
    candidates = [
        (args, kwargs),
        ((1, buf[1:9]), kwargs),
        ((True, x), kwargs),
        ((1.0, x), kwargs),
        ((1, buf[::4]), kwargs),
        ((1, x.double()), kwargs),
        ((1, buf[:0]), kwargs),
        (args, kwargs | {"other": buf[-8:]}),
        (args, kwargs | {"other": x}),
        (args, kwargs | {"scale": 0.0}),
        (args, dict(reversed(kwargs.items()))),
        ((1,), {"x": x, **kwargs}),
    ]

    if torch.cuda.is_available():
        candidates.append(((1, x.cuda()), kwargs))

    for actual, named in candidates:
        assert matches(actual, named) == (
            runtime._runtime_layout_key(actual, named) == key
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_native_static_launch_does_not_replay_old_pointers():
    from ninetoothed.backends.materializers.cuda import _cuda_wrapper
    from ninetoothed.ir import LaunchABI, LaunchBinding

    abi = LaunchABI(
        public_args=("x",),
        kernel_args=(LaunchBinding(name="x", kind="tensor", source="x"),),
    )
    addresses = []

    def record(pointer, stream):
        addresses.append(pointer.value)

        return 0

    launch = _cuda_wrapper(record, abi, ())
    first = torch.empty(8, device="cuda")
    second = torch.empty_like(first)
    launch(first)
    launch(second)
    assert addresses == [first.data_ptr(), second.data_ptr()]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fresh_outputs_and_slices_reuse_the_prepared_launch(monkeypatch):
    kernel = _kernel("layout_reuse_slices")
    x = torch.randn(4, 1000, device="cuda")
    y = torch.randn(4, 1000, device="cuda")
    kernel(x[0], y[0], torch.empty(1000, device="cuda"))
    prepares = _count_prepares(monkeypatch)

    for _ in range(3):
        for row in range(4):
            out = torch.empty(1000, device="cuda")
            kernel(x[row], y[row], out)
            torch.testing.assert_close(out, x[row] + y[row])

    assert not prepares


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_aliasing_and_strides_are_part_of_the_layout():
    kernel = _kernel("layout_reuse_alias")
    x = torch.randn(1024, device="cuda")
    y = torch.randn(1024, device="cuda")

    out = torch.empty_like(x)
    kernel(x, y, out)
    torch.testing.assert_close(out, x + y)

    # Same shapes, strides and dtypes, but the output now aliases an input.
    expected = x + y
    kernel(x, y, x)
    torch.testing.assert_close(x, expected)

    # Same shape with a different stride must not replay the contiguous plan.
    wide = torch.randn(1024, 2, device="cuda")
    out = torch.empty(1024, device="cuda")
    kernel(wide[:, 1], y, out)
    torch.testing.assert_close(out, wide[:, 1] + y)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_replay_respecializes_misaligned_pointers_and_binds_keyword_names(monkeypatch):
    def subtract(x, y, out):
        out = x - y  # noqa: F841

    kernel = ninetoothed.make(
        _arrangement,
        subtract,
        (Tensor(1), Tensor(1), Tensor(1)),
        num_warps=4,
        num_stages=1,
        kernel_name="offset_keyword_replay",
    )
    base = torch.arange(129.0, device="cuda")
    y = torch.ones(128, device="cuda")
    out = torch.empty_like(y)
    kernel(x=base[:-1], y=y, out=out)
    prepares = _count_prepares(monkeypatch)
    x = base[1:].requires_grad_()
    assert base.data_ptr() % 16 == 0 and x.data_ptr() % 16 != 0
    kernel(x=x, y=y, out=out)
    torch.testing.assert_close(out, x - y)
    assert not prepares
    kernel(y=x, out=out, x=y)
    torch.testing.assert_close(out, y - x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compiled_replay_checks_alignment_and_uses_current_stream(monkeypatch):
    import triton
    from triton.backends.nvidia.driver import CudaLauncher

    if triton.__version__ != "3.5.1" or torch.version.hip is not None:
        pytest.skip("requires the Triton 3.5.1 CUDA launcher")

    def fixed_tile(x, y, out):
        return x.tile((128,)), y.tile((128,)), out.tile((128,))

    kernel = ninetoothed.make(
        fixed_tile,
        _add,
        (Tensor(1), Tensor(1), Tensor(1)),
        num_warps=4,
        num_stages=1,
        kernel_name="compiled_layout_replay",
    )
    storage = torch.arange(129.0, device="cuda")
    aligned, unaligned = storage[:-1], storage[1:]
    y = torch.ones(128, device="cuda")
    torch.cuda.synchronize()

    streams = []
    init = CudaLauncher.__init__

    def traced_launcher(self, *args):
        init(self, *args)
        launch = self.launch

        def launched(gx, gy, gz, stream, *args):
            streams.append(stream)

            return launch(gx, gy, gz, stream, *args)

        self.launch = launched

    monkeypatch.setattr(CudaLauncher, "__init__", traced_launcher)
    runs = []
    run = kernel._kernel.run

    def counted(*args, **kwargs):
        runs.append(kwargs)

        return run(*args, **kwargs)

    monkeypatch.setattr(kernel._kernel, "run", counted)
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        for x in (aligned, aligned, unaligned, unaligned, aligned):
            out = torch.empty_like(y)
            kernel(x, y, out)
            torch.testing.assert_close(out, x + y)

    assert len(runs) == 2
    assert streams == [stream.cuda_stream] * 5

    calls = []

    def hook(*args, **kwargs):
        calls.append(kwargs)

    kernel._kernel.add_pre_run_hook(hook)
    kernel(aligned, y, torch.empty_like(y))
    assert len(runs) == 3 and len(calls) == 1
    assert "BLOCK" in calls[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_scalar_arguments_are_part_of_the_layout():
    def arrangement(x, out, scale):
        return x.tile((BLOCK,)), out.tile((BLOCK,)), scale

    def application(x, out, scale):
        out = x * scale  # noqa: F841

    kernel = ninetoothed.make(
        arrangement,
        application,
        (Tensor(1), Tensor(1), Tensor(0, constexpr=True)),
        kernel_name="layout_reuse_scalar",
    )
    x = torch.randn(1024, device="cuda")

    for value in (2, 3, 2):
        out = torch.empty_like(x)
        kernel(x, out, value)
        torch.testing.assert_close(out, x * value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_warps", [4, (4, 8)])
def test_one_element_scalar_binding_uses_current_contents(num_warps):
    def arrangement(x, out, scale):
        return x.tile((16,)), out.tile((16,)), scale

    def application(x, out, scale):
        out = x * scale  # noqa: F841

    kernel = ninetoothed.make(
        arrangement,
        application,
        (Tensor(1), Tensor(1), Tensor(0, constexpr=True)),
        kernel_name="one_element_scalar",
        num_warps=num_warps,
        num_stages=1,
    )
    x = torch.ones(16, device="cuda")
    out = torch.empty_like(x)
    scale = torch.tensor([2], device="cuda")
    kernel(x, out, scale)
    torch.testing.assert_close(out, 2 * x)

    kernel(x, out, torch.tensor([3], device="cuda"))
    torch.testing.assert_close(out, 3 * x)
    scale.fill_(4)
    kernel(x, out, scale)
    torch.testing.assert_close(out, 4 * x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tuning_with_device_scalar_preserves_generator(tmp_path, monkeypatch):
    import ninetoothed.auto_tuner as auto_tuner

    def arrangement(x, scale, out):
        return x.tile((16,)), scale, out.tile((16,))

    def application(x, scale, out):
        out = x * scale  # noqa: F841

    monkeypatch.setattr(auto_tuner, "_AUTO_TUNING_CACHE_DIR", tmp_path)
    kernel = ninetoothed.make(
        arrangement,
        application,
        (Tensor(1), Tensor(0, constexpr=True), Tensor(1)),
        num_warps=(4, 8),
        num_stages=1,
        kernel_name="device_scalar_tuning",
    )
    x = torch.ones(16, device="cuda")
    out = torch.empty_like(x)
    kernel(x, torch.tensor([3], device="cuda"), out)
    torch.testing.assert_close(out, 3 * x)
    # An invalidated capture poisons the default generator even after tuning returns.
    torch.rand(1, device="cuda")
