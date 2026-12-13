import threading
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import ninetoothed.backends.materializers.triton as materializer


@pytest.fixture
def replay_kernel():
    triton = pytest.importorskip("triton")

    if (
        triton.__version__ != "3.5.1"
        or not torch.cuda.is_available()
        or torch.version.hip is not None
    ):
        pytest.skip("requires Triton 3.5.1 CUDA")

    import triton.language as tl

    @triton.jit
    def fill(out, value):
        if value is None:
            tl.store(out, -17)
        else:
            tl.store(out, value)

    out = torch.empty(1, device="cuda", dtype=torch.int64)
    replay = materializer._prepare_cached_triton_runner(fill, (1,), (out, 16), {}, (0,))
    assert replay is not None

    return fill, replay, out


@pytest.mark.parametrize("invalidate", ["entry", "device", "replace"])
def test_replay_observes_authoritative_kernel_cache(replay_kernel, invalidate):
    from triton.runtime import driver

    kernel, run, out = replay_kernel
    device = driver.active.get_current_device()
    run(out, 16)
    assert out.item() == 16
    cache = kernel.device_caches[device][0]
    (key,) = cache

    if invalidate == "device":
        del kernel.device_caches[device]
    elif invalidate == "entry":
        del cache[key]
    else:
        # A recompiled entry with the same signature must be the one launched.
        replacement = copy(cache[key])
        replacement._run = Mock(wraps=replacement.run)
        cache[key] = replacement

    run(out, 16)

    if invalidate == "replace":
        replacement.run.assert_called_once()
    else:
        assert key in kernel.device_caches[device][0]


def test_replay_executes_the_new_binary_after_recompilation(replay_kernel):
    from triton.runtime import driver

    kernel, run, out = replay_kernel
    run(out, 16)
    run(out, 16)
    assert out.item() == 16
    updated = kernel.src.replace("tl.store(out, value)", "tl.store(out, value + 1)")
    assert kernel.src != updated
    kernel._unsafe_update_src(updated)
    kernel.device_caches[driver.active.get_current_device()][0].clear()

    for _ in range(2):
        out.zero_()
        run(out, 16)
        assert out.item() == 17


@pytest.mark.parametrize("phase", ["enter", "exit"])
def test_replay_preserves_falsey_launch_hooks(replay_kernel, monkeypatch, phase):
    from triton import knobs

    kernel, run, out = replay_kernel
    run(out, 16)
    events = []
    monkeypatch.setattr(
        kernel, "launch_metadata", lambda grid, meta, args: {"grid": grid}
    )

    class Hook:
        def __bool__(self):
            return False

        def __call__(self, metadata):
            fields = metadata.get()
            events.append((fields["stream"], fields["grid"]))

    monkeypatch.setattr(knobs.runtime, f"launch_{phase}_hook", Hook())
    run(out, 16)
    assert events == [(torch.cuda.current_stream().cuda_stream, (1,))]


def test_replay_uses_jit_scalar_types_and_overflow_errors(replay_kernel):
    kernel, replay, out = replay_kernel

    for value in (None, True, False, 1, 16, 17, 3.5, -(2**63), 2**31, 2**63, 2**64 - 1):
        kernel[(1,)](out, value)
        expected = out.item()
        out.fill_(42)
        replay(out, value)
        assert out.item() == expected

    for value in (-(2**63) - 1, 2**64):
        for launch in (kernel[(1,)], replay):
            with pytest.raises(OverflowError):
                launch(out, value)


def test_replay_preserves_null_and_host_pointer_validation(replay_kernel):
    kernel, _, out = replay_kernel
    # A zero grid still parses and validates pointers but never dereferences one.
    grid = (0,)
    run = materializer._prepare_cached_triton_runner(kernel, grid, (out, 16), {}, (0,))
    run(out, 16)
    empty = out[:0]
    assert empty.data_ptr() == 0
    host = torch.empty(1, dtype=out.dtype)

    for launch in (kernel[grid], run):
        launch(empty, 16)

        with pytest.raises(ValueError, match="cannot be accessed from Triton"):
            launch(host, 16)


def test_replay_uses_declared_specialization_policy(replay_kernel):
    import triton
    import triton.language as tl
    from triton.runtime import driver

    @triton.jit(do_not_specialize=["value"], do_not_specialize_on_alignment=["out"])
    def tagged(out, value, tag: tl.constexpr):
        tl.store(out, value + tag)

    base = torch.empty(2, device="cuda", dtype=torch.int32)
    run = materializer._prepare_cached_triton_runner(
        tagged, (1,), (base, 1), {"tag": 2}, (0,)
    )
    cache = tagged.device_caches[driver.active.get_current_device()][0]

    for dst, value in ((base, 1), (base[1:], 16), (base, 17)):
        run(dst, value)
        assert dst[0].item() == value + 2

    assert len(cache) == 1
    other = torch.empty(1, device="cuda", dtype=torch.int64)
    run(other, 17)
    assert other.item() == 19 and len(cache) == 2
    other_tag = materializer._prepare_cached_triton_runner(
        tagged, (1,), (other, 17), {"tag": 3}, (0,)
    )
    other_tag(other, 17)
    assert other.item() == 20 and len(cache) == 3


def test_replay_respects_debug_compile_hooks_and_global_checks(
    replay_kernel, monkeypatch
):
    from triton import knobs
    from triton.runtime import driver

    kernel, run, out = replay_kernel
    run(out, 16)

    with monkeypatch.context() as patch:
        patch.setattr(knobs.runtime, "debug", True)
        trace = Mock(wraps=kernel.run)
        patch.setattr(kernel, "run", trace)
        run(out, 16)
        trace.assert_called_once()

    with monkeypatch.context() as patch:
        patch.setitem(kernel.used_global_vals, ("v", 0), (1, {"v": 2}))

        with pytest.raises(RuntimeError, match="Global variable v has changed"):
            run(out, 16)

    kernel.device_caches[driver.active.get_current_device()][0].clear()
    hook = Mock(return_value=True)
    monkeypatch.setattr(knobs.runtime, "jit_cache_hook", hook)
    out.zero_()
    run(out, 16)
    hook.assert_called_once()
    assert out.item() == 0


@pytest.mark.parametrize("scratch", ["global", "profile"])
def test_replay_delegates_scratch_allocation(replay_kernel, scratch):
    from triton.backends.nvidia.driver import CudaLauncher
    from triton.runtime import _allocation

    launcher = object.__new__(CudaLauncher)
    launcher.global_scratch_size = 8 if scratch == "global" else 0
    launcher.profile_scratch_size = 8 if scratch == "profile" else 0
    launcher.global_scratch_align = launcher.profile_scratch_align = 16
    launcher.num_ctas = 2
    launcher.launch_cooperative_grid = False
    launcher.launch_pdl = False
    launcher.launch = Mock()
    compiled = SimpleNamespace(
        run=launcher, function=1, packed_metadata=(), launch_metadata=lambda *args: None
    )
    allocator = Mock()
    slot = (
        _allocation._allocator
        if scratch == "global"
        else _allocation._profile_allocator
    )
    token = slot.set(allocator)

    try:
        materializer._bind_compiled_triton_launcher(compiled, (3, 2))(stream=123)
    finally:
        slot.reset(token)

    allocator.assert_called_once_with(3 * 2 * 2 * 8, 16, 123)
    slots = launcher.launch.call_args.args[7:9]
    assert slots == (
        (allocator.return_value, None)
        if scratch == "global"
        else (None, allocator.return_value)
    )


def test_replay_reads_each_threads_device_cache_and_stream(replay_kernel, monkeypatch):
    from triton.runtime import driver

    kernel, run, out = replay_kernel
    run(out, 16)
    cache, keys, target, backend, binder = kernel.device_caches[
        torch.cuda.current_device()
    ]
    ((key, original),) = cache.items()
    launches = []

    for index in range(2):
        compiled = copy(original)
        compiled._run = Mock()
        launches.append(compiled.run)
        monkeypatch.setitem(
            kernel.device_caches,
            index,
            ({key: compiled}, keys, target, backend, binder),
        )
    # Model two CUDA device indices, not physical multi-GPU execution.

    local = threading.local()
    ready = threading.Barrier(2)
    monkeypatch.setattr(driver.active, "get_current_device", lambda: local.device)
    monkeypatch.setattr(driver.active, "get_current_stream", lambda device: 11 + device)

    def worker(index):
        local.device = index
        ready.wait(timeout=10)

        for _ in range(12):
            run(out, 16)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, (0, 1)))

    for index, launch in enumerate(launches):
        assert [call.args[3] for call in launch.call_args_list] == [11 + index] * 12
