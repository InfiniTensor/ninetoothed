from copy import copy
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


@pytest.mark.parametrize("phase", ["enter", "exit"])
def test_replay_preserves_falsey_launch_hooks(replay_kernel, monkeypatch, phase):
    from triton import knobs

    _, run, out = replay_kernel
    run(out, 16)
    events = []

    class Hook:
        def __bool__(self):
            return False

        def __call__(self, metadata):
            events.append(metadata.get()["stream"])

    monkeypatch.setattr(knobs.runtime, f"launch_{phase}_hook", Hook())
    run(out, 16)
    assert events == [torch.cuda.current_stream().cuda_stream]
