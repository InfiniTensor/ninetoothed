from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from ninetoothed.backends.core import Artifact, BuiltArtifact, Target
from ninetoothed.backends.materializers.cuda import _cuda_wrapper
from ninetoothed.backends.materializers.native import native_wrapper
from ninetoothed.compiler.cache import (
    compilation_cache_key,
    stable_digest,
    write_source,
)
from ninetoothed.compiler.runtime import (
    _flatten_ffi_tensor_args,
    _public_values,
    _runtime_wrapper,
    load_built_artifact,
)
from ninetoothed.ir import LaunchABI, LaunchBinding, TensorSpec
from ninetoothed.targets import validate_artifact_materialization


class _Tensor:
    def __init__(self, shape, dtype="float32", device_type="cuda", device_index=0):
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type=device_type, index=device_index)


def _abi():
    return LaunchABI(public_args=("x", "out"), outputs=("out",))


def test_native_prepared_launch_uses_new_output_pointer(monkeypatch):
    runtime = SimpleNamespace(current_stream=lambda device: SimpleNamespace(ptr=0))
    monkeypatch.setattr(torch, "_test_native_runtime", runtime, raising=False)
    abi = LaunchABI(
        public_args=("x", "out"), outputs=("out",),
        kernel_args=tuple(LaunchBinding(name=name, source=name, kind="tensor") for name in ("x", "out")),
    )
    specs = tuple(TensorSpec(name=name, ndim=1, shape=("8",), dtype="float32") for name in ("x", "out"))
    calls = []

    def launch(x, out, stream):
        calls.append((x.value, out.value))
        return 0

    wrapped = native_wrapper(launch, abi, specs, device_types=("cpu",),
                             module="_test_native_runtime", stream_attr="ptr")
    x, out1, out2 = (torch.empty(8) for _ in range(3))
    wrapped(x, out1)
    wrapped(x, out2)
    wrapped(x, out1)
    original_pointer = out1.data_ptr()
    new_storage = torch.empty_like(out1)
    out1.set_(new_storage)
    wrapped(x, out1)
    assert calls == [(x.data_ptr(), original_pointer),
                     (x.data_ptr(), out2.data_ptr()),
                     (x.data_ptr(), original_pointer),
                     (x.data_ptr(), new_storage.data_ptr())]


def _specs():
    return (
        TensorSpec(name="x", ndim=2, shape=("m", "n"), dtype="float32"),
        TensorSpec(name="out", ndim=2, shape=("m", "n"), dtype="float32"),
    )


def _compilation(backend, backend_options=None, target=None):
    return SimpleNamespace(
        request=SimpleNamespace(
            backend_options=backend_options or {},
            pipeline=None,
            pass_options=None,
        ),
        artifact=SimpleNamespace(
            backend=SimpleNamespace(value=backend),
            sources={"kernel": "source"},
            metadata={"target": target or {}},
        ),
        kernel=SimpleNamespace(ssa=(), compiler_options={}),
        launch_plan=(),
    )


def test_runtime_binding_rejects_unknown_duplicate_and_missing_arguments():
    x = _Tensor((2, 3))
    out = _Tensor((2, 3))

    with pytest.raises(TypeError, match="Unknown kernel arguments"):
        _public_values(_abi(), (x, out), {"extra": 1}, specs=_specs())

    with pytest.raises(TypeError, match="passed twice"):
        _public_values(_abi(), (x,), {"x": x, "out": out}, specs=_specs())

    with pytest.raises(TypeError, match="Missing kernel arguments"):
        _public_values(_abi(), (x,), {}, specs=_specs())


@pytest.mark.parametrize(
    "value, message",
    (
        (_Tensor((6,)), "rank 1; expected 2"),
        (_Tensor((2, 3), dtype="float16"), "dtype float16; expected float32"),
        (_Tensor((2, 3), device_type="cpu"), "must be on a CUDA device"),
    ),
)
def test_runtime_binding_validates_tensor_contract(value, message):
    with pytest.raises(TypeError, match=message):
        _public_values(
            _abi(),
            (value, _Tensor((2, 3))),
            {},
            specs=_specs(),
        )


def test_runtime_binding_validates_static_dimensions_of_dynamic_shape():
    spec = TensorSpec(
        name="x",
        ndim=2,
        shape=("rows", "127"),
        dtype="float32",
        attrs={"source_ndim": 2, "source_shape": ("rows", "127")},
    )

    with pytest.raises(TypeError, match="expected dimension 1 to be 127"):
        _public_values(
            LaunchABI(public_args=("x",)),
            (_Tensor((3, 64)),),
            {},
            specs=(spec,),
        )


def test_runtime_wrappers_skip_empty_launches():
    abi = LaunchABI(public_args=("out",), outputs=("out",))
    output = SimpleNamespace(numel=lambda: 0)
    calls = []

    def launch(*args):
        calls.append(args)

    assert _runtime_wrapper(launch, abi)(output) is output
    assert _cuda_wrapper(launch, abi, ())(output) is output
    assert not calls


def test_runtime_tensor_validation_accepts_profile_device_types():
    value = _Tensor((2, 3), device_type="vendor")
    output = _Tensor((2, 3), device_type="vendor")

    assert _public_values(
        _abi(),
        (value, output),
        {},
        specs=_specs(),
        device_types=("vendor",),
    ) == {"x": value, "out": output}


def test_reload_rejects_non_cuda_triton_aot_profile():
    source = Artifact(
        backend=Target.TRITON,
        kernel_name="kernel",
        language="python/triton",
        sources={"kernel.py": "source"},
        metadata={
            "target": {
                "backend": "triton",
                "platform": "vendor-triton",
                "device_types": ("vendor",),
                "profile": {"backend_modes": {"triton": ("jit",)}},
            }
        },
    )
    built = BuiltArtifact(
        source=source,
        cache_key="key",
        source_path="kernel.py",
        binary_path="kernel.so",
        manifest_path="kernel.manifest.json",
        abi={},
    )

    with pytest.raises(ValueError, match="does not support `aot` materialization"):
        load_built_artifact(built)


def test_legacy_artifact_without_target_metadata_remains_compatible():
    source = Artifact(
        backend=Target.TRITON,
        kernel_name="legacy",
        language="python/triton",
        sources={"legacy.py": "source"},
        metadata={"schema": 2},
    )

    validate_artifact_materialization(source, mode="jit")


@pytest.mark.parametrize(
    "target, message",
    (
        ({}, "non-empty mapping"),
        ({"platform": "vendor"}, "profile metadata"),
        (
            {"platform": "vendor", "profile": {"backend_modes": {}}},
            "backend modes",
        ),
        (
            {
                "platform": "vendor",
                "profile": {"backend_modes": {"cuda": ("jit",)}},
            },
            "does not declare backend `triton`",
        ),
        (
            {
                "platform": "vendor",
                "profile": {"backend_modes": {"triton": ("jit",)}},
            },
            "target backend metadata is missing",
        ),
        (
            {
                "backend": "cuda",
                "platform": "vendor",
                "profile": {"backend_modes": {"triton": ("jit",)}},
            },
            "target backend `cuda` does not match artifact backend `triton`",
        ),
    ),
)
def test_artifact_with_malformed_target_metadata_is_rejected(target, message):
    source = Artifact(
        backend=Target.TRITON,
        kernel_name="malformed",
        language="python/triton",
        sources={"malformed.py": "source"},
        metadata={"target": target},
    )

    with pytest.raises(ValueError, match=message):
        validate_artifact_materialization(source, mode="jit")


def test_content_digest_is_stable_for_a_b_a_sources():
    a1 = stable_digest({"name": "same", "source": "A"})
    b = stable_digest({"name": "same", "source": "B"})
    a2 = stable_digest({"name": "same", "source": "A"})
    assert a1 == a2
    assert a1 != b


@pytest.mark.parametrize("backend", ("cuda", "tilelang", "triton"))
def test_native_gpu_capability_is_part_of_compilation_cache_key(backend, monkeypatch):
    import ninetoothed.compiler.cache as cache

    monkeypatch.setattr(
        cache,
        "_runtime_cuda_architecture",
        lambda: {
            "cuda_current_capability": "sm_80",
            "cuda_visible_capabilities": ("sm_80",),
        },
    )
    first = compilation_cache_key(_compilation(backend, {"arch": "native"}))
    monkeypatch.setattr(
        cache,
        "_runtime_cuda_architecture",
        lambda: {
            "cuda_current_capability": "sm_90",
            "cuda_visible_capabilities": ("sm_90",),
        },
    )
    second = compilation_cache_key(_compilation(backend, {"arch": "native"}))

    assert first != second


def test_explicit_cuda_arch_does_not_query_runtime_device(monkeypatch):
    import ninetoothed.compiler.cache as cache

    def unexpected_query():
        raise AssertionError("Explicit CUDA targets must not query a runtime device.")

    monkeypatch.setattr(cache, "_runtime_cuda_architecture", unexpected_query)
    compilation_cache_key(_compilation("cuda", {"arch": "sm_90"}))


def test_platform_profile_is_part_of_compilation_cache_key(monkeypatch):
    import ninetoothed.compiler.cache as cache

    def unexpected_query():
        raise AssertionError("A concrete platform must not query CUDA architecture.")

    monkeypatch.setattr(cache, "_runtime_cuda_architecture", unexpected_query)
    first = compilation_cache_key(
        _compilation(
            "triton",
            target={"platform": "vendor-a", "compute_arch": "arch-a"},
        )
    )
    second = compilation_cache_key(
        _compilation(
            "triton",
            target={"platform": "vendor-b", "compute_arch": "arch-b"},
        )
    )

    assert first != second


def test_cuda_compiler_identity_is_part_of_compilation_cache_key(monkeypatch):
    import ninetoothed.compiler.cache as cache

    monkeypatch.setattr(
        cache,
        "cuda_compiler_identity",
        lambda: {"available": True, "path": "/opt/vendor-a/cucc", "version": "A"},
    )
    first = compilation_cache_key(_compilation("cuda", {"arch": "native"}))
    pinned = cache.compilation_toolchain_identity(
        _compilation("cuda", {"arch": "native"})
    )
    monkeypatch.setattr(
        cache,
        "cuda_compiler_identity",
        lambda: {"available": True, "path": "/opt/vendor-b/cucc", "version": "B"},
    )
    second = compilation_cache_key(_compilation("cuda", {"arch": "native"}))

    assert first != second
    assert (
        compilation_cache_key(
            _compilation("cuda", {"arch": "native"}), toolchain=pinned
        )
        == first
    )


def test_concurrent_source_writes_are_atomic(tmp_path, monkeypatch):
    import ninetoothed.compiler.cache as cache

    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    source = "def kernel():\n    return 1\n"

    with ThreadPoolExecutor(max_workers=8) as executor:
        paths = tuple(
            executor.map(
                lambda _: write_source("kernel", source, "py"),
                range(32),
            )
        )

    assert len(set(paths)) == 1
    assert paths[0].read_text(encoding="utf-8") == source


def test_ffi_tensor_views_preserve_storage_span():
    storage = torch.arange(24).reshape(4, 6)
    binding = SimpleNamespace(kind="tensor")
    cases = (
        (storage[1:3, 1:5:2], 9),
        (storage[:0], 0),
        (storage[:, :1].expand(-1, 3), 19),
    )

    for view, span in cases:
        (flattened,), keepalive = _flatten_ffi_tensor_args((binding,), (view,))
        assert flattened.shape == (span,)
        assert flattened.storage_offset() == view.storage_offset()
        assert (
            flattened.untyped_storage().data_ptr()
            == storage.untyped_storage().data_ptr()
        )
        assert keepalive[0] is flattened
