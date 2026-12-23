"""Content-addressed, process-safe compiler artifact cache."""

import hashlib
import json
import os
import platform
import tempfile
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterator, Mapping

from ninetoothed.backends.toolchain import (
    ascendc_compiler_identity,
    bangc_compiler_identity,
    cuda_compiler_identity,
    resolve_ascendc_arch,
    resolve_bangc_arch,
)
from ninetoothed.ir import ir_to_dict

_CACHE_ROOT = Path(
    os.environ.get("NINETOOTHED_CACHE_DIR", Path.home() / ".ninetoothed")
)
_WORKER = os.environ.get("PYTEST_XDIST_WORKER")
CACHE_DIR = _CACHE_ROOT / "xdist" / _WORKER if _WORKER else _CACHE_ROOT
TRITON_CACHE_DIR = _CACHE_ROOT / "triton"
TOOLCHAIN_LOCK_DIR = _CACHE_ROOT / "toolchains"


def stable_digest(value: Any) -> str:
    """Hash compiler state using a deterministic JSON representation."""
    payload = json.dumps(
        _json_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def compilation_cache_key(compilation, *, toolchain=None) -> str:
    """Return a key covering source, IR, ABI, target, options, and toolchain."""
    request = compilation.request
    artifact = compilation.artifact

    return stable_digest(
        {
            "schema": 4,
            "frontend_module": {
                key: value
                for key, value in ir_to_dict(request.frontend).items()
                if key != "source"
            }
            if getattr(request, "frontend", None) is not None
            else None,
            "specialization_values": getattr(request, "specialization_values", None),
            "tensor_dtypes": getattr(request, "tensor_dtypes", None),
            "source": artifact.sources,
            "ssa": ir_to_dict(compilation.kernel.ssa),
            "launch_plan": ir_to_dict(compilation.launch_plan),
            "backend": artifact.backend.value,
            "target": _target_metadata(compilation),
            "compiler_options": compilation.kernel.compiler_options,
            "backend_options": request.backend_options,
            "pipeline": request.pipeline,
            "pass_options": request.pass_options,
            "architecture": _architecture(compilation),
            "toolchain": compilation_toolchain_identity(compilation)
            if toolchain is None
            else toolchain,
            "versions": _compiler_versions(),
        }
    )


def artifact_directory(key: str) -> Path:
    return _CACHE_ROOT / "artifacts" / key


def write_source(
    name: str,
    source: str,
    suffix: str,
    *,
    cache_key: str | None = None,
) -> Path:
    key = cache_key or stable_digest({"source": source, "suffix": suffix})
    path = artifact_directory(key) / f"{name}.{suffix}"
    atomic_write_text(path, source)

    return path


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> Path:
    path = Path(path)
    atomic_write_text(
        path,
        json.dumps(_json_value(manifest), indent=2, sort_keys=True) + "\n",
    )

    return path


def read_manifest(path: str | Path) -> Mapping[str, Any] | None:
    path = Path(path)

    if not path.is_file():
        return None

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def atomic_write_text(path: str | Path, content: str) -> None:
    path = Path(path)

    if path.is_file() and path.read_text(encoding="utf-8") == content:
        return

    _atomic_write(path, content.encode("utf-8"))


def atomic_write_bytes(path: str | Path, content: bytes) -> None:
    path = Path(path)

    if path.is_file() and path.read_bytes() == content:
        return

    _atomic_write(path, content)


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with cache_lock(path):
        if path.is_file() and path.read_bytes() == content:
            return

        descriptor, temporary = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )

        try:
            with os.fdopen(descriptor, "wb") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary, path)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


@contextmanager
def cache_lock(path: str | Path) -> Iterator[None]:
    """Hold a process lock associated with one cache artifact path."""
    lock_path = Path(f"{Path(path)}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open("a+b") as lock:
        _lock_file(lock)

        try:
            yield
        finally:
            _unlock_file(lock)


def _lock_file(file) -> None:
    if os.name == "nt":
        import msvcrt

        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_EX)


def _unlock_file(file) -> None:
    if os.name == "nt":
        import msvcrt

        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(file.fileno(), fcntl.LOCK_UN)


def _compiler_versions() -> Mapping[str, str]:
    result = {"python": platform.python_version()}

    for package in ("ninetoothed", "triton", "tilelang"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "unavailable"
    return result


def _architecture(compilation) -> Mapping[str, Any]:
    backend = compilation.artifact.backend.value
    backend_options = dict(compilation.request.backend_options or {})
    target = _target_metadata(compilation)
    architecture = {
        "machine": platform.machine(),
        "target": target,
        "cuda_arch": os.environ.get("TORCH_CUDA_ARCH_LIST"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }

    if target.get("platform") not in {None, "generic"} or target.get("compute_arch"):
        return architecture

    if backend == "ascendc":
        architecture["ascendc_target"] = resolve_ascendc_arch(
            backend_options.get("arch", "native")
        )
        # 执行几何（块级并行度）会改变发射出的 .ascendc 源，必须进缓存键，
        # 否则单块旧产物会被多块请求复用（正确性不受影响但计时/调优被污染）。
        # 只在**确实偏离单块**时并入：block_dim == 1 时发射源与基线逐字相同，
        # 再塞一份冗余几何信息只会把所有 kernel 的缓存键改掉，令基线已编译产物
        # 无法复用（昇腾上表现为把整轮 opt 评测从「命中缓存」退化成「全量重编译」）。
        execution = dict(compilation.artifact.metadata.get("ascendc_execution") or {})

        if execution.get("block_dim", 1) > 1:
            architecture["ascendc_execution"] = execution

        return architecture

    if backend == "bangc":
        architecture["bangc_target"] = resolve_bangc_arch(
            backend_options.get("arch", "native")
        )

        return architecture

    if backend == "cuda":
        target = str(backend_options.get("arch", "native"))
        architecture["cuda_target"] = target

        if target != "native":
            return architecture

    if backend in {"cuda", "tilelang", "triton"}:
        architecture.update(_runtime_cuda_architecture())
    return architecture


def _target_metadata(compilation) -> Mapping[str, Any]:
    target = getattr(compilation, "target", None)

    if target is not None and hasattr(target, "as_metadata"):
        return dict(target.as_metadata())

    artifact = getattr(compilation, "artifact", None)
    metadata = getattr(artifact, "metadata", {})

    if isinstance(metadata, Mapping):
        return dict(metadata.get("target", {}))
    return {}


def compilation_toolchain_identity(compilation) -> Mapping[str, Any]:
    """Return external compiler identity that affects emitted binaries."""
    backend = compilation.artifact.backend.value

    if backend == "ascendc":
        return {
            "ascendc": dict(
                ascendc_compiler_identity(),
                arch=resolve_ascendc_arch(
                    dict(compilation.request.backend_options or {}).get(
                        "arch", "native"
                    )
                ),
            )
        }

    if backend == "bangc":
        return {
            "bangc": dict(
                bangc_compiler_identity(),
                arch=resolve_bangc_arch(
                    dict(compilation.request.backend_options or {}).get(
                        "arch", "native"
                    )
                ),
            )
        }

    if backend == "cuda":
        return {"cuda": cuda_compiler_identity()}
    return {}


def _runtime_cuda_architecture() -> Mapping[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {
            "cuda_current_capability": None,
            "cuda_visible_capabilities": (),
        }

    def capability(device: int) -> str:
        major, minor = torch.cuda.get_device_capability(device)

        return f"sm_{major}{minor}"

    current = capability(torch.cuda.current_device())
    visible = tuple(
        dict.fromkeys(capability(device) for device in range(torch.cuda.device_count()))
    )

    return {
        "cuda_current_capability": current,
        "cuda_visible_capabilities": visible,
    }


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}

    if isinstance(value, (tuple, list, set, frozenset)):
        return [_json_value(item) for item in value]

    converted = ir_to_dict(value)

    if converted is not value:
        return _json_value(converted)
    return repr(value)


__all__ = [
    "CACHE_DIR",
    "TRITON_CACHE_DIR",
    "TOOLCHAIN_LOCK_DIR",
    "artifact_directory",
    "atomic_write_bytes",
    "atomic_write_text",
    "cache_lock",
    "compilation_cache_key",
    "compilation_toolchain_identity",
    "read_manifest",
    "stable_digest",
    "write_manifest",
    "write_source",
]
