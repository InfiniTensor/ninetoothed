"""manifest：1124 个算子 × 至多 3 个尺寸档，一次生成、全平台冻结。

用法：
    python -m bench.cli build-manifest --out bench/manifest.json [--limit N] [--audit <json>]

做法：
- 从 `ntops.lab/src/ntops_lab/operator_manifest.json` 取算子清单（1124 条，全部 done）；
- 用 AST 读 spec 的 `make_inputs` 签名 / 默认值 / `check()` 容差，**不执行内核**；
- 尺寸档由"旋钮"决定（numel / rows / m,n,k / hidden），没有旋钮的只测默认档；
- 逐档实际调用一次 `make_inputs(device="cpu")` 校验形状、算字节数（导入时把 `ninetoothed.make` 打桩）；
- 顺带并入交付包的 audit 判定（现状：vectorized / multicore_scalar / degenerate / not_captured）。
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_WORKSPACE = HERE.parent

# ---------------------------------------------------------------- paths


def _first_dir(*candidates: Any) -> Path | None:
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(str(candidate))
        if path.is_dir():
            return path
    return None


def _installed_src(module: str) -> Path | None:
    """pip 安装形态：`.../site-packages/x/__init__.py` 或 `.../src/x/__init__.py`。"""
    import importlib.util

    try:
        spec = importlib.util.find_spec(module)
    except Exception:  # noqa: BLE001
        return None
    if not spec or not spec.origin:
        return None
    origin = Path(spec.origin).resolve()
    parent = origin.parent
    return parent.parent if parent.name == "src" else parent.parent


def ntops_src() -> Path:
    env = os.environ.get("NTOPS_REPO")
    root = _first_dir(
        (Path(env) / "src") if env else None,
        r"D:/C_UsersData/Workspace/_nf-repos/ntops.lab/src",
        DEFAULT_WORKSPACE / "_nf-repos" / "ntops.lab" / "src",
        _installed_src("ntops_lab"),
    )
    if root is None:
        raise SystemExit("找不到 ntops.lab：设置 NTOPS_REPO=<repo 根>，或 pip install -e ntops.lab")
    return root


def ninetoothed_src() -> Path:
    env = os.environ.get("NINETOOTHED_REPO")
    env_path = Path(env) if env else None
    root = _first_dir(
        # 兼容两种写法：<repo>/src（推荐）或直接指向 <repo>/src
        (env_path / "src") if env_path else None,
        env_path,
        r"D:/C_UsersData/Workspace/_nf-repos/ninetoothed/src",
        DEFAULT_WORKSPACE / "_nf-repos" / "ninetoothed" / "src",
        Path(r"C:/Users/86153/Desktop/九齿赛题1-2-交付包-2026-12-09/验证材料代码/ninetoothed-patched/src"),
        _installed_src("ninetoothed"),
    )
    if root is None:
        raise SystemExit("找不到 ninetoothed：设置 NINETOOTHED_REPO=<repo 根>，或 pip install ninetoothed")
    return root


def ensure_syspath() -> None:
    for path in (str(ntops_src()), str(ninetoothed_src())):
        if path not in sys.path:
            sys.path.insert(0, path)
    if not os.environ.get("NINETOOTHED_CACHE_DIR"):
        import tempfile

        candidates: list[Path] = []
        try:
            candidates.append(Path(tempfile.gettempdir()) / "ntbench-cache")
        except Exception:  # noqa: BLE001
            pass
        candidates += [HERE / ".cache", Path.cwd() / "nt-cache"]
        for base in candidates:
            try:
                base.mkdir(parents=True, exist_ok=True)
                probe = base / ".write-probe"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
                os.environ["NINETOOTHED_CACHE_DIR"] = str(base)
                break
            except OSError:
                continue


# ---------------------------------------------------------------- size policy

SIZE_POLICY: dict[frozenset[str], list[tuple[str, dict[str, Any]]]] = {
    frozenset({"numel"}): [
        ("S", {"numel": 1 << 12}),
        ("M", {"numel": 1 << 20}),
        ("L", {"numel": 1 << 24}),
    ],
    frozenset({"rows", "dim"}): [
        ("S", {"rows": 256}),
        ("M", {"rows": 4096}),
        ("L", {"rows": 32768}),
    ],
    frozenset({"hidden"}): [
        ("S", {"hidden": 32}),
        ("M", {"hidden": 256}),
        ("L", {"hidden": 512}),
    ],
    frozenset({"m", "n", "k"}): [
        ("S", {"m": 128, "n": 128, "k": 128}),
        ("M", {"m": 512, "n": 512, "k": 512}),
        ("L", {"m": 2048, "n": 2048, "k": 2048}),
    ],
    frozenset({"batch", "m", "n", "k"}): [
        ("S", {"batch": 1, "m": 256, "n": 256, "k": 256}),
        ("M", {"batch": 2, "m": 512, "n": 512, "k": 512}),
        ("L", {"batch": 4, "m": 1024, "n": 1024, "k": 1024}),
    ],
    frozenset({"m", "k"}): [
        ("S", {"m": 256, "k": 256}),
        ("M", {"m": 1024, "k": 1024}),
        ("L", {"m": 4096, "k": 1024}),
    ],
    frozenset({"rows", "classes"}): [
        ("S", {"rows": 256}),
        ("M", {"rows": 4096}),
        ("L", {"rows": 16384}),
    ],
}

#: 这些算子有旋钮但形状语义不适合放大（轴/尺寸常量），只测默认档
DEFAULT_ONLY = {"dim", "size", "shape", "vocab", "channels", "output_size", "length",
                "groups", "num_classes", "n", "batch", "rows", "m"}


def _knobs(params: list[str]) -> frozenset[str]:
    ignore = {"device", "dtype"}
    return frozenset(p for p in params if p not in ignore)


def size_buckets(params: list[str]) -> list[tuple[str, dict[str, Any]]]:
    knobs = _knobs(params)
    for key, buckets in SIZE_POLICY.items():
        if key <= knobs:
            return buckets
    return [("D", {})]


# ---------------------------------------------------------------- spec introspection


@dataclass
class SpecInfo:
    module: str
    path: Path
    params: list[str]
    defaults: dict[str, Any]
    atol: float
    rtol: float
    constants: dict[str, Any] = field(default_factory=dict)
    dtype_default: str = "float32"


def _spec_rel(record: dict[str, Any]) -> str:
    return record["file"].replace("kernels/", "")[:-3].replace("/", ".")


def spec_path(record: dict[str, Any]) -> Path:
    rel = _spec_rel(record)
    return ntops_src() / "ntops_lab" / "testing" / "specs" / (rel.replace(".", "/") + ".py")


def spec_module(record: dict[str, Any]) -> str:
    return "ntops_lab.testing.specs." + _spec_rel(record)


def read_spec(record: dict[str, Any]) -> SpecInfo:
    path = spec_path(record)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    params: list[str] = []
    defaults: dict[str, Any] = {}
    atol, rtol = 1.0e-3, 1.0e-3
    constants: dict[str, Any] = {}
    dtype_default = "float32"
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "make_inputs":
            params = [a.arg for a in node.args.args]
            for arg, default in zip(node.args.args[len(params) - len(node.args.defaults):], node.args.defaults):
                try:
                    defaults[arg.arg] = ast.literal_eval(default)
                except Exception:  # noqa: BLE001
                    if arg.arg == "dtype":
                        text = ast.unparse(default).replace("torch.", "").strip()
                        if text:
                            dtype_default = text
        elif isinstance(node, ast.FunctionDef) and node.name == "check":
            for arg, default in zip(node.args.args[-len(node.args.defaults):], node.args.defaults):
                try:
                    value = ast.literal_eval(default)
                except Exception:  # noqa: BLE001
                    continue
                if arg.arg == "atol":
                    atol = float(value)
                elif arg.arg == "rtol":
                    rtol = float(value)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try:
                        constants[target.id] = ast.literal_eval(node.value)
                    except Exception:  # noqa: BLE001
                        pass
    return SpecInfo(spec_module(record), path, params, defaults, atol, rtol, constants, dtype_default)


#: 少数算子的 `make_inputs` 有必填参数、`run` 有额外关键字 —— 表值取各自 spec 的 `check()`。
#: 只有这些算子会把 `manual` 标进 cell，runner 先生成输入再算 run 关键字。
MANUAL: dict[str, dict[str, Any]] = {
    "affine_grid": {"make": {"size": (16, 16)}, "run": {}, "torch": {}},
    "bilinear": {"make": {"shape": (8192, 8, 8, 4)}, "run": {}, "torch": {}},
    "fold": {
        "make": {"channels": 1, "output_size": (4, 4)},
        "run": {"output_size": (4, 4), "kernel_size": (3, 3), "dilation": 1, "padding": 1, "stride": 1},
        "torch": {"output_size": (4, 4)},
    },
    "upsample_bilinear": {"make": {"shape": (8, 3, 16, 16)}, "run": {"scale_factor": 2}, "torch": {"scale_factor": 2}},
    "upsample_linear1d": {"run": {"scale_factor": 2}, "torch": {"scale_factor": 2}},
    "upsample_nearest1d": {"run": {"scale_factor": 2}, "torch": {"scale_factor": 2}},
    "upsample_nearest2d": {"run": {"scale_factor": (2, 2)}, "torch": {"scale_factor": (2, 2)}},
    "upsample_nearest3d": {"run": {"scale_factor": (2, 2, 2)}, "torch": {"scale_factor": (2, 2, 2)}},
    "upsample_nearest_exact1d": {"run": {"scale_factor": 2}, "torch": {"scale_factor": 2}},
    "eye": {"run": {"n": 512, "m": None}, "torch": {"n": 512, "m": None}},
    "eye_m": {"run": {"n": 512, "m": None}, "torch": {"n": 512, "m": None}},
    "one_hot": {"make": {"num_classes": 16}, "run": {"num_classes": 16}, "torch": {"num_classes": 16}},
    "multi_head_attention_forward": {"run": {"training": False, "need_weights": False}, "torch": {}},
    "max_unpool1d": {"make": {"length": 32}, "run": "unpool", "torch": "unpool_length"},
    "max_unpool2d": {"make": {"size": (16, 16)}, "run": "unpool", "torch": "unpool_spatial"},
    "max_unpool3d": {"make": {"size": (8, 8, 8)}, "run": "unpool", "torch": "unpool_spatial"},
}


def run_extra_kwargs(spec: Any, device: str, dtype: Any = None) -> dict[str, Any]:
    """少数 `run` 自带 `device`/`dtype`（如 creation/eye）：必须显式传，否则默认 cuda。"""
    import inspect

    extra: dict[str, Any] = {}
    try:
        parameters = inspect.signature(spec.run).parameters
    except (TypeError, ValueError):
        return extra
    if "device" in parameters:
        extra["device"] = device
    if dtype is not None and "dtype" in parameters:
        extra["dtype"] = dtype
    return extra


def manual_run_kwargs(op: str | None, inputs: list[Any], which: str = "run") -> dict[str, Any]:
    """取该算子在 `check()` 里实际用的关键字（run 与 run_pytorch 的签名可能不同）。

    注意：`which` 必须按"键是否存在"判断，不能写 `spec.get(which) or spec.get("run")` ——
    空字典 `{}`（表示"这个算子 torch 侧不需要额外关键字"）会被当成假值而误回落。
    """
    if not op:
        return {}
    spec = MANUAL.get(op) or {}
    value = spec[which] if which in spec else (spec.get("run") or {})
    if isinstance(value, dict):
        return dict(value)
    tensor = inputs[0]
    pooled = tuple(int(dim) for dim in tensor.shape[2:])
    # 这几个算子都是 kernel=2/stride=2 的 max_pool 逆过程：原尺寸 = pooled × 2
    if value == "unpool":  # nt 侧要 (N, C, *orig_spatial)
        return {"output_size": (int(tensor.shape[0]), int(tensor.shape[1]), *(2 * dim for dim in pooled))}
    if value == "unpool_length":  # torch 1d 侧要 output_length（原长度）
        return {"output_length": 2 * int(tensor.shape[2])}
    if value == "unpool_spatial":  # torch 2d/3d 侧要 original spatial size
        return {"output_size": tuple(2 * dim for dim in pooled)}
    return {}


# ---------------------------------------------------------------- audit join

RECIPE_RULES = (
    ("linear", None, "R4-cube-epilogue", "P0"),
    ("reduction", None, "R2-reduce", "P0"),
    ("normalization", None, "R3-rownorm", "P0"),
    ("fused/fla", None, "R5-flash", "P1"),
    ("fused/general", "attention", "R5-flash", "P1"),
    ("fused/general", "flash", "R5-flash", "P1"),
    ("fused/general", "norm", "R3-rownorm", "P0"),
    ("fused/general", None, "R6-chain", "P1"),
    ("layout", "conv", "R8-im2col-cube", "P1"),
    ("layout", "pool", "R8-im2col-cube", "P1"),
    ("layout", "upsample", "R8-im2col-cube", "P1"),
    ("layout", "interpolate", "R8-im2col-cube", "P1"),
    ("layout", "embedding", "R8-im2col-cube", "P1"),
    ("layout", None, "R7-layout", "P2"),
    ("creation", None, "R1-pointwise", "P2"),
)


def classify(op: str, category: str) -> tuple[str, str]:
    name = op.lower()
    for cat, needle, recipe, priority in RECIPE_RULES:
        if cat != category:
            continue
        if needle is None or needle in name:
            return recipe, priority
    return "R1-pointwise", "P2"


def load_audit(path: str | None) -> dict[str, dict[str, Any]]:
    if not path:
        env = os.environ.get("NTBENCH_AUDIT")
        path = env
    if not path:
        candidates = [
            Path(r"C:/Users/86153/Desktop/九齿赛题1-2-交付包-2026-12-09/验证材料代码/results/audit-gate-select1.json")
        ]
        path = next((str(p) for p in candidates if p.is_file()), None)
    if not path or not Path(path).is_file():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {row["op"]: row for row in data.get("rows", [])}


# ---------------------------------------------------------------- import with stub


class _ImportStub:
    """导入 spec 时把 `make` 打桩：不编译、不上设备，只拿签名与 make_inputs。"""

    def __init__(self) -> None:
        self._make = None
        self.captured: list[Any] = []

    def __enter__(self) -> "_ImportStub":
        import ninetoothed

        self._make = ninetoothed.make

        def fake(*args, **kwargs):
            self.captured.append((args, kwargs))
            return lambda *a, **k: None

        ninetoothed.make = fake  # type: ignore[assignment]
        return self

    def __exit__(self, *exc: Any) -> None:
        import ninetoothed

        if self._make is not None:
            ninetoothed.make = self._make  # type: ignore[assignment]


def required_values(info: "SpecInfo") -> dict[str, Any]:
    """必填参数（无默认值）从 spec 的模块常量里取：`size` → `SIZES[0]`、`shape` → `SHAPES[0]`。"""
    values: dict[str, Any] = {}
    for name in info.params:
        if name in info.defaults or name in {"device", "dtype"}:
            continue
        for key in (name.upper(), name.upper() + "S", "DEFAULT_" + name.upper()):
            if key in info.constants:
                value = info.constants[key]
                if isinstance(value, (list, tuple)) and value:
                    value = value[0]
                values[name] = value
                break
    return values


def _dtype_of(value: Any) -> str:
    name = str(value).replace("torch.", "")
    return name


def probe_inputs(module: Any, cell_kwargs: dict[str, Any], params: list[str]) -> dict[str, Any] | None:
    """在 CPU 上调用一次 make_inputs，记录真实形状与字节数。"""
    import torch

    kwargs = {k: v for k, v in cell_kwargs.items() if k in params}
    if "device" in params:
        kwargs["device"] = "cpu"
    try:
        tensors = module.make_inputs(**kwargs)
    except Exception as error:  # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}"}
    if not isinstance(tensors, (tuple, list)):
        tensors = (tensors,)
    describe = []
    total = 0
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            nbytes = tensor.numel() * tensor.element_size()
            total += nbytes
            describe.append(
                {"shape": list(tensor.shape), "dtype": _dtype_of(tensor.dtype), "nbytes": nbytes}
            )
        else:
            describe.append({"type": type(tensor).__name__})
    return {"inputs": describe, "nbytes_in": total}


def flops_estimate(cell: dict[str, Any], knobs: frozenset[str]) -> int | None:
    if {"m", "n", "k"} <= knobs:
        m, n, k = (cell["kwargs"].get(x) for x in ("m", "n", "k"))
        batch = cell["kwargs"].get("batch", 1) or 1
        if None not in (m, n, k):
            return 2 * int(batch) * int(m) * int(n) * int(k)
    return None


# ---------------------------------------------------------------- build


def build(
    limit: int = 0,
    audit_path: str | None = None,
    probe: bool = True,
    progress: bool = True,
    start: int = 0,
) -> dict[str, Any]:
    ensure_syspath()
    import torch

    manifest_file = ntops_src() / "ntops_lab" / "operator_manifest.json"
    raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    records = [item for item in raw if item.get("status") == "done"]
    if start:
        records = records[start:]
    if limit:
        records = records[:limit]
    audit = load_audit(audit_path)

    cells: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    started = time.time()

    with _ImportStub():
        for index, record in enumerate(records, start=1):
            if progress and (index % 25 == 0 or index == len(records)):
                elapsed = time.time() - started
                print(
                    f"[manifest {index}/{len(records)}] {record['op']} cells={len(cells)} fail={len(failures)} "
                    f"elapsed={elapsed:.0f}s eta={elapsed / index * (len(records) - index):.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
            info = read_spec(record)
            knobs = _knobs(info.params)
            try:
                module = importlib.import_module(info.module)
            except Exception as error:  # noqa: BLE001
                failures.append({"op": record["op"], "stage": "import", "error": f"{type(error).__name__}: {error}"})
                continue
            recipe, priority = classify(record["op"], record["category"])
            audit_row = audit.get(record["op"], {})
            base_kwargs = {**required_values(info), **(MANUAL.get(record["op"], {}).get("make") or {})}
            for bucket, overrides in size_buckets(info.params):
                cell_kwargs = {k: v for k, v in {**base_kwargs, **overrides}.items() if k in info.params}
                if not cell_kwargs and bucket != "D":
                    continue
                cell = {
                    "id": f"{record['op']}@{bucket}",
                    "op": record["op"],
                    "category": record["category"],
                    "bucket": bucket,
                    "spec": info.module,
                    "params": sorted(info.params),
                    "kwargs": cell_kwargs,
                    "dtype": info.dtype_default,
                    "atol": info.atol,
                    "rtol": info.rtol,
                    "nbytes_in": None,
                    "flops_est": None,
                    "recipe": recipe,
                    "priority": priority,
                    "audit_verdict": audit_row.get("verdict", "not_captured"),
                    "manual": record["op"] if record["op"] in MANUAL else None,
                }
                if probe:
                    probed = probe_inputs(module, cell_kwargs, info.params)
                    if probed is None:
                        continue
                    if "error" in probed:
                        failures.append({"op": cell["id"], "stage": "make_inputs", "error": probed["error"]})
                        continue
                    cell.update(probed)
                    cell["flops_est"] = flops_estimate(cell, knobs)
                cells.append(cell)

    digest = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    manifest = {
        "schema": "ntbench-manifest/1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": {
            "ntops_lab": str(ntops_src()),
            "ninetoothed": str(ninetoothed_src()),
            "operator_manifest_sha256": digest,
            "torch": torch.__version__,
        },
        "stats": {
            "operators": len(records),
            "cells": len(cells),
            "buckets": {
                "S": sum(1 for c in cells if c["bucket"] == "S"),
                "M": sum(1 for c in cells if c["bucket"] == "M"),
                "L": sum(1 for c in cells if c["bucket"] == "L"),
                "D": sum(1 for c in cells if c["bucket"] == "D"),
            },
            "failures": len(failures),
            "elapsed_s": round(time.time() - started, 1),
        },
        "failures": failures,
        "cells": cells,
    }
    return manifest


def load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
