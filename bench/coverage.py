"""coverage：全语料静态覆盖审计（1124 个算子，含交付包里 56 个 lazy 未捕获的）。

与交付包 `audit_gate.py` 的差别：
- 用 **spec 的 make_inputs 驱动** `run()`，因此 conv / pool / attention / embedding 这些
  "make 藏在 run 里"的算子也能被捕获（交付包里它们被计为 lazy）；
- 逐个算子先把 kernel 模块从 `sys.modules` 摘掉，保证 `make` 重新执行（否则共享 helper 会漏捕获）；
- 产物仍走 `ninetoothed.compiler.lower(..., backend=...)`，判定复用 `quality.Report`。

用法：
    python -m bench.cli coverage --backend ascendc --out bench/results/coverage.json
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import manifest as manifest_mod


class _Stub:
    def __call__(self, *args: Any, **kwargs: Any) -> None:
        return None


def _kernel_module(record: dict[str, Any]) -> str:
    return "ntops_lab." + record["file"][:-3].replace("/", ".")


def merge(inputs: str, out: str) -> dict[str, Any]:
    """把分批跑出来的 coverage 合并成一份（后跑的覆盖先跑的）。"""
    rows: dict[str, dict[str, Any]] = {}
    for path in [item.strip() for item in inputs.split(",") if item.strip()]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for row in data.get("rows", []):
            rows[row["op"]] = row
    ordered = list(rows.values())
    verdicts = Counter(row["verdict"] for row in ordered)
    by_category: dict[str, Counter[str]] = {}
    for row in ordered:
        by_category.setdefault(row["category"], Counter())[row["verdict"]] += 1
    payload = {
        "schema": "ntbench-coverage/1",
        "backend": "ascendc",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "summary": {"operators": len(ordered), "verdicts": dict(verdicts), "failures": {}},
        "by_category": {key: dict(value) for key, value in by_category.items()},
        "rows": ordered,
    }
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"out": str(target), "summary": payload["summary"]}, ensure_ascii=False, indent=1))
    return payload


def run(
    backend: str = "ascendc",
    out: str = "bench/results/coverage.json",
    limit: int = 0,
    audit: str | None = None,
    ops: str = "",
) -> dict[str, Any]:
    manifest_mod.ensure_syspath()
    import torch

    import ninetoothed
    from ninetoothed.backends.emitters import quality
    from ninetoothed.compiler import lower

    raw = json.loads(
        (manifest_mod.ntops_src() / "ntops_lab" / "operator_manifest.json").read_text(encoding="utf-8")
    )
    records = [item for item in raw if item.get("status") == "done"]
    if ops:
        wanted = {item.strip() for item in ops.split(",") if item.strip()}
        records = [item for item in records if item["op"] in wanted]
    if limit:
        records = records[:limit]
    audit_rows = manifest_mod.load_audit(audit)

    captured: list[Any] = []
    real_make = ninetoothed.make

    def fake_make(arrangement, application, tensors, *args, **kwargs):
        captured.append((arrangement, application, tensors, kwargs.get("kernel_name")))
        return _Stub()

    ninetoothed.make = fake_make  # type: ignore[assignment]

    rows: list[dict[str, Any]] = []
    failures: Counter[str] = Counter()
    started = time.time()

    try:
        from .manifest import MANUAL, read_spec, spec_module

        for record in records:
            info = read_spec(record)
            recipe, priority = manifest_mod.classify(record["op"], record["category"])
            captured.clear()
            module_name = spec_module(record)
            # 连 spec 带整个 kernels 包一起清掉：包装型算子（inner/outer/upsample/var_mean…）
            # 的 make 在依赖模块里，只清自己会拿不到捕获。
            for name in list(sys.modules):
                if name == module_name or name.startswith("ntops_lab.kernels"):
                    sys.modules.pop(name, None)
            try:
                spec = importlib.import_module(module_name)
            except Exception as error:  # noqa: BLE001
                failures[f"import:{type(error).__name__}"] += 1
                rows.append({"op": record["op"], "category": record["category"], "verdict": "error",
                             "reason": f"import:{type(error).__name__}", "recipe": recipe, "priority": priority})
                continue

            if not captured:
                # make 藏在 run() 里：用 CPU 输入把 run 走一遍（kernel 是 stub，不会真跑）
                try:
                    kwargs = {k: v for k, v in (MANUAL.get(record["op"], {}).get("make") or {}).items()
                              if k in info.params}
                    if "device" in info.params:
                        kwargs["device"] = "cpu"
                    if "dtype" in info.params:
                        kwargs["dtype"] = getattr(torch, info.dtype_default)
                    items = spec.make_inputs(**kwargs)
                    if not isinstance(items, (tuple, list)):
                        items = (items,)
                    items = [item.clone() if isinstance(item, torch.Tensor) else item for item in items]
                    run_kwargs = manifest_mod.manual_run_kwargs(record["op"], items, "run")
                    run_kwargs.update(manifest_mod.run_extra_kwargs(spec, "cpu", getattr(torch, info.dtype_default)))
                    spec.run(*items, **run_kwargs)
                except Exception as error:  # noqa: BLE001
                    failures[f"drive:{type(error).__name__}"] += 1

            if not captured:
                failures["lazy"] += 1
                rows.append({"op": record["op"], "category": record["category"], "verdict": "not_captured",
                             "reason": "lazy", "recipe": recipe, "priority": priority})
                continue

            arrangement, application, tensors, _ = captured[-1]
            try:
                artifact = lower(arrangement, application, tensors, backend=backend, kernel_name="cov")
            except Exception as error:  # noqa: BLE001
                failures[f"lower:{type(error).__name__}"] += 1
                rows.append({"op": record["op"], "category": record["category"], "verdict": "lower_failed",
                             "reason": f"{type(error).__name__}", "recipe": recipe, "priority": priority})
                continue

            gate_errors = _gate(artifact)
            meta = (getattr(artifact, "metadata", None) or {}).get("ascendc_quality") or {}
            rows.append(
                {
                    "op": record["op"],
                    "category": record["category"],
                    "recipe": recipe,
                    "priority": priority,
                    "verdict": meta.get("verdict", "unknown"),
                    "reason": meta.get("reason", ""),
                    "metrics": meta.get("metrics", {}),
                    "audit_verdict": audit_rows.get(record["op"], {}).get("verdict", "not_captured"),
                    "gate_errors": gate_errors,
                }
            )
    finally:
        ninetoothed.make = real_make  # type: ignore[assignment]

    verdicts = Counter(row["verdict"] for row in rows)
    by_category: dict[str, Counter[str]] = {}
    for row in rows:
        by_category.setdefault(row["category"], Counter())[row["verdict"]] += 1
    payload = {
        "schema": "ntbench-coverage/1",
        "backend": backend,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "summary": {
            "operators": len(rows),
            "verdicts": dict(verdicts),
            "elapsed_s": round(time.time() - started, 1),
            "failures": dict(failures),
            "gate": {
                "ops_with_errors": sum(1 for row in rows if row.get("gate_errors")),
                "errors": sum(len(row.get("gate_errors") or []) for row in rows),
            },
        },
        "by_category": {key: dict(value) for key, value in by_category.items()},
        "rows": rows,
    }
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"out": str(path), "summary": payload["summary"]}, ensure_ascii=False, indent=1))
    return payload


def _gate(artifact: Any) -> list[str]:
    """对产物（全部源文件）跑编译前静态闸门，返回紧凑的 error 字符串列表。"""
    try:
        from ninetoothed.backends.emitters.ascendc_gate import check_source

        rows: list[str] = []
        for name, text in (getattr(artifact, "sources", None) or {}).items():
            for item in check_source(text):
                if item.severity == "error":
                    rows.append(f"{item.rule}:L{item.line}:{item.message}")
        return rows
    except Exception as error:  # noqa: BLE001
        return [f"gate_self_error:{type(error).__name__}:{error}"]
