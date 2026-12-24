"""coverage_cells：对 manifest 的 2984 个 cell 逐个离线渲染，过编译前闸门。

为什么有它：算子级 coverage（1124 算子）只渲染每个算子的一种 dtype/shape；真机窗口跑的是 2984 个
 **cell**（dtype × 形状不同会走不同模板）。本脚本把与真机相同的 cell 清单逐个 lower 一遍，
只做静态闸门（`emitters/ascendc_gate.py`）检查，不连设备、不跑内核。

用法（在 ntpack/ 下）：

    NINETOOTHED_REPO=<ntpack> NTOPS_REPO=<ntops.lab>
    python -m bench.coverage_cells --profile default --limit 20 --out /tmp/cells20.json
    python -m bench.coverage_cells --profile default --out ... --resume
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import manifest as manifest_mod


class _Stub:
    def __call__(self, *args: Any, **kwargs: Any) -> None:
        return None


def run(out: str, *, profile: str = "default", limit: int = 0, resume: bool = False,
        manifest: str | None = None, only: str = "") -> dict[str, Any]:
    from .profiles import apply

    apply(profile)
    manifest_mod.ensure_syspath()
    import torch

    import ninetoothed
    from ninetoothed.backends.emitters.ascendc_gate import check_source
    from ninetoothed.compiler import lower

    manifest_path = Path(manifest) if manifest else (Path(__file__).resolve().parent / "manifest.json")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    cells = data.get("cells") or []
    if only:
        wanted = {item.strip() for item in only.split(",") if item.strip()}
        cells = [cell for cell in cells if cell["id"] in wanted or cell["op"] in wanted]
    if limit:
        cells = cells[:limit]

    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    done: dict[str, dict[str, Any]] = {}
    if resume and target.is_file():
        try:
            previous = json.loads(target.read_text(encoding="utf-8"))
            rows = list(previous.get("rows") or [])
            done = {row["id"]: row for row in rows if row.get("id")}
        except Exception:  # noqa: BLE001
            rows, done = [], {}
    remaining = [cell for cell in cells if cell["id"] not in done]

    captured: list[tuple] = []
    real_make = ninetoothed.make

    def fake_make(arrangement, application, tensors, *args, **kwargs):
        captured.append((arrangement, application, tensors, kwargs.get("kernel_name")))
        return _Stub()

    ninetoothed.make = fake_make
    started = time.time()
    counts: Counter[str] = Counter()
    for row in rows:
        counts[str(row.get("status") or "unknown")] += 1
    try:
        for index, cell in enumerate(remaining, start=1):
            ident = cell["id"]
            module_name = cell["spec"]
            for name in list(sys.modules):
                if name == module_name or name.startswith("ntops_lab.kernels") or name.startswith("ntops_lab.testing.specs"):
                    sys.modules.pop(name, None)
            captured.clear()
            row: dict[str, Any] = {"id": ident, "op": cell.get("op"), "bucket": cell.get("bucket")}
            try:
                spec = importlib.import_module(module_name)
                dtype = getattr(torch, str(cell.get("dtype") or "float32"))
                params = tuple(cell.get("params") or [])
                kwargs = {k: v for k, v in (cell.get("kwargs") or {}).items() if k in params}
                if "device" in params:
                    kwargs["device"] = "cpu"
                if "dtype" in params:
                    kwargs["dtype"] = dtype
                items = spec.make_inputs(**kwargs)
                if not isinstance(items, (tuple, list)):
                    items = (items,)
                items = [item.clone() if isinstance(item, torch.Tensor) else item for item in items]
                run_kwargs = manifest_mod.manual_run_kwargs(cell.get("manual"), items, "run")
                run_kwargs.update(manifest_mod.run_extra_kwargs(spec, "cpu", dtype))
                spec.run(*items, **run_kwargs)
                if not captured:
                    row["status"] = "not_captured"
                    counts["not_captured"] += 1
                    rows.append(row)
                    continue
                arrangement, application, tensors, _ = captured[-1]
                artifact = lower(arrangement, application, tensors, backend="ascendc", kernel_name="cellgate")
                errors: list[str] = []
                for source_name, text in (getattr(artifact, "sources", None) or {}).items():
                    for finding in check_source(text):
                        if finding.severity == "error":
                            errors.append(f"{source_name}:{finding.rule}:L{finding.line}:{finding.message}")
                row["status"] = "ok" if not errors else "gate_error"
                row["gate_errors"] = errors
                counts["ok" if not errors else "gate_error"] += 1
            except Exception as error:  # noqa: BLE001
                row["status"] = "render_failed"
                row["error"] = f"{type(error).__name__}: {str(error)[:300]}"
                counts["render_failed"] += 1
            rows.append(row)
            if index % 50 == 0:
                payload = {
                    "schema": "ntbench-coverage-cells/1",
                    "profile": profile,
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "cells": len(cells),
                    "summary": {"processed": len(rows), "counts": dict(counts),
                                "elapsed_s": round(time.time() - started, 1)},
                    "rows": rows,
                }
                target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                print(f"[cells] {len(rows)}/{len(cells)} {dict(counts)} elapsed={time.time() - started:.0f}s", flush=True)
    finally:
        ninetoothed.make = real_make

    summary = {
        "processed": len(rows),
        "cells": len(cells),
        "counts": dict(counts),
        "elapsed_s": round(time.time() - started, 1),
    }
    payload = {
        "schema": "ntbench-coverage-cells/1",
        "profile": profile,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "cells": len(cells),
        "summary": summary,
        "rows": rows,
    }
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(target), "summary": summary}, ensure_ascii=False))
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="cell-level 离线渲染 + 编译前闸门审计")
    parser.add_argument("--profile", default="default")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", default="")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    run(args.out, profile=args.profile, limit=args.limit, resume=args.resume,
        manifest=args.manifest or None, only=args.only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
