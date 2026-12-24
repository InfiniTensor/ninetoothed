"""report：把各平台结果与 NVIDIA 基准 join，出绿黄红看板（md + csv + burndown）。

判定（与决策定稿 D-3 一致）：
- 绿：`t_nt ≤ t_torch(4090)`；
- 绿（打满）：`ratio ≥ 1/1.10` 且达该平台 roofline 的 95%（有 roofline 才判）；
- 黄：`1/2 ≤ ratio < 1`；
- 红：`ratio < 1/2`，或数值不过，或报错。
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PLATFORM_ORDER = [
    "ascend-910b2c",
    "hygon-bw1000",
    "iluvatar-bi-v150",
    "metax-c550",
    "cambricon-mlu590",
    "moore-threads-mtt-s5000",
    "nvidia-rtx4090",
]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_baseline(path: str | Path | None) -> dict[str, float]:
    if not path or not Path(path).is_file():
        return {}
    data = _load(Path(path))
    out: dict[str, float] = {}
    for record in data.get("records", []):
        value = record.get("t_torch_p50_us")
        if value:
            out[record["id"]] = float(value)
    return out


def load_roofline(path: str | Path | None) -> dict[str, Any]:
    if not path or not Path(path).is_file():
        return {}
    return _load(Path(path)).get("platform", {})


def verdict_of(ratio: float, passed: bool, status: str, efficiency: float | None) -> str:
    if status != "ok" or not passed:
        return "red"
    if ratio >= 1.0:
        return "green"
    if ratio >= 1.0 / 1.10 and efficiency is not None and efficiency >= 0.95:
        return "green-roofline"
    if ratio >= 0.5:
        return "yellow"
    return "red"


def build(
    results_dir: str | Path,
    baseline: str | Path | None,
    out_dir: str | Path,
    roofline: str | Path | None = None,
) -> dict[str, Any]:
    results = Path(results_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = load_baseline(baseline)

    rows: list[dict[str, Any]] = []
    per_platform: dict[str, dict[str, Any]] = {}
    candidates = sorted(results.glob("*/*.json")) + sorted(results.glob("*.json"))
    for path in candidates:
        data = _load(path)
        if "records" not in data:
            continue
        env = data.get("env", {})
        platform = env.get("platform") or path.parent.name
        peak = load_roofline(Path(path).parent / "roofline.json") or (load_roofline(roofline) if roofline else {})
        peak_gbps = float(peak.get("copy_gbps") or 0.0)
        counter: Counter[str] = Counter()
        for record in data.get("records", []):
            if record.get("status") not in {"ok", "mismatch"}:
                counter["error"] += 1
                rows.append(
                    {
                        "platform": platform,
                        "id": record["id"],
                        "op": record.get("op"),
                        "category": record.get("category"),
                        "bucket": record.get("bucket"),
                        "status": record.get("status"),
                        "verdict": "red",
                        "reason": record.get("error", "")[:120],
                    }
                )
                continue
            nt = record.get("t_nt_p50_us") or record.get("t_nt_latency_us")
            if not nt:
                counter["skipped"] += 1
                continue
            ref = base.get(record["id"]) or record.get("t_torch_p50_us")
            source = "L1" if record["id"] in base else "L0"
            efficiency = None
            nbytes = (record.get("nbytes_out") or 0)
            if nt and nbytes and peak_gbps:
                efficiency = (nbytes / 1e9) / (nt / 1e6) / peak_gbps
            ratio = (ref / nt) if (ref and nt) else float("nan")
            verdict = verdict_of(ratio, bool(record.get("passed", True)), record.get("status", "ok"), efficiency)
            counter[verdict] += 1
            rows.append(
                {
                    "platform": platform,
                    "id": record["id"],
                    "op": record.get("op"),
                    "category": record.get("category"),
                    "bucket": record.get("bucket"),
                    "recipe": record.get("recipe"),
                    "t_nt_us": nt,
                    "t_ref_us": ref,
                    "ref_source": source,
                    "ratio": round(ratio, 4) if ratio == ratio else None,
                    "efficiency": round(efficiency, 4) if efficiency else None,
                    "verdict": verdict,
                    "status": record.get("status"),
                    "passed": record.get("passed"),
                    "max_abs": record.get("max_abs"),
                }
            )
        total = sum(counter.values()) or 1
        green = counter["green"] + counter["green-roofline"]
        per_platform[platform] = {
            "cells": total,
            "green": green,
            "green_rate": round(green / total, 4),
            "yellow": counter["yellow"],
            "red": counter["red"],
            "red_error": counter["error"],
            "verdicts": dict(counter),
            "device": env.get("device_name"),
        }

    # csv
    fieldnames = [
        "platform", "id", "op", "category", "bucket", "recipe", "t_nt_us", "t_ref_us",
        "ref_source", "ratio", "efficiency", "verdict", "status", "passed", "max_abs", "reason",
    ]
    with (out / "verdicts.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # per-category
    by_category: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        by_category[str(row.get("category"))][row["verdict"]] += 1

    # burndown（同日覆盖，不重复追加）
    burndown = out / "burndown.csv"
    stamp = time.strftime("%Y-%m-%d")
    lines: list[str] = []
    if burndown.is_file():
        lines = [line for line in burndown.read_text(encoding="utf-8-sig").splitlines() if line.strip() and not line.startswith(stamp)]
    lines = ["date,platform,cells,green,yellow,red,green_rate"] + lines
    for platform, stats in per_platform.items():
        lines.append(
            f"{stamp},{platform},{stats['cells']},{stats['green']},{stats['yellow']},{stats['red']},{stats['green_rate']}"
        )
    burndown.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")

    payload = {"generated_at": stamp, "platforms": per_platform, "by_category": {k: dict(v) for k, v in by_category.items()}}
    (out / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    # markdown
    order = [p for p in PLATFORM_ORDER if p in per_platform] + [p for p in per_platform if p not in PLATFORM_ORDER]
    md = ["# ntbench 看板", "", f"生成日期：{stamp}；基准：`{Path(baseline).name if baseline else 'none'}`", ""]
    md += ["## 平台绿率", "", "| 平台 | 设备 | 测点 | 🟢 | 🟡 | 🔴 | 绿率 |", "|---|---|---:|---:|---:|---:|---:|"]
    for platform in order:
        stats = per_platform[platform]
        md.append(
            f"| {platform} | {stats['device'] or '-'} | {stats['cells']} | {stats['green']} | {stats['yellow']} | "
            f"{stats['red']} | {stats['green_rate']:.1%} |"
        )
    md += ["", "## 按算子类", "", "| 类别 | 🟢 | 🟡 | 🔴 | 绿率 |", "|---|---:|---:|---:|---:|"]
    for category, counter in sorted(by_category.items()):
        total = sum(counter.values()) or 1
        green = counter["green"] + counter["green-roofline"]
        md.append(f"| {category} | {green} | {counter['yellow']} | {counter['red'] + counter['error']} | {green / total:.1%} |")
    reds = [row for row in rows if row["verdict"] == "red" and row.get("ratio") is not None]
    reds.sort(key=lambda row: row["ratio"])
    md += ["", "## 最红 30 项", "", "| 平台 | 算子 | 类 | 档 | 九齿 µs | 基准 µs | 比值 |", "|---|---|---|---|---:|---:|---:|"]
    for row in reds[:30]:
        md.append(
            f"| {row['platform']} | {row['id']} | {row['category']} | {row['bucket']} | {row['t_nt_us']} | "
            f"{row['t_ref_us']} | {row['ratio']} |"
        )
    (out / "dashboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"dashboard": str(out / 'dashboard.md'), "platforms": per_platform}, ensure_ascii=False, indent=1))
    return payload
