"""analyze：把一份基线 JSON 变成「对标靶表」——谁慢、慢在哪、该上哪条配方。

用法：
    python -m bench.cli analyze-baseline \
        --baseline _inbox/4090-baseline-2026-12-10.json \
        --manifest bench/manifest.json \
        --roofline _inbox/4090-roofline-2026-12-10.json \
        --out results/report

产出：
- `baseline-analysis.md`：分类/分档统计、最慢 N 项、4 类瓶颈归因、预算分配建议
- `baseline-targets.csv`：2984 行，逐测点的 torch 时长、物理下限、效率、瓶颈类型
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

LAUNCH_US = 10.0


def _load(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _peak(roofline: str | Path | None) -> dict[str, float]:
    if not roofline or not Path(roofline).is_file():
        return {}
    data = _load(roofline)
    platform = data.get("platform", data)
    return {key: float(value) for key, value in platform.items() if isinstance(value, (int, float))}


def classify(t_us: float, bound_us: float, mem_us: float, cmp_us: float, floor_us: float = LAUNCH_US) -> str:
    """floor_us = 该平台实测的"单次 dispatch 地板"（用 D 档中位数估计）。

    判据顺序很重要：小算子的实测时间由 dispatch 主导（bound 远小于实测），
    这类必须归为 launch-bound，否则会被误算成"访存还有差距"。
    """
    if bound_us <= 0:
        return "unknown"
    if t_us <= max(LAUNCH_US, 1.4 * floor_us) and bound_us < 0.25 * t_us:
        return "launch-bound"
    if t_us <= bound_us * 1.25:
        return "roofline"
    if mem_us >= cmp_us:
        return "mem-bound-gap"
    return "compute-bound-gap"


def analyze(
    baseline: str,
    manifest: str,
    roofline: str | None = None,
    out: str = "results/report",
    top: int = 40,
) -> dict[str, Any]:
    base = _load(baseline)
    cells = {cell["id"]: cell for cell in _load(manifest)["cells"]}
    peak = _peak(roofline)
    copy_gbps = peak.get("copy_gbps") or 0.0
    fp32_tflops = peak.get("fp32_tflops") or 0.0

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for record in base.get("records", []):
        cell = cells.get(record["id"], {})
        t_us = record.get("t_torch_p50_us")
        if not t_us:
            errors.append(record)
            continue
        nbytes_in = cell.get("nbytes_in") or 0
        nbytes = nbytes_in * 2  # 读 + 写（保守估计）
        flops = cell.get("flops_est") or max(nbytes_in / 4.0, 1.0)
        mem_us = (nbytes / (copy_gbps * 1e9) * 1e6) if copy_gbps else 0.0
        cmp_us = (flops / (fp32_tflops * 1e12) * 1e6) if fp32_tflops else 0.0
        bound_us = max(mem_us, cmp_us)
        rows.append(
            {
                "id": record["id"],
                "op": record.get("op") or cell.get("op"),
                "category": cell.get("category"),
                "bucket": cell.get("bucket"),
                "recipe": cell.get("recipe"),
                "priority": cell.get("priority"),
                "t_torch_us": round(float(t_us), 3),
                "bytes": nbytes,
                "flops": int(flops),
                "mem_lower_us": round(mem_us, 3),
                "compute_lower_us": round(cmp_us, 3),
                "bound_us": round(bound_us, 3),
                "efficiency": round(bound_us / float(t_us), 4) if bound_us else None,
                "kind": None,
                "_bound": bound_us, "_mem": mem_us, "_cmp": cmp_us,
            }
        )

    import statistics as _st

    defaults = [row["t_torch_us"] for row in rows if row.get("bucket") == "D"]
    floor_us = _st.median(defaults) if defaults else LAUNCH_US
    for row in rows:
        row["kind"] = classify(row["t_torch_us"], row["_bound"], row["_mem"], row["_cmp"], floor_us)
        row.pop("_bound", None); row.pop("_mem", None); row.pop("_cmp", None)

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id", "op", "category", "bucket", "recipe", "priority", "t_torch_us",
        "bytes", "flops", "mem_lower_us", "compute_lower_us", "bound_us", "efficiency", "kind",
    ]
    with (out_dir / "baseline-targets.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[str(row["category"])].append(row)
        by_bucket[str(row["bucket"])].append(row)

    kinds = Counter(row["kind"] for row in rows)
    md = ["# 4090 基线分析（对标靶表）", ""]
    env = base.get("env", {})
    md += [
        f"- 平台：`{env.get('platform')}` / {env.get('device_name')}",
        f"- torch：{env.get('torch')}；测点：**{len(rows)}**；失败：**{len(errors)}**",
        f"- roofline：copy **{copy_gbps:.0f} GB/s**、fp32 **{fp32_tflops:.1f} TFLOPS**"
        + ("（缺 roofline，效率列不可用）" if not copy_gbps else "（实测，非 spec）"),
        "",
        "> 物理下限 = max(读写字节 / copy带宽, 计算量 / fp32峰值)。**效率 = 下限 / 实测**，越接近 1 说明 torch 已打满。",
        "",
    ]

    md += ["## 1 按算子类", "", "| 类 | 测点 | p50 µs | p90 µs | 中位效率 | 启动受限 | 访存差 | 算力差 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for category in sorted(by_category, key=lambda key: -len(by_category[key])):
        items = by_category[category]
        times = [item["t_torch_us"] for item in items]
        effs = [item["efficiency"] for item in items if item["efficiency"]]
        kinds_c = Counter(item["kind"] for item in items)
        md.append(
            f"| {category} | {len(items)} | {statistics.median(times):.2f} | "
            f"{sorted(times)[int(0.9 * len(times))]:.2f} | "
            f"{statistics.median(effs):.2%} | {kinds_c['launch-bound']} | "
            f"{kinds_c['mem-bound-gap']} | {kinds_c['compute-bound-gap']} |"
            if effs
            else f"| {category} | {len(items)} | {statistics.median(times):.2f} | - | - | {kinds_c['launch-bound']} | 0 | 0 |"
        )

    md += ["", "## 2 按尺寸档", "", "| 档 | 测点 | p50 µs | 中位效率 | 启动受限占比 |", "|---|---:|---:|---:|---:|"]
    for bucket in ("S", "M", "L", "D"):
        items = by_bucket.get(bucket)
        if not items:
            continue
        times = [item["t_torch_us"] for item in items]
        effs = [item["efficiency"] for item in items if item["efficiency"]]
        launch = sum(1 for item in items if item["kind"] == "launch-bound")
        md.append(
            f"| {bucket} | {len(items)} | {statistics.median(times):.2f} | "
            f"{(statistics.median(effs) if effs else 0):.2%} | {launch / len(items):.1%} |"
        )

    md += ["", "## 2.5 档位 × 瓶颈（预算分配的直接依据）", "",
           "| 档 | 测点 | 启动受限 | 访存差 | 算力差 | 已打满 |", "|---|---:|---:|---:|---:|---:|"]
    for bucket in ("S", "M", "L", "D"):
        items = by_bucket.get(bucket)
        if not items:
            continue
        kc = Counter(item["kind"] for item in items)
        md.append(f"| {bucket} | {len(items)} | {kc['launch-bound']} | {kc['mem-bound-gap']} | "
                  f"{kc['compute-bound-gap']} | {kc['roofline']} |")

    md += ["", "## 3 瓶颈分布（决定预算怎么分）", "", "| 类型 | 数量 | 占比 | 对应手段 |", "|---|---:|---:|---|"]
    mapping = {
        "launch-bound": "宿主/启动路径（fastlaunch、参数扁平化、AOT 直出）",
        "mem-bound-gap": "向量化 + 融合（把读写字节压下去，recipe v3）",
        "compute-bound-gap": "cube / 向量指令（GEMM epilogue、conv im2col）",
        "roofline": "torch 已打满 → 我们只能靠融合或 roofline 申报",
        "unknown": "缺字节/算力估计",
    }
    for kind, count in kinds.most_common():
        md.append(f"| {kind} | {count} | {count / len(rows):.1%} | {mapping.get(kind, '')} |")

    slow = sorted(rows, key=lambda row: row["t_torch_us"], reverse=True)[:top]
    md += ["", f"## 4 最慢 {top} 项（我们的靶子）", "",
           "| # | 测点 | 类 | 档 | torch µs | 物理下限 µs | 效率 | 瓶颈 |", "|---:|---|---|---|---:|---:|---:|---|"]
    for index, row in enumerate(slow, start=1):
        md.append(
            f"| {index} | {row['id']} | {row['category']} | {row['bucket']} | {row['t_torch_us']:.1f} | "
            f"{row['bound_us']:.1f} | {(row['efficiency'] or 0):.2%} | {row['kind']} |"
        )

    if errors:
        md += ["", "## 5 失败测点", "", "| 测点 | 状态 | 原因 |", "|---|---|---|"]
        for record in errors:
            md.append(f"| {record.get('id')} | {record.get('status')} | {str(record.get('error'))[:160]} |")

    md += [
        "",
        "## 6 结论与预算分配",
        "",
        f"- **dispatch 地板** 实测约 **{floor_us:.1f} µs**（D 档中位数）——比这个数小的算子，时间全花在框架调用上；",
        f"- **启动受限** {kinds['launch-bound']} 项（≤{max(LAUNCH_US, 1.4 * floor_us):.0f} µs 且物理下限不足实测的 1/4）：这类不靠改内核，靠宿主路径，"
        "目标是压到与 torch 同级（4090 上 torch 本身约 3–5 µs）；",
        f"- **访存差** {kinds['mem-bound-gap']} 项：torch 离带宽上限还有距离 → 我们向量化后有机会反超；",
        f"- **算力差** {kinds['compute-bound-gap']} 项：靠 cube/融合，硬碰硬只能到 roofline；",
        f"- **已打满** {kinds['roofline']} 项：这些是\"不可赢\"候选，到时走 roofline 申报，别浪费机时。",
    ]
    (out_dir / "baseline-analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_dir / 'baseline-analysis.md'), "rows": len(rows), "errors": len(errors),
                      "kinds": dict(kinds)}, ensure_ascii=False, indent=1))
    return {"rows": rows, "errors": errors, "kinds": dict(kinds)}
