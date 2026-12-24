"""rollup：从证据（journal/旧结果 JSON）生成**唯一一份**汇总表，供报告直接引用。

为什么有它（2026-12-12 之后连续两次被同一类问题绊倒）：
- 同一个数字在 5 份文档里出现过 5 个版本（175/114、689/728、300/2614）；
- 默认值在三份文档里写反（"四通道默认关闭" vs 代码默认开）；
- 每次汇总都临时写脚本，脚本不在仓库里，数字无法复核。

本模块只信输入文件，输出：

- ``summary.json``：机器读的完整结论（状态、失败分类、归因簇、性能）；
- ``report.md``：人读版（四节：状态总览 / 失败分类 / mismatch 归因 / 性能）；
- ``cells.csv``：每 cell 一行（含状态、max_abs、耗时、开关、失败类别）。

性能口径（默认**同时给出两套**，避免再被单一口径误导）：
- ``all``：全部 ok 且两侧都有 p50 的 cell；**包含** torch 走 CPU 兜底的 cell（会虚高）；
- ``clean``：剔除 ``torch_fallback``、``perf_flag=slow_fallback``、采样数 < 5 的 cell。

用法：

    python -m bench.rollup --results /data/ntbench/results-allon-v2 --out /tmp/rollup
    python -m bench.rollup --results DIR1 --results DIR2 --out /tmp/rollup
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from . import journal as journal_mod

OK = "ok"
MISMATCH = ("mismatch", "compiled_mismatch")

#: error 文本 → 类别。顺序敏感（507015 的那批也含 "synchronize" 字样）。
ERROR_RULES: tuple[tuple[str, str, str], ...] = (
    ("aicore_507015", r"507015", "设备侧 AICore 异常（随机数/算子触发，后续常连坐）"),
    ("device_sync_timeout", r"npuSynchronizeDevice|AclrtSynchronizeDeviceWithTimeout", "设备同步超时（崩溃后大量连坐的共同签名）"),
    ("ascendc_compile", r"AscendC compiler failed", "AscendC 编译失败"),
    ("ascendc_inner", r"The Inner error is reported|bisheng", "编译器内部错误"),
    ("torch_env", r"Torch not compiled with CUDA|not implemented for|NPU function error", "环境/库能力缺失（不是编译器问题）"),
    ("value_error", r"^ValueError", "语料/接口 ValueError"),
    ("assertion", r"^AssertionError", "断言失败"),
    ("oom", r"out of memory|OutOfMemory", "显存不足"),
)


def classify_error(text: str) -> tuple[str, str]:
    for name, pattern, label in ERROR_RULES:
        if re.search(pattern, text or "", re.I):
            return name, label
    return "other", "其它"


def cluster_of(ident: str, category: str) -> tuple[str, str]:
    """把 mismatch 归到"一个原因簇"；返回 (簇名, 说明)。"""
    low = ident.lower()
    if "hardshrink" in low:
        return "hardshrink边界", "max_abs≈阈值(0.500–0.501)：|x|=λ 的跳变对前序数值差极敏感（阈值翻转）；12-15 渲染当前包为标量严格比较"
    if "gelu" in low or "tanh" in low:
        return "gelu/tanh近似", "量级 1e-5–1e-3：近似公式误差，先查 ROWNORM_ERF / 融合激活的近似"
    if category == "reduction" and "width" in low:
        return "归约宽度@S", "误差与元素同量级：尾块/宽度路径算错，不是精度问题"
    if low.startswith("pad"):
        return "pad边界", "多个 pad cell 同一误差值：边界常量/方向"
    return "单点", "逐个归因"


def _fnum(record: dict[str, Any], key: str) -> float:
    try:
        return float(record.get(key))
    except (TypeError, ValueError):
        return 0.0


def _samples(record: dict[str, Any], key: str) -> int:
    value = record.get(key)
    if isinstance(value, list):
        return len(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _perf_stats(pairs: list[tuple[float, str]]) -> dict[str, Any]:
    if not pairs:
        return {"n": 0}
    pairs = sorted(pairs)
    ratios = [ratio for ratio, _ in pairs]
    geomean = math.exp(sum(math.log(max(ratio, 1e-12)) for ratio in ratios) / len(ratios))
    ordered = sorted(ratios)
    return {
        "n": len(ratios),
        "geomean": round(geomean, 4),
        "median": round(ordered[len(ordered) // 2], 4),
        "win_ge_1": sum(1 for ratio in ratios if ratio >= 1.0),
        "ge_1_1": sum(1 for ratio in ratios if ratio >= 1.1),
        "ge_2": sum(1 for ratio in ratios if ratio >= 2.0),
        "worst": [(round(ratio, 4), ident) for ratio, ident in pairs[:5]],
        "best": [(round(ratio, 4), ident) for ratio, ident in pairs[-5:]],
    }


def analyze(
    ids: list[str],
    records: dict[str, dict[str, Any]],
    headers: Iterable[dict[str, Any]] = (),
    *,
    cards: int = 4,
) -> dict[str, Any]:
    """纯函数：从 id 列表和记录算出全部结论（selftest 直接测它）。"""
    index = {ident: pos for pos, ident in enumerate(ids)}
    status: Counter[str] = Counter()
    per_bucket: dict[str, Counter[str]] = defaultdict(Counter)
    per_card: dict[str, Counter[str]] = defaultdict(Counter)
    error_groups: Counter[str] = Counter()
    error_examples: dict[str, str] = {}
    mismatch_clusters: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    perf_all: list[tuple[float, str]] = []
    perf_clean: list[tuple[float, str]] = []
    perf_bucket: dict[str, list[tuple[float, str]]] = defaultdict(list)
    fallback_ids: list[str] = []
    slow_ids: list[str] = []

    for ident in ids:
        record = records.get(ident)
        if record is None:
            status["missing"] += 1
            missing.append(ident)
            bucket = ident.split("@")[-1] if "@" in ident else "-"
            per_bucket[bucket]["missing"] += 1
            continue
        state = str(record.get("status") or "unknown")
        status[state] += 1
        bucket = str(record.get("bucket") or (ident.split("@")[-1] if "@" in ident else "-"))
        per_bucket[bucket][state] += 1
        per_card[f"card{index[ident] % cards}"][state] += 1
        if state == "error":
            name, _ = classify_error(str(record.get("error") or ""))
            error_groups[name] += 1
            error_examples.setdefault(name, str(record.get("error") or "")[:160])
        if state in MISMATCH:
            name, label = cluster_of(ident, str(record.get("category") or ""))
            entry = mismatch_clusters.setdefault(
                name, {"count": 0, "cells": [], "max_abs_max": 0.0, "max_abs_min": 0.0, "label": label}
            )
            entry["count"] += 1
            entry["cells"].append(ident)
            value = _fnum(record, "max_abs")
            entry["max_abs_max"] = max(entry["max_abs_max"], value)
            entry["max_abs_min"] = value if entry["count"] == 1 else min(entry["max_abs_min"], value)
        if state == OK:
            nt = _fnum(record, "t_nt_p50_us")
            reference = _fnum(record, "t_torch_p50_us")
            if nt > 0 and reference > 0:
                ratio = reference / nt
                perf_all.append((ratio, ident))
                perf_bucket[bucket].append((ratio, ident))
                clean = (
                    not record.get("torch_fallback")
                    and not record.get("perf_flag")
                    and min(_samples(record, "t_nt_samples"), _samples(record, "t_torch_samples")) >= 5
                )
                if clean:
                    perf_clean.append((ratio, ident))
            if record.get("torch_fallback"):
                fallback_ids.append(ident)
            if record.get("perf_flag"):
                slow_ids.append(ident)

    clusters = {name: entry for name, entry in sorted(
        mismatch_clusters.items(), key=lambda kv: -kv[1]["count"])}
    profiles = Counter(str(header.get("profile") or "?") for header in headers)
    src_hashes = sorted({str(header.get("src_hash")) for header in headers if header.get("src_hash")})
    return {
        "total": len(ids),
        "status": dict(status),
        "per_card": {key: dict(value) for key, value in sorted(per_card.items())},
        "per_bucket": {key: dict(value) for key, value in sorted(per_bucket.items())},
        "errors": dict(error_groups),
        "error_examples": error_examples,
        "mismatch_clusters": clusters,
        "mismatch_cells": [ident for entry in clusters.values() for ident in entry["cells"]],
        "missing": len(missing),
        "missing_families": Counter(ident.split("@")[0] for ident in missing).most_common(20),
        "perf_all": _perf_stats(perf_all),
        "perf_clean": _perf_stats(perf_clean),
        "perf_by_bucket": {bucket: _perf_stats(pairs) for bucket, pairs in sorted(perf_bucket.items())},
        "torch_fallback": len(fallback_ids),
        "slow_fallback": len(slow_ids),
        "provenance": {"runs": len(list(headers)), "profiles": dict(profiles), "src_hashes": src_hashes},
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    add("# 九齿真机汇总（由 bench.rollup 生成；每个数字可回指 cells.csv）")
    add("")
    status = summary["status"]
    add("## 1 状态总览")
    add("")
    add("| 结果 | 数量 | 说明 |")
    add("|---|---:|---|")
    labels = {"ok": "数值通过", "mismatch": "跑通但数值不符", "error": "异常",
              "compiled": "只编译通过", "compiled_mismatch": "只编译且数值不符", "missing": "没有记录"}
    for key in ("ok", "mismatch", "compiled", "compiled_mismatch", "error", "missing"):
        if status.get(key):
            add(f"| {key} | {status[key]} | {labels[key]} |")
    add(f"| **合计** | **{summary['total']}** | |")
    add("")
    if summary["per_card"]:
        add("| 卡 | ok | mismatch | error | 未跑 |")
        add("|---|---:|---:|---:|---:|")
        for card, counter in summary["per_card"].items():
            add(f"| {card} | {counter.get('ok', 0)} | {counter.get('mismatch', 0)} | "
                f"{counter.get('error', 0)} | {counter.get('missing', 0)} |")
        add("")
    if summary["per_bucket"]:
        add("| 档 | ok | mismatch | error | 未跑 |")
        add("|---|---:|---:|---:|---:|")
        for bucket, counter in summary["per_bucket"].items():
            add(f"| {bucket} | {counter.get('ok', 0)} | {counter.get('mismatch', 0)} | "
                f"{counter.get('error', 0)} | {counter.get('missing', 0)} |")
        add("")
    add("## 2 失败分类（error 按签名归并，不是按 cell 计数）")
    add("")
    add("| 类别 | 数量 | 含义 |")
    add("|---|---:|---|")
    known = {name: label for name, _, label in ERROR_RULES}
    known["other"] = "其它"
    for name, count in sorted(summary["errors"].items(), key=lambda kv: -kv[1]):
        add(f"| {name} | {count} | {known.get(name, '')} |")
    if summary["error_examples"]:
        add("")
        add("典型原文：")
        for name, text in summary["error_examples"].items():
            add(f"- `{name}`: `{text}`")
    add("")
    add("## 3 mismatch 归因簇")
    add("")
    if not summary["mismatch_clusters"]:
        add("（无）")
    else:
        add("| 簇 | cell 数 | max_abs 范围 | 下一步 |")
        add("|---|---:|---|---|")
        for name, entry in summary["mismatch_clusters"].items():
            add(f"| {name} | {entry['count']} | {entry['max_abs_min']:.3e} – {entry['max_abs_max']:.3e} | "
                f"{entry['label']} |")
        add("")
        for name, entry in summary["mismatch_clusters"].items():
            add(f"- **{name}**：`{', '.join(entry['cells'][:12])}`"
                + (" …" if len(entry["cells"]) > 12 else ""))
    add("")
    add("## 4 性能（仅 ok；两套口径并列）")
    add("")
    for label, key in (("all（全部 ok）", "perf_all"), ("clean（剔除 CPU 兜底/慢回退/采样<5）", "perf_clean")):
        stats = summary[key]
        add(f"### {label}")
        add("")
        if not stats.get("n"):
            add("（无样本）")
            continue
        add(f"- n={stats['n']}，geomean={stats['geomean']}×，median={stats['median']}×，"
            f"≥1×：{stats['win_ge_1']}，≥1.1×：{stats['ge_1_1']}，≥2×：{stats['ge_2']}")
        add(f"- worst：{stats['worst']}")
        add(f"- best：{stats['best']}")
        add("")
    add(f"torch 走 CPU 兜底（不计成绩）的 ok cell：{summary['torch_fallback']} 个；"
        f"slow_fallback：{summary['slow_fallback']} 个")
    add("")
    prov = summary["provenance"]
    add("## 5 证据来源")
    add("")
    add(f"- runs={prov['runs']}，profiles={prov['profiles']}，src_hash={prov['src_hashes']}")
    return "\n".join(lines) + "\n"


def write_csv(path: Path, ids: list[str], records: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["id", "status", "passed", "max_abs", "t_nt_p50_us", "t_torch_p50_us", "speedup",
               "t_nt_samples", "torch_fallback", "perf_flag", "compile_us", "category", "bucket"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for ident in ids:
            record = records.get(ident)
            if record is None:
                writer.writerow([ident, "missing", "", "", "", "", "", "", "", "", "", "", ""])
                continue
            nt = _fnum(record, "t_nt_p50_us")
            reference = _fnum(record, "t_torch_p50_us")
            writer.writerow([
                ident,
                record.get("status"),
                record.get("passed"),
                record.get("max_abs"),
                record.get("t_nt_p50_us") or "",
                record.get("t_torch_p50_us") or "",
                round(reference / nt, 4) if nt > 0 and reference > 0 else "",
                _samples(record, "t_nt_samples"),
                record.get("torch_fallback", False),
                record.get("perf_flag", ""),
                record.get("compile_us", ""),
                record.get("category", ""),
                record.get("bucket", ""),
            ])


def build(results: Iterable[str], out: str | Path, *, manifest: str | Path, cards: int = 4) -> dict[str, Any]:
    data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    ids = [cell["id"] for cell in data.get("cells") or [] if isinstance(cell, dict) and cell.get("id")]
    files = journal_mod.find(results)
    headers, records = journal_mod.load(files)
    summary = analyze(ids, records, headers, cards=cards)
    summary["generated_at"] = __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z")
    summary["files"] = [str(item) for item in files]
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    journal_mod.write_json(target / "summary.json", summary)
    (target / "report.md").write_text(render_markdown(summary), encoding="utf-8")
    write_csv(target / "cells.csv", ids, records)
    # 给下一轮 driver 直接用的工单：未跑 / 需重试 / 需归因（default 复跑）
    missing = [ident for ident in ids if ident not in records]
    retry = [ident for ident in ids if ident in records and str(records[ident].get("status") or "") == "error"]
    mismatches = summary["mismatch_cells"]
    (target / "missing_ids.txt").write_text("\n".join(missing), encoding="utf-8")
    (target / "retry_ids.txt").write_text("\n".join(missing + retry), encoding="utf-8")
    (target / "mismatch_ids.txt").write_text("\n".join(mismatches), encoding="utf-8")
    print(render_markdown(summary))
    print(f"wrote {target}/summary.json, report.md, cells.csv")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把 journal/旧结果 JSON 汇总成唯一一份报告表")
    parser.add_argument("--results", action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--cards", type=int, default=4)
    args = parser.parse_args(argv)
    manifest = args.manifest
    if not manifest:
        candidate = Path(__file__).resolve().parent / "manifest.json"
        manifest = str(candidate)
    build(args.results, args.out, manifest=manifest, cards=args.cards)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
