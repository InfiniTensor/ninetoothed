"""审计：把 1124 个算子 × 各后端产物过一遍冗余检测，出一份可排序的账。

用法：
    python -m bench.audit --out results/audit --targets triton,ascendc,bangc [--limit N] [--ops a,b]

为什么能在没有加速卡的机器上跑：
    `ninetoothed.compiler.driver.lower()` 只做 SSA 变换与源码生成，不初始化任何
    后端 runtime、不调用厂商编译器（见其 docstring：*without initializing a backend
    runtime*）。所以 Windows + CPU 就能拿到 triton / CUDA / AscendC / BangC / TileLang
    的真实产物文本。冗余是**源码级**事实，不需要真机才能看清。

产出：
    results/audit/redundancy.json   全量明细（含每条规则的命中样本）
    results/audit/redundancy.csv    一行一个 (算子, 后端)，可直接排序
    results/audit/summary.txt       人读汇总
    results/audit/parts/<op>.json  每个算子算完立刻落盘的增量件

增量与续跑（2026-12-10 加）：
    长跑会被外部杀掉（实测两次分别死在 681/1124、193/1124，且死在写结果之前）。
    现在每个算子算完就落一份 ``parts``，进程被杀也不丢进度；重跑**同一条命令**即
    自动跳过已完成的算子续跑。``--limit`` 的语义因此是"本次最多跑多少个**待办**算子"，
    用来分片执行；要彻底重来加 ``--fresh``。
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

if __package__ in {None, ""}:  # 允许 `python bench/audit.py`
    sys.path.insert(0, str(HERE.parent))
    __package__ = "bench"

from bench import redundancy  # noqa: E402
from bench.manifest import ensure_syspath, ntops_src  # noqa: E402

#: 后端 → 平台。平台决定 meta 参数与栅格，后端决定产物语言。
TARGETS: dict[str, str] = {
    "triton": "nvidia-a100",
    "cuda": "nvidia-a100",
    "ascendc": "ascend-910b2c",
    "bangc": "cambricon-mlu590",
    "tilelang": "nvidia-a100",
}


# ---------------------------------------------------------------- corpus


def corpus() -> list[dict[str, str]]:
    path = ntops_src() / "ntops_lab" / "operator_manifest.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    items = []

    for record in records:
        if record.get("status") != "done":
            continue

        relative = Path(record["file"]).with_suffix("")
        module = "ntops_lab." + ".".join(relative.parts)
        items.append({"op": record["op"], "module": module, "category": record.get("category", "")})

    return items


# ---------------------------------------------------------------- capture


class _Capture:
    """导入算子模块时截获 `ninetoothed.make(...)` 的实参：拿到 arrangement/application/tensors。"""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple, dict]] = []
        self._original = None

    def __enter__(self) -> "_Capture":
        import ninetoothed

        self._original = ninetoothed.make

        def fake(*args, **kwargs):
            self.calls.append((args, kwargs))
            return lambda *a, **k: None

        ninetoothed.make = fake  # type: ignore[assignment]

        return self

    def __exit__(self, *exc: Any) -> None:
        import ninetoothed

        if self._original is not None:
            ninetoothed.make = self._original


# ---------------------------------------------------------------- baseline join


def manifest_cells(path: Path) -> dict[str, dict[str, Any]]:
    """op → 一个代表性 cell。

    默认取 **S** 档：惰性建核的算子要靠 `run()` 触发 `make`，M/L 档在 CPU 上会真的
    把算子算一遍（flash attention 之类的 M 档能跑几分钟），S 档只求"形状够，跑得快"。
    """
    if not path.is_file():
        return {}

    payload = json.loads(path.read_text(encoding="utf-8"))
    wanted = {"S": 0, "D": 1, "M": 2, "L": 3}
    chosen: dict[str, dict[str, Any]] = {}

    for cell in payload.get("cells", []):
        op = cell.get("op")
        rank = wanted.get(cell.get("bucket"), 9)

        if op is None:
            continue

        if op not in chosen or rank < wanted.get(chosen[op].get("bucket"), 9):
            chosen[op] = cell

    return chosen


def lazy_capture(cell: dict[str, Any], module_name: str) -> tuple[list[tuple[tuple, dict]], str]:
    """惰性建核的算子：用 CPU 张量跑一次 `run()`，让 `make` 在运行时被调用。

    这类算子把 `ninetoothed.make` 藏在 `@functools.cache` 工厂里（按 shape/axis 缓存），
    导入期不会触发——reduction 167 个、fused/general 105 个都属此类。
    """
    if not cell:
        return [], "无 manifest cell"

    try:
        spec = importlib.import_module(cell["spec"])
    except Exception as error:  # noqa: BLE001
        return [], f"spec 导入失败 {type(error).__name__}: {error}"

    params = set(getattr(spec.make_inputs, "__code__").co_varnames[: getattr(spec.make_inputs, "__code__").co_argcount])

    kwargs = {key: value for key, value in (cell.get("kwargs") or {}).items() if key in params}

    if "device" in params:
        kwargs["device"] = "cpu"

    try:
        tensors = spec.make_inputs(**kwargs)
    except Exception as error:  # noqa: BLE001
        return [], f"make_inputs 失败 {type(error).__name__}: {error}"

    if not isinstance(tensors, (tuple, list)):
        tensors = (tensors,)

    module = importlib.import_module(module_name)
    runner = getattr(module, "run", None)

    if runner is None:
        return [], "模块没有 run()"

    capture = _Capture()

    with capture:
        try:
            runner(*tensors)
        except Exception as error:  # noqa: BLE001
            return capture.calls, f"run 失败 {type(error).__name__}: {error}"

    return capture.calls, ""


def baseline_index(path: Path) -> dict[str, dict[str, Any]]:
    """op → 该算子在所有尺寸档里最大的 torch 耗时、最大的瓶颈上界。"""
    if not path.is_file():
        return {}

    index: dict[str, dict[str, Any]] = {}

    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            name = row.get("op") or ""

            if not name:
                continue

            try:
                torch_us = float(row.get("t_torch_us") or 0.0)
                bound_us = float(row.get("bound_us") or 0.0)
            except ValueError:
                continue

            bucket = row.get("bucket") or ""

            if name not in index or torch_us > index[name]["t_torch_us"]:
                index[name] = {
                    "t_torch_us": torch_us,
                    "bound_us": bound_us,
                    "bucket": bucket,
                    "kind": row.get("kind") or "",
                }

    return index


# ---------------------------------------------------------------- audit


def audit_op(item: dict[str, str], targets: list[str], cell: dict[str, Any] | None = None) -> dict[str, Any]:
    import ninetoothed
    from ninetoothed.compiler.driver import DEFAULT_COMPILER, CompileRequest
    from ninetoothed.compiler.driver import lower as lower_kernel
    from ninetoothed.ir import ssa as ssa_module

    record: dict[str, Any] = {
        "op": item["op"],
        "category": item["category"],
        "module": item["module"],
        "kernels": [],
        "errors": [],
    }

    capture = _Capture()

    with capture:
        try:
            importlib.import_module(item["module"])
        except Exception as error:  # noqa: BLE001
            record["errors"].append(f"import: {type(error).__name__}: {error}")
            return record

    calls = capture.calls

    if not calls:
        calls, note = lazy_capture(cell or {}, item["module"])
        record["lazy"] = True

        if note:
            record["errors"].append(f"lazy: {note}")

    for args, kwargs in calls[:2]:
        try:
            arrangement, application, tensors = args[0], args[1], tuple(args[2])
        except (IndexError, TypeError):
            record["errors"].append("make() 实参形态异常")
            continue

        kernel_name = kwargs.get("kernel_name") or item["op"]
        entry: dict[str, Any] = {"kernel_name": kernel_name, "targets": {}}

        # 目标无关的 SSA：一次就够
        try:
            request = CompileRequest(
                arrangement=arrangement,
                application=application,
                tensors=tensors,
                kernel_name=kernel_name,
                platform=TARGETS.get(targets[0]) if targets else None,
            )
            module = DEFAULT_COMPILER.frontend(request)
            entry["ir"] = redundancy.ir_report(module.program)
            entry["ssa"] = ssa_module.render(module.program)
        except Exception as error:  # noqa: BLE001
            record["errors"].append(f"frontend: {type(error).__name__}: {error}")
            entry["ir"] = None

        for backend in targets:
            started = time.perf_counter()

            try:
                artifact = lower_kernel(
                    arrangement,
                    application,
                    tensors,
                    backend=backend,
                    platform=TARGETS.get(backend),
                    kernel_name=kernel_name,
                )
            except Exception as error:  # noqa: BLE001
                entry["targets"][backend] = {"error": f"{type(error).__name__}: {error}"}
                continue

            elapsed = time.perf_counter() - started
            report = redundancy.text_report(artifact.primary_source, backend)
            report["seconds"] = round(elapsed, 3)
            report["language"] = artifact.language
            report["sources"] = sorted(artifact.sources)
            entry["targets"][backend] = report

        record["kernels"].append(entry)

    return record


def flatten(record: dict[str, Any], baseline: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """一行一个 (算子, 后端)。"""
    rows = []

    for entry in record["kernels"]:
        ir = entry.get("ir") or {}
        ir_rules = ir.get("rules") or {}

        for backend, report in (entry.get("targets") or {}).items():
            if "rules" not in report:
                rows.append(
                    {
                        "op": record["op"],
                        "category": record["category"],
                        "backend": backend,
                        "error": report.get("error", ""),
                    }
                )
                continue

            merged = redundancy.merge({"rules": ir_rules}, report)
            base = baseline.get(record["op"], {})
            rows.append(
                {
                    "op": record["op"],
                    "category": record["category"],
                    "backend": backend,
                    "ir_ops": ir.get("ops", 0),
                    "ir_removable": ir.get("removable", 0),
                    "ir_ratio": ir.get("ratio", 0.0),
                    **{f"rule_{key}": value for key, value in merged["rules"].items()},
                    "redundancy_score": merged["score"],
                    "kernel_bytes": report.get("kernel_bytes", 0),
                    "artifact_bytes": report.get("artifact_bytes", 0),
                    "t_torch_us": base.get("t_torch_us", 0.0),
                    "bound_us": base.get("bound_us", 0.0),
                    "bucket": base.get("bucket", ""),
                    "kind": base.get("kind", ""),
                }
            )

    return rows


# ---------------------------------------------------------------- report


def summarize(rows: list[dict[str, Any]], record_count: int) -> str:
    lines = []
    ok = [row for row in rows if not row.get("error")]
    failed = [row for row in rows if row.get("error")]
    covered = {row["op"] for row in ok}

    lines.append(
        f"算子 {record_count} 个，其中 {len(covered)} 个拿到产物；"
        f"产出 {len(ok)} 条 (算子, 后端) 记录，失败 {len(failed)} 条。"
    )

    by_backend: dict[str, list[dict[str, Any]]] = {}

    for row in ok:
        by_backend.setdefault(row["backend"], []).append(row)

    lines.append("")
    header = f"{'后端':<10}{'记录':>6}{'冗余分/中位':>14}{'IR可删/中位':>14}{'IR 冗余率':>12}{'重复访存':>10}{'谓词多项':>10}"
    lines.append(header)
    lines.append("-" * len(header.encode("gbk", errors="ignore")))

    for backend, items in sorted(by_backend.items()):
        med_score = statistics.median(row["redundancy_score"] for row in items)
        med_ir = statistics.median(row["ir_removable"] for row in items)
        med_ratio = statistics.median(row["ir_ratio"] for row in items)
        load_dups = sum(row.get("rule_text.load_dup", 0) for row in items)
        preds = sum(row.get("rule_text.pred_conj", 0) for row in items)
        lines.append(
            f"{backend:<10}{len(items):>6}{med_score:>14.1f}{med_ir:>14.1f}{med_ratio:>11.1%}{load_dups:>10}{preds:>10}"
        )

    rule_totals: dict[str, int] = {}

    for row in ok:
        for key, value in row.items():
            if key.startswith("rule_"):
                rule_totals[key[5:]] = rule_totals.get(key[5:], 0) + value

    lines.append("")
    lines.append("规则命中总计：")
    width = max((len(name) for name in rule_totals), default=10)

    for name, value in sorted(rule_totals.items(), key=lambda kv: -kv[1]):
        rule = redundancy.RULES.get(name)
        why = rule.why if rule else ""
        lines.append(f"  {name:<{width}}{value:>8}   {why}")

    worst = sorted(ok, key=lambda row: -(row.get("t_torch_us", 0.0) * row["redundancy_score"]))[:15]

    if worst:
        lines.append("")
        lines.append("按「torch 耗时 × 冗余分」排序，最该先清：")
        lines.append(f"  {'算子':<44}{'后端':<9}{'torch_us':>10}{'冗余分':>8}{'IR率':>7}")

        for row in worst:
            lines.append(
                f"  {row['op'][:43]:<44}{row['backend']:<9}{row.get('t_torch_us', 0):>10.1f}"
                f"{row['redundancy_score']:>8.1f}{row.get('ir_ratio', 0):>6.0%}"
            )

    if failed:
        lines.append("")
        lines.append(f"失败样本（前 5）：")
        for row in failed[:5]:
            lines.append(f"  {row['op']}/{row['backend']}: {row['error'][:110]}")

    return "\n".join(lines)


def ir_ab(item: dict[str, str]) -> dict[str, Any]:
    """只做 IR 层 A/B：前端冻结 → 有/无 EliminateRedundancy 的 op 数对比。

    不降级、不出产物，也不跑 `run()`（所以覆盖的是导入期建核的那部分算子），
    用来给"冗余清除在语料上到底动了多少"一个可重复的数字。
    """
    import importlib

    from ninetoothed.compiler.driver import DEFAULT_COMPILER, CompileRequest
    from ninetoothed.compiler.redundancy import EliminateRedundancy

    capture = _Capture()

    with capture:
        try:
            importlib.import_module(item["module"])
        except Exception as error:  # noqa: BLE001
            return {"op": item["op"], "category": item["category"], "error": f"{type(error).__name__}: {error}"}

    if not capture.calls:
        return {"op": item["op"], "category": item["category"], "error": "lazy"}

    args, kwargs = capture.calls[0]
    try:
        program = DEFAULT_COMPILER.frontend(
            CompileRequest(
                arrangement=args[0],
                application=args[1],
                tensors=tuple(args[2]),
                kernel_name=kwargs.get("kernel_name") or item["op"],
            )
        ).program
    except Exception as error:  # noqa: BLE001
        return {"op": item["op"], "category": item["category"], "error": f"frontend: {type(error).__name__}: {error}"}

    def count(target) -> int:
        return len([op for block in target.blocks for op in block.operations])

    before = count(program)
    after_program = EliminateRedundancy().run(program, None)
    after = count(after_program)

    verified = "ok"

    try:
        from ninetoothed.ir import ssa as ssa_module

        ssa_module.verify_program(after_program)
    except Exception as error:  # noqa: BLE001
        verified = f"{type(error).__name__}: {error}"

    return {
        "op": item["op"],
        "category": item["category"],
        "ops_before": before,
        "ops_after": after,
        "removed": before - after,
        "verified": verified,
        "before_rules": redundancy.ir_report(program)["rules"],
        "after_rules": redundancy.ir_report(after_program)["rules"],
    }


def summarize_ir(rows: list[dict[str, Any]]) -> str:
    ok = [row for row in rows if "ops_before" in row]
    before = sum(row["ops_before"] for row in ok)
    after = sum(row["ops_after"] for row in ok)
    touched = [row for row in ok if row["removed"] > 0]
    invalid = [row for row in ok if row.get("verified") != "ok"]
    lines = [
        f"IR A/B：{len(ok)} 个算子（{len(rows) - len(ok)} 个未覆盖），"
        f"SSA op 总数 {before} → {after}（-{before - after}，{(before - after) / before:.1%}）",
        f"被改动的算子 {len(touched)} 个（{len(touched) / max(len(ok), 1):.1%}），"
        f"其中每个平均删 {sum(row['removed'] for row in touched) / max(len(touched), 1):.1f} 个 op",
        f"改写后 IR 校验失败 {len(invalid)} 个" + ("（必须先修）" if invalid else ""),
        "",
    ]

    for row in invalid[:10]:
        lines.append(f"  FAIL {row['op']}: {row['verified'][:100]}")

    if invalid:
        lines.append("")

    buckets: dict[str, list[int]] = {}

    for row in touched:
        buckets.setdefault(row["category"], []).append(row["removed"])

    lines.append(f"  {'类别':<16}{'算子':>6}{'删op':>8}")

    for category, removals in sorted(buckets.items(), key=lambda item: -sum(item[1])):
        lines.append(f"  {category:<16}{len(removals):>6}{sum(removals):>8}")

    lines.append("")
    lines.append(f"  {'算子':<44}{'前':>6}{'后':>6}{'省':>6}{'降幅':>8}")

    for row in sorted(touched, key=lambda row: -(row["ops_before"] - row["ops_after"] / max(row["ops_before"], 1)))[:20]:
        lines.append(
            f"  {row['op'][:43]:<44}{row['ops_before']:>6}{row['ops_after']:>6}"
            f"{row['removed']:>6}{row['removed'] / max(row['ops_before'], 1):>7.0%}"
        )

    return "\n".join(lines)


def _slug(name: str) -> str:
    """算子名 → 安全文件名（算子名本身几乎都是合法 Python 标识符）。"""
    return re.sub(r"[^0-9A-Za-z_]+", "_", name)


def _write_part(parts: Path, op: str, record: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    """一个算子一份小文件：进程被杀也不会丢掉已算完的部分。"""
    parts.mkdir(parents=True, exist_ok=True)  # 目录被外部清掉时自愈
    path = parts / f"{_slug(op)}.json"
    payload = {"op": op, "record": record, "rows": rows}

    for attempt in (1, 2):
        try:
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            return
        except OSError:
            if attempt == 2:
                raise
            parts.mkdir(parents=True, exist_ok=True)
            time.sleep(0.2)


def _read_parts(parts: Path, order: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """按语料顺序把 parts 拼回来；返回 (records, rows, 缺失的算子名)。"""
    by_op: dict[str, dict[str, Any]] = {}
    missing: list[str] = []

    for op in order:
        path = parts / f"{_slug(op)}.json"

        if not path.exists():
            missing.append(op)
            continue

        by_op[op] = json.loads(path.read_text(encoding="utf-8"))

    records: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    for op in order:
        part = by_op.get(op)

        if part is None:
            continue

        records.append(part["record"])
        rows.extend(part["rows"])

    return records, rows, missing


def _aggregate(
    parts: Path,
    out: Path,
    targets: list[str],
    order: list[str],
    quiet: bool = False,
) -> int:
    """把 parts 汇成 redundancy.json / .csv / summary.txt（可随时重跑，幂等）。"""
    records, rows, missing = _read_parts(parts, order)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "targets": targets,
        "platforms": {name: TARGETS[name] for name in targets},
        "count": len(records),
        "expected": len(order),
        "missing": missing,
        "rows": rows,
        "records": records,
    }
    (out / "redundancy.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    columns = sorted({key for row in rows for key in row})
    preferred = [
        "op", "category", "backend", "ir_ops", "ir_removable", "ir_ratio",
        "redundancy_score", "t_torch_us", "bucket", "kind", "kernel_bytes", "error",
    ]
    columns = [name for name in preferred if name in columns] + [
        name for name in columns if name not in preferred
    ]

    with (out / "redundancy.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    text = summarize(rows, len(records))

    if missing:
        text += (
            f"\n\n【未跑完】{len(missing)} / {len(order)} 个算子还没有结果，"
            f"parts 已保留在 {parts}，重跑同一条命令即可续跑。\n"
            f"缺失前十个：{', '.join(missing[:10])}\n"
        )

    (out / "summary.txt").write_text(text, encoding="utf-8")

    if not quiet:
        print()
        print(text)

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="冗余审计：1124 算子 × 各后端")
    parser.add_argument("--out", default=str(HERE.parent / "results" / "audit"))
    parser.add_argument("--targets", default="triton,ascendc")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ops", default="", help="只审这些算子（逗号分隔）")
    parser.add_argument("--skip", default="", help="跳过这些算子（逗号分隔）")
    parser.add_argument("--verbose", action="store_true", help="逐算子打印耗时，用于定位卡住的算子")
    parser.add_argument("--ir-only", action="store_true", help="只做 IR 层 A/B（不降级、不出产物，几秒到几分钟）")
    parser.add_argument("--baseline", default=str(HERE.parent / "results" / "report" / "baseline-targets.csv"))
    parser.add_argument("--fresh", action="store_true", help="丢掉 results/audit/parts 重新开始（默认续跑）")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    ensure_syspath()

    targets = [name.strip() for name in args.targets.split(",") if name.strip()]
    unknown = [name for name in targets if name not in TARGETS]

    if unknown:
        raise SystemExit(f"未知后端 {unknown}；可用：{sorted(TARGETS)}")

    items = corpus()

    if args.ops:
        wanted = {name.strip() for name in args.ops.split(",")}
        items = [item for item in items if item["op"] in wanted]

    if args.skip:
        skipped = {name.strip() for name in args.skip.split(",")}
        items = [item for item in items if item["op"] not in skipped]

    baseline = baseline_index(Path(args.baseline))
    cells = manifest_cells(HERE.parent / "bench" / "manifest.json")

    if args.ir_only:
        if args.limit:
            items = items[: args.limit]

        ir_rows = [ir_ab(item) for item in items]
        text = summarize_ir(ir_rows)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "ir-ab.json").write_text(
            json.dumps(ir_rows, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        (out / "ir-ab.txt").write_text(text, encoding="utf-8")
        print(text)
        return 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = out / "parts"
    parts.mkdir(exist_ok=True)

    if args.fresh:
        for path in parts.glob("*.json"):
            path.unlink()

    done = {path.stem for path in parts.glob("*.json")}
    pending = [item for item in items if _slug(item["op"]) not in done]
    resumed = len(items) - len(pending)

    if args.limit:
        pending = pending[: args.limit]

    if resumed:
        print(f"[audit] 续跑：已有 {resumed} 个算子的 parts，本次待跑 {len(pending)} 个", flush=True)

    started = time.perf_counter()

    for index, item in enumerate(pending, 1):
        op_started = time.perf_counter()
        record = audit_op(item, targets, cells.get(item["op"]))
        op_rows = flatten(record, baseline)
        _write_part(parts, item["op"], record, op_rows)
        op_elapsed = time.perf_counter() - op_started

        if args.verbose:
            count = sum(len(entry.get("targets") or {}) for entry in record["kernels"])
            note = "; ".join(record.get("errors") or [])[:80]
            print(
                f"[op] {resumed + index}/{len(items)} {item['op']:<40} {op_elapsed * 1000:>7.0f}ms "
                f"targets={count} {note}",
                flush=True,
            )

        if not args.quiet and (index % 25 == 0 or index == len(pending)):
            elapsed = time.perf_counter() - started
            rate = index / elapsed if elapsed else 0
            remaining = (len(pending) - index) / rate if rate else 0
            print(
                f"[audit] {resumed + index}/{len(items)}  {rate:.1f} op/s  "
                f"已用 {elapsed:.0f}s  预计还需 {remaining:.0f}s",
                flush=True,
            )

    return _aggregate(parts, out, targets, [item["op"] for item in items], quiet=args.quiet)


if __name__ == "__main__":
    raise SystemExit(main())
