#!/usr/bin/env python3
"""九齿提交 · 得分卡（离线，一条命令）。

用法（任意目录均可）：
    python 九尺参赛/代码实现/ntpack/bench/scorecard.py

它读 `九尺参赛/证据/2026-12-14-v2-gate/`（最新：覆盖 + 闸门 + 形态 + 契约）和
`2026-12-11-gate/`（IR / Triton / pytest 历史原始件），然后离线跑两项自检：
`bench/check_emit.py`（发射层自检 + 编译前闸门）与 `bench/selftest.py`（42 条断言）。
**不连 NPU**；所有数字以 `九尺参赛/数字口径表.md` 为唯一源。
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
PACK = HERE.parents[1]              # .../代码实现/ntpack
BASE = HERE.parents[3]              # .../九尺参赛
GATE = BASE / "证据" / "2026-12-11-gate"
V2 = BASE / "证据" / "2026-12-14-v2-gate"
STATS = BASE / "证据" / "真机数据-2026-12-11-stats.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def read(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-16", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeError:
            continue
    return raw.decode("utf-8", "replace")


def coverage(path: Path) -> dict:
    data = json.loads(read(path))
    summary = data.get("summary", {})
    verdicts = summary.get("verdicts", {})
    gate = summary.get("gate") or {}
    return {
        "vectorized": verdicts.get("vectorized"),
        "multicore_scalar": verdicts.get("multicore_scalar"),
        "degenerate": verdicts.get("degenerate"),
        "failures": len(summary.get("failures") or {}),
        "operators": summary.get("operators"),
        "elapsed": summary.get("elapsed_s"),
        "gate_errors": gate.get("errors"),
        "gate_ops_with_errors": gate.get("ops_with_errors"),
        "source": str(path.relative_to(BASE)),
    }


def ir_ab() -> dict:
    text = read(GATE / "ir-ab.txt")
    match = re.search(r"6501\s*→\s*(\d+)（-?(\d+)[，,]\s*([\d.]+)%）", text)
    changed = re.search(r"被改动的算子\s*(\d+)\s*个（([\d.]+)%）", text)
    failed = re.search(r"IR 校验失败\s*(\d+)\s*个", text)
    return {
        "before": 6501,
        "after": int(match.group(1)) if match else None,
        "delta": int(match.group(2)) if match else None,
        "percent": float(match.group(3)) if match else None,
        "changed": int(changed.group(1)) if changed else None,
        "changed_pct": float(changed.group(2)) if changed else None,
        "verify_failed": int(failed.group(1)) if failed else None,
    }


def triton_summary(name: str) -> dict:
    text = read(GATE / name)
    pred = re.search(r"text\.pred_conj\s+(\d+)", text)
    load = re.search(r"text\.load_dup\s+(\d+)", text)
    ceil = re.search(r"text\.ceil_idiom\s+(\d+)", text)
    return {
        "pred_conj": int(pred.group(1)) if pred else 0,
        "load_dup": int(load.group(1)) if load else 0,
        "ceil_idiom": int(ceil.group(1)) if ceil else 0,
    }


def tests() -> dict:
    out: dict[str, dict] = {}
    for path, label in (
        (BASE / "证据" / "2026-12-11-local" / "pytest-full.log", "12-12"),
        (GATE / "after.log", "12-11 18:32"),
        (GATE / "pytest-after-fix.log", "12-11 14:02"),
        (GATE / "pytest.txt", "12-11 13:22"),
    ):
        if not path.exists():
            continue
        text = read(path)
        passed = re.search(r"(\d+)\s+passed", text)
        failed = re.search(r"(\d+)\s+failed", text)
        skipped = re.search(r"(\d+)\s+skipped", text)
        out[label] = {
            "passed": int(passed.group(1)) if passed else None,
            "failed": int(failed.group(1)) if failed else 0,
            "skipped": int(skipped.group(1)) if skipped else None,
        }
    return out


def forms_stats() -> dict | None:
    path = V2 / "forms" / "forms.json"
    if not path.exists():
        return None
    data = json.loads(read(path))
    return {
        "operators": data.get("operators"),
        "forms": len(data.get("forms") or {}),
        "unclassified": len(data.get("unknown") or []),
        "activations": len(data.get("activations") or []),
    }


def contract_stats() -> dict | None:
    path = V2 / "contracts" / "contracts.json"
    if not path.exists():
        return None
    data = json.loads(read(path))
    flagged = data.get("flagged") or {}
    return {key: len(ops) for key, ops in flagged.items()}


def real_machine() -> dict | None:
    if not STATS.exists():
        return None
    data = json.loads(STATS.read_text(encoding="utf-8"))
    return {
        "cells": data.get("manifest_cells"),
        "slice_cells": data.get("slice_cells"),
        "fraction": data.get("slice_fraction"),
        "run1": data["run1"],
        "run2": data["run2"],
    }


def run_script(name: str, timeout: int = 900) -> tuple[bool, str]:
    script = PACK / "bench" / name
    try:
        done = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(PACK), capture_output=True, text=True, timeout=timeout,
        )
    except Exception as error:  # noqa: BLE001
        return False, f"SKIP（{type(error).__name__}）"
    text = (done.stdout or "") + (done.stderr or "")
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return done.returncode == 0, (lines[-1] if lines else "（无输出）")


def bar(label: str, value) -> str:
    return f"{label:<34}{value}"


def main() -> int:
    v2_default = coverage(V2 / "cov-default-gate.json") if (V2 / "cov-default-gate.json").exists() else None
    v2_allon = coverage(V2 / "cov-allon-gate.json") if (V2 / "cov-allon-gate.json").exists() else None
    default = v2_default or coverage(GATE / "cov-final-default.json")
    allon = v2_allon or coverage(GATE / "cov-final-allon.json")
    old_default = coverage(GATE / "cov-final-default.json")
    old_allon = coverage(GATE / "cov-final-allon.json")
    ir = ir_ab()
    tri_old = triton_summary("summary.tri-full.20261211-1348.txt")
    tri_new = triton_summary("summary.txt")
    pytest = tests()
    rl = real_machine()
    forms = forms_stats()
    contracts = contract_stats()
    ok_emit, emit_line = run_script("check_emit.py")
    ok_self, self_line = run_script("selftest.py", timeout=300)

    print("=" * 78)
    print("九齿提交 · 得分卡（离线，不连设备）          数字源：九尺参赛/数字口径表.md")
    print("=" * 78)

    print("\n[编译器优化效果]")
    tag = "12-14 当前包" if v2_default else "12-11 快照"
    print(bar(f"覆盖 默认（{tag}）", f"{default['vectorized']}/{default['multicore_scalar']}/{default['degenerate']}"
                                          f"  failures={default['failures']}  gate_errors={default['gate_errors']}"))
    print(bar(f"覆盖 全开（{tag}）", f"{allon['vectorized']}/{allon['multicore_scalar']}/{allon['degenerate']}"
                                          f"  failures={allon['failures']}  gate_errors={allon['gate_errors']}"))
    print(bar("覆盖 12-11 旧快照（历史）", f"默认 {old_default['vectorized']}/{old_default['multicore_scalar']}/{old_default['degenerate']}"
                                                    f" · 全开 {old_allon['vectorized']}/{old_allon['multicore_scalar']}/{old_allon['degenerate']}"))
    print(bar("IR", f"{ir['before']} → {ir['after']}（−{ir['percent']}%），{ir['changed']}/803 算子，校验失败 {ir['verify_failed']}"))
    print(bar("Triton @13:48", f"pred {tri_old['pred_conj']} / load_dup {tri_old['load_dup']} / ceil {tri_old['ceil_idiom']}"))
    print(bar("Triton @18:46", f"pred {tri_new['pred_conj']} / load_dup {tri_new['load_dup']} / ceil {tri_new['ceil_idiom']}"))
    if forms:
        print(bar("数学形态", f"{forms['operators']} 算子 → {forms['forms']} 形态（未归类 {forms['unclassified']}）· {forms['activations']} 激活变体"))
    if contracts:
        keys = ("accumulation_order_sensitive", "boundary_exact", "approx_allowed", "width_contract",
                "bit_exact", "discontinuous", "stochastic")
        print(bar("契约旗标（v0）", "  ".join(f"{k}={contracts.get(k, 0)}" for k in keys)))

    print("\n[工程质量]")
    for label, row in pytest.items():
        print(bar(f"pytest @{label}", f"{row['passed']} passed / {row['failed']} failed / {row['skipped']} skipped"))
    print(bar("selftest（离线）", ("PASS" if ok_self else "FAIL/SKIP") + "  " + self_line[:60]))
    print(bar("check_emit（离线）", ("PASS" if ok_emit else "FAIL/SKIP") + "  " + emit_line[:60]))

    if rl:
        print("\n[真机现状 · 12-11 切片（负结果，不可作为当前成绩）]")
        print(bar("切片", f"{rl['slice_cells']}/{rl['cells']}（{rl['fraction'] * 100:.2f}%）"))
        for key in ("run1", "run2"):
            row = rl[key]
            print(bar(key, f"ok {row['ok']} / mismatch {row['mismatch']} / error {row['error']}"))
        print(bar(">50ms ok", len(rl["run1"]["slow_over_50ms"]) + len(rl["run2"]["slow_over_50ms"])))
        print(bar("中位倍率", f"{rl['run1']['ratio_median']}× / {rl['run2']['ratio_median']}×（旧口径，禁用）"))

    print("\n[四维自评（过程口径，非评委打分）]")
    print(bar("正确性（必须）", "50/100 — 离线 0 lower failure + 闸门 0；all-on 50 mismatch（四簇 + 单点）已归因；默认口径真机待 12/18"))
    print(bar("编译器优化效果", "85/100 — IR/Triton/code-size 三项有原始件"))
    print(bar("性能提升", "15/100 — 旧 0.021× 因计时不对称作废；对称口径重测待窗口"))
    print(bar("通用性", "85/100 — 五后端逐位一致 + 1124→16 形态 + 契约层 v0"))
    print(bar("实现质量", "80/100 — 728 tests / 42 自测 / 编译前闸门 / 统一 rollup / 证据索引"))

    print("\n[下一步]")
    print("  12/18：50-cell 默认口径 A/B + validated 全量 2984（命令见 bench/../上机/README.md）")
    print("  中期后：MathForm IR → Schedule/能力表 → 契约 fail-closed → 性能战役（作战计划 §8）")
    print("  口径：validated≡default；all-on 只作诊断；性能干净口径=对称 --fair + 剔除兜底/慢回退/采样<5")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
