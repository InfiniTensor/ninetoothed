#!/usr/bin/env python3
"""合并四卡的全算子检验结果（每卡一个 ascend-910b2c.json）。

用法：
    python bench/merge_4cards.py --inputs card0.json,card1.json,card2.json,card3.json \
        --out results-full/ascend-910b2c.json

要求：四个 JSON 的 records 互不重叠；合并后 cells 应为 2984（全量）。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, help="逗号分隔的 4 个 JSON")
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected", type=int, default=2984)
    args = parser.parse_args()

    paths = [Path(item.strip()) for item in args.inputs.split(",") if item.strip()]
    if len(paths) != 4:
        raise SystemExit(f"需要 4 个输入，收到 {len(paths)} 个")

    records = []
    cards = []
    seen = set()
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        card_records = data.get("records") or []
        for record in card_records:
            key = record.get("id")
            if key in seen:
                raise SystemExit(f"重复 id：{key}（{path}）")
            seen.add(key)
        records.extend(card_records)
        summary = data.get("summary") or {}
        cards.append(
            {
                "file": path.name,
                "cells": summary.get("cells", len(card_records)),
                "ok": summary.get("ok"),
                "mismatch": summary.get("mismatch"),
                "error": summary.get("error"),
                "elapsed_s": summary.get("elapsed_s"),
            }
        )

    records.sort(key=lambda item: str(item.get("id")))
    errors = [r for r in records if r.get("status") == "error"]
    ok = [r for r in records if r.get("status") == "ok"]
    green = [
        r
        for r in ok
        if r.get("t_nt_p50_us") is not None
        and r.get("t_torch_p50_us")
        and r["t_nt_p50_us"] <= r["t_torch_p50_us"]
    ]
    slow = [r for r in ok if (r.get("t_nt_p50_us") or 0) > 50_000]
    summary = {
        "cells": len(records),
        "ok": len(ok),
        "mismatch": sum(1 for r in records if r.get("status") == "mismatch"),
        "error": len(errors),
        "compiled": sum(1 for r in records if r.get("compile_only")),
        "green": len(green),
        "slow_over_50ms": len(slow),
        "errors_by_type": dict(
            Counter((r.get("error") or "").split(":")[0] or "unknown" for r in errors)
        ),
        "first_bad": [r.get("id") for r in errors[:8]],
        "cards": cards,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"env": {"platform": "ascend-910b2c", "merged_from": [p.name for p in paths]},
             "summary": summary,
             "records": records},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"out": str(out), "summary": summary}, ensure_ascii=False))
    if len(records) != args.expected:
        print(f"[WARN] cells={len(records)} != expected {args.expected}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
