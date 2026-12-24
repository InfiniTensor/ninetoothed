#!/usr/bin/env python3
"""合并任意数量分片的 ascend-910b2c.json（4 卡 / 16 卡通用）。

用法：
  python3 merge_shards.py --inputs card0.json,card1.json,... --out merged.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, help="逗号分隔的 JSON 列表")
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected", type=int, default=2984)
    args = parser.parse_args()

    paths = [Path(item.strip()) for item in args.inputs.split(",") if item.strip()]
    if not paths:
        raise SystemExit("没有输入")

    records: list[dict] = []
    cards: list[dict] = []
    seen: set[str] = set()
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("records") or []
        for row in rows:
            key = str(row.get("id"))
            if key in seen:
                raise SystemExit(f"重复 id：{key}（{path}）")
            seen.add(key)
        records.extend(rows)
        summary = data.get("summary") or {}
        cards.append(
            {
                "file": path.name,
                "cells": summary.get("cells", len(rows)),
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
            {
                "env": {
                    "platform": "ascend-910b2c",
                    "merged_from": [str(p) for p in paths],
                },
                "summary": summary,
                "records": records,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    print(f"OUT {out}", flush=True)
    return 0 if len(records) == args.expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
