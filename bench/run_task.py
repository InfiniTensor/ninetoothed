#!/usr/bin/env python3
"""单任务运行器：给四卡实验的每个子任务一个干净进程（避免 Jupyter 内核里的开关残留）。

用法（在 `/data/ntpack-final` 下）：
    python -u bench/run_task.py --profile validated --shard 0/4 \
        --out /data/ntbench/results-final/card0/main --fair --warmup 2 --iters 8

    python -u bench/run_task.py --profile default \
        --ids amax_width16@S,amin_width16@S --out .../card0/m0

它做五件事：
1. 先按 `--env KEY=VALUE`（可重复）+ `--profile` 写好环境；
2. `--set KEY=VALUE` 在 profile 之后覆盖单个开关（做"全开减一"归因用；
   profile 会显式写它管理的每个开关，所以顺序必须是 profile → set）；
3. 再 import `bench.runner`（runner 的 `_WARMUP/_ITERS_MAX` 是 import 时读的）；
4. 调 `run()`，只跑一次；带 `--journal` 时每个 cell 立刻落盘，`--no-resume` 可关续跑；
5. 把最终 env / 参数 / summary 写到 `<out>/command.json`。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PACK = HERE.parents[1]
sys.path.insert(0, str(PACK / "src"))
sys.path.insert(0, str(PACK))

from bench.profiles import PROFILES


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="validated", choices=tuple(sorted(PROFILES)))
    parser.add_argument("--manifest", default=str(PACK / "bench" / "manifest.json"))
    parser.add_argument("--platform", default=os.environ.get("NT_PLATFORM", "ascend-910b2c"))
    parser.add_argument("--device", default=os.environ.get("NT_DEVICE", "npu"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ids", default="")
    parser.add_argument("--exclude-ids", default="")
    parser.add_argument("--only", default="")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--fair", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="profile 之后覆盖单个开关（单变量归因 A/B）")
    parser.add_argument("--journal", default="",
                        help="逐 cell 追加的 JSONL 证据日志；给了就断点续跑（见 bench/journal.py）")
    parser.add_argument("--no-resume", action="store_true", help="忽略 journal 里已有结论的 cell")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    # 1) 环境必须在 import 编译器/runner 之前生效
    for item in args.env:
        if "=" not in item:
            raise SystemExit(f"--env 需要 KEY=VALUE，收到 {item!r}")
        key, value = item.split("=", 1)
        os.environ[key] = value

    if args.warmup is not None:
        os.environ["NT_WARMUP"] = str(args.warmup)
    if args.iters is not None:
        os.environ["NT_ITERS_MAX"] = str(args.iters)
    if args.ids:
        os.environ["NT_IDS"] = args.ids
    if args.exclude_ids:
        os.environ["NT_EXCLUDE_IDS"] = args.exclude_ids
    if args.compile_only:
        os.environ["NT_COMPILE_ONLY"] = "1"
    if args.fair:
        os.environ["NT_FAIR_TIMING"] = "1"

    from bench.profiles import apply  # noqa: E402

    switches = apply(args.profile)
    # profile 显式写进环境，供 journal 头 / 逐条记录 / 事后复核（runner 会读它）
    os.environ["NT_PROFILE"] = args.profile
    overrides: dict[str, str] = {}
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set 需要 KEY=VALUE，收到 {item!r}")
        key, value = item.split("=", 1)
        os.environ[key] = value
        overrides[key] = value
    if args.no_resume:
        os.environ["NT_RESUME"] = "0"
    if args.journal:
        os.environ["NT_JOURNAL"] = args.journal
    # --set 之后的真实开关集合才是"这次到底开了什么"
    effective = {
        key: os.environ[key] for key in sorted(os.environ) if key.startswith("NINETOOTHED_")
    }

    # 2) import 之后才读 runner 的模块级常量
    from bench.runner import run  # noqa: E402

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(
        f"[run_task] profile={args.profile} shard={args.shard or '-'} "
        f"ids={args.ids or '-'} compile_only={args.compile_only} fair={args.fair} "
        f"journal={args.journal or '-'} set={overrides or '-'}",
        flush=True,
    )
    summary = run(
        args.manifest,
        args.platform,
        args.device,
        str(out),
        only=args.only,
        limit=args.limit,
        shard=args.shard,
        quiet=args.quiet,
        journal=args.journal,
    )

    # 3) 留一份可复核的命令记录
    record = {
        "argv": sys.argv,
        "profile": args.profile,
        "switches": effective,
        "profile_switches": switches,
        "overrides": overrides,
        "journal": args.journal,
        "shard": args.shard,
        "ids": args.ids,
        "compile_only": args.compile_only,
        "fair_timing": args.fair,
        "summary": summary.get("summary") if isinstance(summary, dict) else None,
    }
    (out / "command.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
