"""bench 命令行入口。

    python -m bench.cli build-manifest --out bench/manifest.json
    python -m bench.cli run --manifest bench/manifest.json --platform ascend-910b2c --device npu --out results/ascend-910b2c
    python -m bench.cli run ... --torch-only           # NVIDIA 基准
    python -m bench.cli roofline --device npu --out results/ascend-910b2c/roofline.json
    python -m bench.cli report --results results --baseline bench/baseline/nvidia-rtx4090/nvidia-rtx4090.json --out results/report
    python -m bench.cli selfcheck
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import manifest as manifest_mod
from . import report as report_mod
from . import roofline as roofline_mod
from . import runner as runner_mod


def cmd_build_manifest(args: argparse.Namespace) -> int:
    payload = manifest_mod.build(
        limit=args.limit,
        audit_path=args.audit,
        probe=not args.no_probe,
        progress=not args.quiet,
        start=args.start,
    )
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"out": str(path), "stats": payload["stats"]}, ensure_ascii=False, indent=1))
    if payload["failures"]:
        print(f"failures: {len(payload['failures'])}（见 manifest.failures）", file=sys.stderr)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    runner_mod.run(
        manifest_path=args.manifest,
        platform=args.platform,
        device=args.device,
        out_dir=args.out,
        only=args.only,
        category=args.category,
        bucket=args.bucket,
        priority=args.priority,
        limit=args.limit,
        shard=args.shard,
        torch_only=args.torch_only,
        nt_only=args.nt_only,
        quiet=args.quiet,
    )
    return 0


def cmd_roofline(args: argparse.Namespace) -> int:
    roofline_mod.run(args.device, args.out)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    report_mod.build(args.results, args.baseline, args.out, args.roofline)
    return 0


def cmd_selfcheck(args: argparse.Namespace) -> int:
    import torch

    manifest_mod.ensure_syspath()
    info = {
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "ntops_src": str(manifest_mod.ntops_src()),
        "ninetoothed_src": str(manifest_mod.ninetoothed_src()),
    }
    try:
        import ninetoothed

        info["ninetoothed"] = getattr(ninetoothed, "__file__", "?")
    except Exception as error:  # noqa: BLE001
        info["ninetoothed"] = f"import failed: {error}"
    try:
        import ntops_lab

        info["ntops_lab"] = getattr(ntops_lab, "__file__", "?")
    except Exception as error:  # noqa: BLE001
        info["ntops_lab"] = f"import failed: {error}"
    if args.manifest:
        data = manifest_mod.load(args.manifest)
        info["manifest"] = data["stats"]
    print(json.dumps(info, ensure_ascii=False, indent=1))
    return 0


def cmd_coverage(args: argparse.Namespace) -> int:
    from . import coverage

    coverage.run(backend=args.backend, out=args.out, limit=args.limit, audit=args.audit, ops=args.ops)
    return 0


def cmd_merge_coverage(args: argparse.Namespace) -> int:
    from . import coverage

    coverage.merge(args.inputs, args.out)
    return 0


def cmd_analyze_baseline(args: argparse.Namespace) -> int:
    from . import analyze

    analyze.analyze(
        baseline=args.baseline,
        manifest=args.manifest,
        roofline=args.roofline,
        out=args.out,
        top=args.top,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench", description="九齿中期冲刺测量仪表")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-manifest", help="生成并冻结 manifest")
    build.add_argument("--out", default="bench/manifest.json")
    build.add_argument("--limit", type=int, default=0)
    build.add_argument("--start", type=int, default=0)
    build.add_argument("--audit", default=None)
    build.add_argument("--no-probe", action="store_true", help="不调用 make_inputs（只读签名）")
    build.add_argument("--quiet", action="store_true")
    build.set_defaults(func=cmd_build_manifest)

    run = sub.add_parser("run", help="在某平台跑 manifest")
    run.add_argument("--manifest", required=True)
    run.add_argument("--platform", required=True)
    run.add_argument("--device", required=True, help="cuda / npu / musa / cpu")
    run.add_argument("--out", required=True)
    run.add_argument("--only", default="", help="逗号分隔的算子名/子串")
    run.add_argument("--category", default="")
    run.add_argument("--bucket", default="")
    run.add_argument("--priority", default="")
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--shard", default="", help="i/n，分片并行")
    run.add_argument("--torch-only", action="store_true")
    run.add_argument("--nt-only", action="store_true")
    run.add_argument("--quiet", action="store_true")
    run.set_defaults(func=cmd_run)

    roof = sub.add_parser("roofline", help="平台 roofline 标定")
    roof.add_argument("--device", required=True)
    roof.add_argument("--out", required=True)
    roof.set_defaults(func=cmd_roofline)

    rep = sub.add_parser("report", help="join 各平台结果，出看板")
    rep.add_argument("--results", default="results")
    rep.add_argument("--baseline", default="bench/baseline/nvidia-rtx4090/nvidia-rtx4090.json")
    rep.add_argument("--out", default="results/report")
    rep.add_argument("--roofline", default=None, help="兜底 roofline（结果目录里没有时用）")
    rep.set_defaults(func=cmd_report)

    cov = sub.add_parser("coverage", help="全语料静态覆盖审计（含 lazy 算子）")
    cov.add_argument("--backend", default="ascendc")
    cov.add_argument("--out", default="bench/results/coverage.json")
    cov.add_argument("--limit", type=int, default=0)
    cov.add_argument("--ops", default="", help="逗号分隔的算子名，只跑这些")
    cov.add_argument("--audit", default=None)
    cov.set_defaults(func=cmd_coverage)

    check = sub.add_parser("selfcheck", help="环境自检")
    check.add_argument("--manifest", default=None)
    check.set_defaults(func=cmd_selfcheck)

    merge = sub.add_parser("merge-coverage", help="合并分批 coverage")
    merge.add_argument("--inputs", required=True, help="逗号分隔")
    merge.add_argument("--out", required=True)
    merge.set_defaults(func=cmd_merge_coverage)

    ana = sub.add_parser("analyze-baseline", help="基线 JSON → 对标靶表 + 瓶颈归因")
    ana.add_argument("--baseline", required=True)
    ana.add_argument("--manifest", default="bench/manifest.json")
    ana.add_argument("--roofline", default=None)
    ana.add_argument("--out", default="results/report")
    ana.add_argument("--top", type=int, default=40)
    ana.set_defaults(func=cmd_analyze_baseline)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
