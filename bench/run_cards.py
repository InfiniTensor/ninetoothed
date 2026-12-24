#!/usr/bin/env python3
"""任意卡数（4 / 16）全量跑数：预检 → 一次 prepare → smoke → 滚动并发 → 合并。

设计原则（对应《上机注意事项》）：
- 只解包/建一次 manifest，其余卡复用；
- 先单卡 smoke，通过才扩；
- 每卡独立目录/缓存，滚动启动（默认并发 4，不一次 16 个）；
- 启动前 kill 旧进程并校验为 0；启动后校验数量；
- 子进程 setsid 脱离，编排器挂了也不带死卡；
- 跑完自动 merge，打印 summary。

用法：
  python3 run_cards.py --total 16 --concurrency 4
  python3 run_cards.py --total 16 --concurrency 4 --prepare-only
  python3 run_cards.py --status
  python3 run_cards.py --kill
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_PY = "/usr/local/python3.11.15/bin/python3.11"
DEFAULT_PARTS = Path("/data")
DEFAULT_ROOT = Path("/data/ntbench/results-full")
DEFAULT_NTOPS = "/data/nt/ntops.lab"
SHARED_MANIFEST = Path("/data/ntbench/manifest.json")

# 代表算子：覆盖 pointwise / reduction / rownorm / cube(S) / fused / layout / bitwise
REPRESENTATIVE = (
    "abs@M,add@M,relu@M,sin@M,exp@M,"
    "sum_keepdim_width16@M,amax_width32@M,softmax@M,"
    "layer_norm@M,rms_norm@M,"
    "addmm@S,fused_addmm_bias_abs@S,"
    "copy@M,contiguous@M,bitwise_and@M"
)


def run(cmd, **kwargs):
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


def kill_old() -> None:
    for pattern in ("ntpack-full-a1.py", "run_task.py"):
        try:
            subprocess.run(["pkill", "-9", "-f", pattern], check=False)
        except FileNotFoundError:
            pass
    time.sleep(2)


def alive() -> list[str]:
    try:
        out = run(["pgrep", "-af", "run_task.py"]).stdout
    except FileNotFoundError:
        return []
    return [line for line in out.splitlines() if line.strip()]


def tail(path: Path, lines: int = 25) -> str:
    if not path.exists():
        return "<no log>"
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(text[-lines:])


def progress(path: Path) -> str:
    if not path.exists():
        return "not started"
    last = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "[manifest" in line:
            continue
        match = re.search(r"\[(\d+)/(\d+)\].*?eta=(\d+)s", line)
        if match:
            last = f"{match.group(1)}/{match.group(2)} eta={match.group(3)}s"
    return last or "starting"


def card_dirs(card: int) -> tuple[str, str]:
    return f"/data/ntpack-full-card{card}", f"/data/ntbench/cache-full-card{card}"


def base_env(card: int, total: int, py: str, ntops: str, exclude: str = "") -> dict:
    base, cache = card_dirs(card)
    env = dict(os.environ)
    env.update(
        {
            "NT_CARD": str(card),
            "NT_TOTAL": str(total),
            "NT_DIR": base,
            "NT_CACHE": cache,
            "NT_OUT": str(DEFAULT_ROOT),
            "NINETOOTHED_REPO": base,
            "NINETOOTHED_CACHE_DIR": cache,
            "NINETOOTHED_PLATFORM": env.get("NINETOOTHED_PLATFORM", "ascend-910b2c"),
            "ASCEND_RT_VISIBLE_DEVICES": str(card),
            "NTOPS_REPO": env.get("NTOPS_REPO", ntops),
            "PYTHONUTF8": "1",
        }
    )
    if exclude:
        env["NT_EXCLUDE_IDS"] = exclude
    else:
        env.pop("NT_EXCLUDE_IDS", None)
    # 清掉 shell 里可能残留的过滤/编译开关，避免全量被悄悄裁掉
    for key in (
        "NT_IDS", "NT_COMPILE_ONLY", "NT_LIMIT", "NT_ONLY",
        "NINETOOTHED_ASCENDC_BITWISE",
        "NINETOOTHED_ASCENDC_LAYOUT",
        "NINETOOTHED_ASCENDC_MATMUL_EPI_VEC",
    ):
        env.pop(key, None)
    return env


def preflight(py: str, part: Path, ntops: str) -> None:
    if not Path(py).exists():
        raise SystemExit(f"Python 不存在：{py}")
    if not part.exists():
        raise SystemExit(f"缺少源码分片：{part}")
    if not Path(ntops).exists():
        raise SystemExit(f"语料不存在：{ntops}")
    check = run(
        [py, "-c", "import torch, torch_npu; print(torch.__version__)"],
        timeout=120,
    )
    if check.returncode:
        raise SystemExit(f"torch/torch_npu 不可用：\n{check.stdout}\n{check.stderr}")
    print(f"[preflight] python={py} torch={check.stdout.strip()}", flush=True)
    try:
        smi = run(["npu-smi", "info"], timeout=30)
    except FileNotFoundError:
        print("[preflight] npu-smi 不存在，跳过设备列表", flush=True)
        return
    if smi.returncode == 0:
        print("\n".join(smi.stdout.splitlines()[:18]), flush=True)


def prepare(total: int, py: str, part: Path, ntops: str) -> Path:
    env = base_env(0, total, py, ntops)
    env["NT_PREPARE"] = "1"
    log = Path("/data/prepare.log")
    with log.open("w", encoding="utf-8") as handle:
        code = subprocess.run(
            [py, "-u", str(part)],
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        ).returncode
    if code:
        raise SystemExit(f"prepare 失败，见 {log}\n{tail(log, 30)}")
    manifest = Path(card_dirs(0)[0]) / "bench" / "manifest.json"
    if not manifest.exists():
        raise SystemExit(f"prepare 后仍无 manifest：{manifest}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    cells = len(data.get("cells") or [])
    print(f"[prepare] manifest cells={cells} -> {manifest}", flush=True)
    if cells != 2984:
        raise SystemExit(f"manifest cells={cells}，应为 2984")
    return manifest


def run_phase1(py: str, ntops: str, representative: str) -> Path:
    """第一批：代表算子，单卡跑，error=0 才继续。"""
    base, _ = card_dirs(0)
    env = base_env(0, 4, py, ntops)
    env["NINETOOTHED_CACHE_DIR"] = "/data/ntbench/cache-phase1"
    out = DEFAULT_ROOT / "phase1"
    command = [
        py,
        "-u",
        str(Path(base) / "bench" / "run_task.py"),
        "--profile",
        "validated",
        "--ids",
        representative,
        "--out",
        str(out),
        "--fair",
        "--warmup",
        "1",
        "--iters",
        "3",
    ]
    print("[phase1] " + representative, flush=True)
    print("[phase1] " + " ".join(command), flush=True)
    code = subprocess.run(command, env=env).returncode
    path = out / "ascend-910b2c.json"
    if code or not path.exists():
        raise SystemExit(f"phase1 失败，见 {out}")
    summary = json.loads(path.read_text(encoding="utf-8")).get("summary") or {}
    print(f"[phase1] {summary}", flush=True)
    if summary.get("error"):
        raise SystemExit("phase1 有 error，停止，不跑第二批")
    return path


def smoke(py: str, ntops: str) -> None:
    base, _ = card_dirs(0)
    env = base_env(0, 4, py, ntops)
    env["NINETOOTHED_CACHE_DIR"] = "/data/ntbench/cache-smoke"
    out = Path("/data/ntbench/results-full/smoke")
    command = [
        py,
        "-u",
        str(Path(base) / "bench" / "run_task.py"),
        "--profile",
        "validated",
        "--limit",
        "3",
        "--out",
        str(out),
        "--warmup",
        "1",
        "--iters",
        "2",
    ]
    print("[smoke] " + " ".join(command), flush=True)
    code = subprocess.run(command, env=env).returncode
    if code:
        raise SystemExit("smoke 失败")
    data = json.loads((out / "ascend-910b2c.json").read_text(encoding="utf-8"))
    summary = data.get("summary") or {}
    print(f"[smoke] {summary}", flush=True)
    if summary.get("error"):
        raise SystemExit("smoke 有 error")


def launch(
    card: int, total: int, py: str, part: Path, ntops: str, exclude: str = ""
) -> subprocess.Popen:
    env = base_env(card, total, py, ntops, exclude)
    log_path = Path(f"/data/card{card}.log")
    log = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [py, "-u", str(part)],
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    process._log = log  # type: ignore[attr-defined]
    return process


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--py", default=DEFAULT_PY)
    parser.add_argument("--parts", default=str(DEFAULT_PARTS))
    parser.add_argument("--part-name", default="ntpack-full-a1.py")
    parser.add_argument("--ntops", default=DEFAULT_NTOPS)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--kill", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--no-smoke", action="store_true")
    parser.add_argument("--representative", default=REPRESENTATIVE)
    parser.add_argument("--no-two-phase", action="store_true")
    parser.add_argument("--phase1-only", action="store_true")
    parser.add_argument("--skip-phase1", action="store_true")
    parser.add_argument("--no-kill", action="store_true")
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--card-timeout", type=int, default=90 * 60)
    args = parser.parse_args()

    total = max(1, args.total)
    concurrency = max(1, min(args.concurrency, total))
    part = Path(args.parts) / args.part_name

    if args.kill:
        kill_old()
        print("killed")
        return 0

    if args.status:
        for line in alive():
            print(line)
        for card in range(total):
            print(f"card{card}: {progress(Path(f'/data/card{card}.log'))}")
        return 0

    if args.dry_run:
        sizes = [len(range(card, 2984, total)) for card in range(total)]
        print(f"total={total} concurrency={concurrency} py={args.py}")
        print(f"parts={part} cells_per_card={sizes[:4]}... sum={sum(sizes)}")
        print(f"root={DEFAULT_ROOT} shared_manifest={SHARED_MANIFEST}")
        print(f"two_phase={not args.no_two_phase} representative={args.representative}")
        if not args.no_two_phase:
            batch2 = 2984 - len([x for x in args.representative.split(',') if x.strip()])
            sizes2 = [len(range(card, batch2, total)) for card in range(total)]
            print(f"batch1={2984 - batch2} batch2={batch2} "
                  f"batch2_per_card={sizes2[:4]}... sum={sum(sizes2)}")
        return 0

    preflight(args.py, part, args.ntops)
    if not args.no_kill:
        kill_old()
        still = alive()
        if still:
            raise SystemExit("旧进程未清：\n" + "\n".join(still))

    prepare(total, args.py, part, args.ntops)
    if args.prepare_only:
        return 0

    phase1_path: Path | None = None
    exclude = ""
    if not args.no_two_phase:
        if args.skip_phase1:
            phase1_path = DEFAULT_ROOT / "phase1" / "ascend-910b2c.json"

            if not phase1_path.exists():
                raise SystemExit(f"--skip-phase1 但找不到 {phase1_path}")
            print(f"[phase1] 复用 {phase1_path}", flush=True)
        else:
            phase1_path = run_phase1(args.py, args.ntops, args.representative)
            if args.phase1_only:
                return 0
        exclude = args.representative
    elif not args.no_smoke:
        smoke(args.py, args.ntops)

    pending = list(range(total))
    running: dict[int, tuple[subprocess.Popen, float]] = {}
    failed: set[int] = set()
    started_at = time.time()
    last_report = 0.0

    while pending or running:
        while pending and len(running) < concurrency:
            card = pending.pop(0)
            process = launch(card, total, args.py, part, args.ntops, exclude)
            running[card] = (process, time.time())
            print(f"[start] card{card} pid={process.pid} "
                  f"running={len(running)}/{concurrency}", flush=True)

        for card, (process, started) in list(running.items()):
            code = process.poll()
            if code is not None:
                log = getattr(process, "_log", None)
                if log:
                    log.close()
                del running[card]
                if code:
                    failed.add(card)
                    print(f"\n[FAIL] card{card} rc={code}", flush=True)
                    print(tail(Path(f"/data/card{card}.log"), 30), flush=True)
                else:
                    print(f"[done] card{card}", flush=True)
            elif time.time() - started > args.card_timeout:
                process.kill()
                failed.add(card)
                print(f"[TIMEOUT] card{card} > {args.card_timeout}s", flush=True)
                del running[card]

        now = time.time()
        if now - last_report > 60:
            last_report = now
            print(f"--- {now - started_at:.0f}s  running={sorted(running)} "
                  f"pending={len(pending)} failed={sorted(failed)} ---", flush=True)
            for card in sorted(running):
                print(f"card{card}: {progress(Path(f'/data/card{card}.log'))}", flush=True)
        time.sleep(max(2, args.interval))

    files = [
        DEFAULT_ROOT / f"card{card}" / "ascend-910b2c.json" for card in range(total)
    ]
    if phase1_path is not None and phase1_path.exists():
        files.insert(0, phase1_path)
    missing = [str(path) for path in files if not path.exists()]
    print(f"[finish] failed={sorted(failed)} missing={len(missing)}", flush=True)
    if missing:
        print("MISSING:", *missing, sep="\n", flush=True)
        return 1
    if args.no_merge:
        return 0

    merge = Path(card_dirs(0)[0]) / "bench" / "merge_shards.py"
    out = DEFAULT_ROOT / "ascend-910b2c.json"
    command = [
        sys.executable,
        str(merge),
        "--inputs",
        ",".join(str(path) for path in files),
        "--out",
        str(out),
    ]
    print("[merge] " + " ".join(command), flush=True)
    subprocess.run(command, check=True)
    data = json.loads(out.read_text(encoding="utf-8"))
    print(json.dumps(data["summary"], ensure_ascii=False, indent=1), flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
