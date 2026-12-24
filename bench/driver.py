"""driver：自愈的实验调度器——动态队列 + 自适应分块 + 超时 + 健康探针 + 毒点隔离。

为什么有它（2026-12-12 真机事故的复盘）：
- 一个 cell 打挂设备后，同一进程里**后面所有 cell** 都以同一条
  ``AclrtSynchronizeDeviceWithTimeout`` 失败；有人把 1298 条 error 当成了 1298 个 bug；
- 卡 2 卡在某个 fused 算子上（Python 侧自旋）时，四卡按固定分片跑，整张卡的 1/4 进度停摆；
- 重跑全靠临时脚本 + 手工写 id；每轮换一个新目录，无法断点续跑。

本模块把 12-12 手工摸出来的协议固化成一条命令：

1. **动态队列**：所有卡从同一个待办队列里取块（不再固定分片），一张卡卡住不影响其余卡；
2. **逐 cell 落盘**：交给 ``bench/journal.py``，崩溃最多丢当前 cell；
3. **自适应分块**：默认 25 个一块；某块失败后该卡块长减半（下限 1），成功后再放大，直到把
   毒点孤立到"单 cell 块"；
4. **超时**：块超时先发 ``SIGABRT``（子进程设了 ``PYTHONFAULTHANDLER=1``，会把各线程栈
   打进块日志），宽限后再 ``SIGKILL`` 整个进程组；
5. **健康探针**：块前跑一次 ``torch.randn + synchronize``，设备不健康就别再浪费下一个块，
   等待/重试后该卡退出，剩余 id 由其它卡继续吃；
6. **毒点隔离**：某 id 连续作为"块内第一个未落结论的 cell"失败 N 次 → 进隔离名单
   （``quarantine.txt``），不再阻塞主流程，由 ``rollup`` 单独列出；
7. **断点续跑**：启动时把已有 journal 里"有结论"的 id 全剔掉；重复运行是幂等的。

它是纯 Python 标准库，不 import torch；子进程（``bench/run_task.py``）才需要设备环境。

用法（设备上）：

    python -m bench.driver --profile all-on --out /data/ntbench/results-allon-v2 \\
        --base-pattern /data/ntpack-full-card{card} \\
        --cache-pattern /data/ntbench/cache-{profile}-card{card} \\
        --cards 4 --chunk 25 --timeout 900

离线自测（不碰设备）：

    python bench/selftest.py
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import journal as journal_mod

SETTLED = set(journal_mod.SETTLED_KINDS)

#: 默认探针：能跑通 randn 才算设备可用（12-12 实测这台机器四卡 randn 都正常，
#: 所以"探针失败"是真的设备/驱动问题，不是探针写错）。
DEFAULT_PROBE = (
    "import torch, torch_npu;"
    "a = torch.randn(64, device='npu:0');"
    "b = torch.empty(64, device='npu:0').normal_();"
    "torch.npu.synchronize();"
    "print('ok', float(a.mean()), float(b.mean()))"
)

#: MTT S4000 / MUSA 的探针（torch_musa 必须先 import 才会暴露 torch.musa）。
MUSA_PROBE = (
    "import torch, torch_musa;"
    "a = torch.randn(64, device='musa:0');"
    "b = torch.empty(64, device='musa:0').normal_();"
    "torch.musa.synchronize();"
    "print('ok', float(a.mean()), float(b.mean()))"
)

#: CUDA-compatible Iluvatar/CoreX 的探针。
CUDA_PROBE = (
    "import torch;"
    "a = torch.randn(64, device='cuda:0');"
    "b = torch.empty(64, device='cuda:0').normal_();"
    "torch.cuda.synchronize();"
    "print('ok', float(a.mean()), float(b.mean()))"
)


# ------------------------------------------------------------------ scheduler


class Scheduler:
    """块调度状态机（纯逻辑，可在 selftest 里不碰设备地测）。"""

    def __init__(
        self,
        ids: list[str],
        *,
        chunk: int = 25,
        chunk_min: int = 1,
        chunk_max: int = 50,
        max_attempts: int = 2,
    ) -> None:
        self.pending: deque[str] = deque(ids)
        self.chunk = max(chunk_min, chunk)
        self.chunk_min = max(1, chunk_min)
        self.chunk_max = max(self.chunk, chunk_max)
        self.max_attempts = max(1, max_attempts)
        self.active = 0
        self.attempts: Counter[str] = Counter()
        self.quarantined: list[str] = []
        self.sizes: dict[int, int] = {}
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)

    def size_for(self, card: int) -> int:
        with self.lock:
            return self.sizes.get(card, self.chunk)

    def take(self, card: int) -> list[str] | None:
        """取一块；返回 None 表示"队列空且没有在跑的块"（该卡可以收工）。"""
        with self.cond:
            while not self.pending:
                if self.active == 0:
                    return None
                self.cond.wait(timeout=1.0)
            size = min(self.sizes.get(card, self.chunk), len(self.pending))
            ids = [self.pending.popleft() for _ in range(size)]
            self.active += 1
            return ids

    def finish(self, card: int, ids: list[str], failing: list[str]) -> dict[str, Any]:
        """收尾一块。``failing`` 是这块里**还没有结论**的 id（按原顺序）。

        只有第一个未落结论的 id 才被记一次"失败尝试"——它才是崩溃位置；
        后面的 id 是连坐受害者，原样回队（并且因为其它卡也能取，不再绑死一张卡）。
        """
        with self.lock:
            self.active -= 1
            info: dict[str, Any] = {"chunk_size": len(ids), "failing": len(failing)}
            if failing:
                self.sizes[card] = max(self.chunk_min, len(ids) // 2)
                suspect = failing[0]
                self.attempts[suspect] += 1
                if self.attempts[suspect] >= self.max_attempts:
                    if suspect not in self.quarantined:
                        self.quarantined.append(suspect)
                    info["quarantined"] = suspect
                    self.pending.extend(failing[1:])
                else:
                    info["suspect"] = suspect
                    self.pending.extend(failing)
            else:
                self.sizes[card] = min(self.chunk_max, max(self.chunk_min, (len(ids) * 3) // 2))
            self.cond.notify_all()
            return info

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "pending": len(self.pending),
                "active": self.active,
                "quarantined": list(self.quarantined),
                "attempts": dict(self.attempts),
                "sizes": dict(self.sizes),
            }


# ------------------------------------------------------------------ runner


@dataclass
class Config:
    profile: str = "all-on"
    out: Path = Path("/data/ntbench/results-v2")
    manifest: Path = Path("/data/ntpack-full-card0/bench/manifest.json")
    cards: int = 4
    devices: str = "0,1,2,3"
    base_pattern: str = "/data/ntpack-full-card{card}"
    cache_pattern: str = "/data/ntbench/cache-{profile}-card{card}"
    ntops_repo: str = "/data/ntops.lab"
    platform: str = "ascend-910b2c"
    backend: str = "ascendc"
    python: str = sys.executable
    fair: bool = True
    warmup: int = 2
    iters: int = 8
    compile_only: bool = False
    chunk: int = 25
    chunk_min: int = 1
    chunk_max: int = 50
    timeout: float = 900.0
    max_attempts: int = 2
    probe: bool = True
    probe_every: int = 1
    probe_retries: int = 2
    probe_wait: float = 30.0
    probe_timeout: float = 120.0
    max_seconds: float = 0.0
    env: dict[str, str] = field(default_factory=dict)
    set: list[str] = field(default_factory=list)
    from_paths: list[str] = field(default_factory=list)
    ids: str = ""
    exclude_ids: str = ""
    limit: int = 0


def card_env(cfg: Config, card: int) -> dict[str, str]:
    base = cfg.base_pattern.format(card=card)
    cache = cfg.cache_pattern.format(card=card, profile=cfg.profile)
    env = dict(os.environ)
    env.update(
        {
            "NT_CARD": str(card),
            "NT_TOTAL": str(cfg.cards),
            "NT_DIR": base,
            "NT_CACHE": cache,
            "NT_OUT": str(cfg.out),
            "NINETOOTHED_REPO": base,
            "NINETOOTHED_CACHE_DIR": cache,
            "NINETOOTHED_PLATFORM": cfg.platform,
            "NINETOOTHED_BACKEND": cfg.backend,
            "NTOPS_REPO": cfg.ntops_repo,
            "PYTHONUTF8": "1",
            # 超时时 driver 先发 SIGABRT；没有这个只会得到 "Aborted"，拿不到 Python 栈
            "PYTHONFAULTHANDLER": "1",
        }
    )
    devices = [item.strip() for item in cfg.devices.split(",") if item.strip()]
    if cfg.platform.startswith("moore-threads"):
        env["NT_DEVICE"] = "musa"
        env["NT_PLATFORM"] = cfg.platform
        if devices:
            env["MUSA_VISIBLE_DEVICES"] = devices[card % len(devices)]
            # torch_musa also exposes the CUDA-compatible visibility variable.
            env["CUDA_VISIBLE_DEVICES"] = devices[card % len(devices)]
    elif cfg.platform.startswith("iluvatar"):
        env["NT_DEVICE"] = "cuda"
        env["NT_PLATFORM"] = cfg.platform
        if devices:
            env["CUDA_VISIBLE_DEVICES"] = devices[card % len(devices)]
    elif devices:
        env["ASCEND_RT_VISIBLE_DEVICES"] = devices[card % len(devices)]
    env.update(cfg.env)
    return env


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        if os.name != "nt":
            os.killpg(os.getpgid(proc.pid), sig)
        else:
            proc.kill()
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


def _run_chunk(cfg: Config, card: int, ids: list[str], seq: int) -> dict[str, Any]:
    base = Path(cfg.base_pattern.format(card=card))
    script = base / "bench" / "run_task.py"
    journal = cfg.out / "journal" / f"card{card}.jsonl"
    out_dir = cfg.out / f"card{card}" / f"chunk-{seq:04d}"
    log_path = cfg.out / "logs" / f"card{card}-{seq:04d}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    argv = [
        cfg.python, "-u", str(script),
        "--profile", cfg.profile,
        "--ids", ",".join(ids),
        "--out", str(out_dir),
        "--journal", str(journal),
        "--warmup", str(cfg.warmup),
        "--iters", str(cfg.iters),
    ]
    if cfg.fair:
        argv.append("--fair")
    if cfg.compile_only:
        argv.append("--compile-only")
    for item in cfg.set:
        argv += ["--set", item]

    started = time.time()
    with open(log_path, "w", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            argv,
            env=card_env(cfg, card),
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
        )
        try:
            rc: Any = proc.wait(timeout=cfg.timeout if cfg.timeout > 0 else None)
        except subprocess.TimeoutExpired:
            _signal_group(proc, signal.SIGABRT)  # 先要栈（faulthandler）
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                _signal_group(proc, signal.SIGKILL)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            rc = "timeout"
    return {"card": card, "seq": seq, "n": len(ids), "rc": rc, "log": str(log_path), "seconds": round(time.time() - started, 1)}


def _probe(cfg: Config, card: int) -> bool:
    if cfg.platform.startswith("moore-threads"):
        probe = MUSA_PROBE
    elif cfg.platform.startswith("iluvatar"):
        probe = CUDA_PROBE
    else:
        probe = DEFAULT_PROBE
    argv = [cfg.python, "-c", probe]
    try:
        done = subprocess.run(
            argv,
            env=card_env(cfg, card),
            capture_output=True,
            text=True,
            timeout=cfg.probe_timeout,
        )
    except Exception:  # noqa: BLE001
        return False
    return done.returncode == 0 and "ok" in (done.stdout or "")


# ------------------------------------------------------------------ worker


def worker(
    card: int,
    scheduler: Scheduler,
    *,
    run_job: Callable[[int, list[str], int], Any],
    records_of: Callable[[], dict[str, dict[str, Any]]],
    probe: Callable[[], bool] | None = None,
    cfg: Config | None = None,
    started_at: float = 0.0,
    print_lock: threading.Lock | None = None,
) -> dict[str, Any]:
    """一张卡的工作循环。``run_job`` 返回非 0 / "timeout" 都算"块失败"。"""
    lock = print_lock or threading.Lock()
    seq = 0
    chunks = 0
    failed_chunks = 0
    unhealthy = False
    probe_every = max(1, cfg.probe_every) if cfg else 1

    def say(line: str) -> None:
        with lock:
            print(line, flush=True)

    while True:
        if cfg and cfg.max_seconds and (time.time() - started_at) > cfg.max_seconds:
            say(f"[driver] card{card} 达到总时限，退出（剩余 id 留给其它卡）")
            break

        if probe is not None and cfg is not None:
            if seq % probe_every == 0 or failed_chunks:
                ok = probe()
                if not ok:
                    recovered = False
                    for attempt in range(max(1, cfg.probe_retries)):
                        time.sleep(max(0.0, cfg.probe_wait))
                        if probe():
                            recovered = True
                            break
                    if not recovered:
                        unhealthy = True
                        say(f"[driver] card{card} 健康探针连续失败 → 该卡退出")
                        break

        ids = scheduler.take(card)
        if ids is None:
            break
        seq += 1
        chunks += 1
        result = run_job(card, ids, seq)
        rc = result.get("rc") if isinstance(result, dict) else result
        records = records_of()
        settled_now = {i for i in ids if i in records and str(records[i].get("status") or "") in SETTLED}
        failing = [i for i in ids if i not in settled_now]
        info = scheduler.finish(card, ids, failing)
        if failing:
            failed_chunks += 1
        snap = scheduler.snapshot()
        say(
            f"[driver] card{card} #{seq:04d} n={len(ids)} rc={rc} ok={len(settled_now)} "
            f"suspect={info.get('suspect', '-')} quarantine={info.get('quarantined', '-')} "
            f"pending={snap['pending']} size={snap['sizes'].get(card, '?')} "
            f"elapsed={result.get('seconds') if isinstance(result, dict) else '?'}s"
        )

    return {"card": card, "chunks": chunks, "failed_chunks": failed_chunks, "unhealthy": unhealthy}


# ------------------------------------------------------------------ planning


def _load_ids(cfg: Config) -> list[str]:
    data = json.loads(Path(cfg.manifest).read_text(encoding="utf-8"))
    cells = data.get("cells") or []
    ids = [item["id"] for item in cells if isinstance(item, dict) and item.get("id")]
    if cfg.ids:
        wanted = [item.strip() for item in cfg.ids.split(",") if item.strip()]
        known = set(ids)
        missing = [item for item in wanted if item not in known]
        if missing:
            print(f"[driver] 这些 id 不在 manifest 里，忽略：{missing[:5]}", flush=True)
        ids = [item for item in ids if item in set(wanted)]
    if cfg.exclude_ids:
        blocked = {item.strip() for item in cfg.exclude_ids.split(",") if item.strip()}
        ids = [item for item in ids if item not in blocked]
    if cfg.limit:
        ids = ids[: cfg.limit]
    return ids


def existing_records(cfg: Config) -> dict[str, dict[str, Any]]:
    """合并 out/journal、out 下的旧结果 JSON（含 --from 指定的目录）。"""
    roots: list[Path] = [cfg.out]
    roots.extend(Path(item) for item in cfg.from_paths)
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        files.extend(sorted(root.rglob("*.jsonl")))
        files.extend(sorted(root.rglob("*.json")))
    files = [path for path in files if path.name != "run.json" and path.name != "state.json"]
    _, records = journal_mod.load(files)
    return records


def plan(cfg: Config) -> dict[str, Any]:
    ids = _load_ids(cfg)
    records = existing_records(cfg)
    done = journal_mod.settled(records)
    quarantine_file = cfg.out / "quarantine.txt"
    quarantined: list[str] = []
    if quarantine_file.is_file():
        quarantined = [line.strip() for line in quarantine_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    blocked = done | set(quarantined)
    todo = [item for item in ids if item not in blocked]
    return {
        "ids": ids,
        "todo": todo,
        "settled": len([item for item in ids if item in done]),
        "quarantined": quarantined,
        "records": len(records),
    }


def drive(cfg: Config, *, run_job: Callable[[int, list[str], int], Any] | None = None,
          probe: Callable[[int], bool] | None = None, dry_run: bool = False) -> dict[str, Any]:
    cfg.out.mkdir(parents=True, exist_ok=True)
    info = plan(cfg)
    todo = info["todo"]
    print(
        f"[driver] profile={cfg.profile} ids={len(info['ids'])} 已结算={info['settled']} "
        f"隔离={len(info['quarantined'])} 待跑={len(todo)}",
        flush=True,
    )
    if dry_run or not todo:
        return {"todo": len(todo), "settled": info["settled"], "quarantined": info["quarantined"]}

    scheduler = Scheduler(
        todo,
        chunk=cfg.chunk,
        chunk_min=cfg.chunk_min,
        chunk_max=cfg.chunk_max,
        max_attempts=cfg.max_attempts,
    )
    started_at = time.time()
    jobs = run_job or (lambda card, ids, seq: _run_chunk(cfg, card, ids, seq))
    prober = probe or ((lambda card: _probe(cfg, card)) if cfg.probe else None)
    print_lock = threading.Lock()
    state_file = cfg.out / "state.json"
    quarantine_file = cfg.out / "quarantine.txt"

    def records_reader(card: int) -> Callable[[], dict[str, dict[str, Any]]]:
        journal_file = cfg.out / "journal" / f"card{card}.jsonl"

        def read() -> dict[str, dict[str, Any]]:
            _, records = journal_mod.load([journal_file])
            return records

        return read

    header = {
        "schema": "ntbench-driver/1",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "profile": cfg.profile,
        "argv": sys.argv,
        "cards": cfg.cards,
        "devices": cfg.devices,
        "base_pattern": cfg.base_pattern,
        "cache_pattern": cfg.cache_pattern,
        "fair": cfg.fair,
        "warmup": cfg.warmup,
        "iters": cfg.iters,
        "compile_only": cfg.compile_only,
        "set": list(cfg.set),
        "env": dict(cfg.env),
        "provenance": journal_mod.provenance(
            Path(__file__).resolve().parents[1], profile=cfg.profile
        ),
    }
    journal_mod.write_json(cfg.out / "run.json", header)

    threads: list[threading.Thread] = []
    results: list[dict[str, Any]] = []
    for card in range(cfg.cards):
        def target(card: int = card) -> None:
            results.append(
                worker(
                    card,
                    scheduler,
                    run_job=jobs,
                    records_of=records_reader(card),
                    probe=(lambda card=card: prober(card)) if prober is not None else None,
                    cfg=cfg,
                    started_at=started_at,
                    print_lock=print_lock,
                )
            )

        thread = threading.Thread(target=target, name=f"card{card}", daemon=True)
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    for item in results:
        if item.get("unhealthy"):
            print(f"[driver] card{item['card']} 设备不健康，已退出", flush=True)

    snap = scheduler.snapshot()
    remaining = list(scheduler.pending)
    quarantine_file.write_text("\n".join(snap["quarantined"]) + ("\n" if snap["quarantined"] else ""), encoding="utf-8")
    (cfg.out / "remaining_ids.txt").write_text("\n".join(remaining), encoding="utf-8")
    final = {
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_s": round(time.time() - started_at, 1),
        "remaining": len(remaining),
        "quarantined": snap["quarantined"],
        "workers": results,
    }
    journal_mod.write_json(state_file, final)
    print(
        f"[driver] 结束：remaining={len(remaining)} quarantined={len(snap['quarantined'])} "
        f"elapsed={final['elapsed_s']}s",
        flush=True,
    )
    return final


# ------------------------------------------------------------------ cli


def build_config(argv: list[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description="自愈的实验调度器（ntbench v2）")
    from .profiles import PROFILES

    parser.add_argument("--profile", default="all-on", choices=tuple(sorted(PROFILES)))
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--cards", type=int, default=4)
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--base-pattern", default="/data/ntpack-full-card{card}")
    parser.add_argument("--cache-pattern", default="/data/ntbench/cache-{profile}-card{card}")
    parser.add_argument("--ntops-repo", default="/data/ntops.lab")
    parser.add_argument("--platform", default="ascend-910b2c")
    parser.add_argument("--backend", default="ascendc")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--no-fair", dest="fair", action="store_false")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--chunk-min", type=int, default=1)
    parser.add_argument("--chunk-max", type=int, default=50)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--no-probe", dest="probe", action="store_false")
    parser.add_argument("--probe-every", type=int, default=1)
    parser.add_argument("--probe-retries", type=int, default=2)
    parser.add_argument("--probe-wait", type=float, default=30.0)
    parser.add_argument("--probe-timeout", type=float, default=120.0)
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--from", dest="from_paths", action="append", default=[], metavar="DIR")
    parser.add_argument("--ids", default="")
    parser.add_argument("--ids-file", default="", help="每行一个 cell id（或逗号分隔），与 --ids 合并")
    parser.add_argument("--exclude-ids", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-config", default="", help="从 JSON 文件读配置（命令行再覆盖）")
    args = parser.parse_args(argv)

    values = vars(args).copy()
    json_config = values.pop("json_config")
    dry_run = values.pop("dry_run")
    env_items = values.pop("env")
    ids_file = values.pop("ids_file")
    env: dict[str, str] = {}
    if json_config:
        payload = json.loads(Path(json_config).read_text(encoding="utf-8"))
        for key, value in payload.items():
            if key == "env":
                env.update(value)
            elif key in values:
                values[key] = value
    for item in env_items:
        if "=" not in item:
            raise SystemExit(f"--env 需要 KEY=VALUE，收到 {item!r}")
        key, value = item.split("=", 1)
        env[key] = value
    if ids_file:
        tokens: list[str] = []
        for line in Path(ids_file).read_text(encoding="utf-8").splitlines():
            for item in line.split(","):
                item = item.strip()
                if item:
                    tokens.append(item)
        existing = [item.strip() for item in str(values.get("ids") or "").split(",") if item.strip()]
        values["ids"] = ",".join(dict.fromkeys(existing + tokens))
    values["env"] = env
    if values.get("out"):
        values["out"] = Path(values["out"])
    if not values.get("manifest"):
        values["manifest"] = Path(
            Path(values["base_pattern"].format(card=0)) / "bench" / "manifest.json"
        )
    else:
        values["manifest"] = Path(values["manifest"])
    cfg = Config(**{key: value for key, value in values.items() if key in Config.__dataclass_fields__})
    cfg._dry_run = dry_run  # type: ignore[attr-defined]
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser_dry = argparse.ArgumentParser(add_help=False)
    parser_dry.add_argument("--dry-run", action="store_true")
    dry_run = parser_dry.parse_known_args(argv)[0].dry_run
    cfg = build_config(argv)
    drive(cfg, dry_run=dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "Config",
    "Scheduler",
    "build_config",
    "card_env",
    "drive",
    "existing_records",
    "main",
    "plan",
    "worker",
]
