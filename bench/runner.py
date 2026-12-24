"""runner：在同一份 manifest 上跑「九齿产物 vs torch 基线」，逐测点落 JSON。

用法（平台节点上）：
    NINETOOTHED_PLATFORM=ascend-910b2c python -m bench.cli run \
        --manifest bench/manifest.json --platform ascend-910b2c --device npu \
        --out results/ascend-910b2c

    # NVIDIA 基准（只测 torch，不跑九齿）
    python -m bench.cli run --manifest bench/manifest.json --platform nvidia-rtx4090 \
        --device cuda --torch-only --out bench/baseline/nvidia-rtx4090

计法：
- latency：逐调用打 events（无 events 则墙钟+同步），取 p50/p90；
- throughput：连续 N 次只同步一次，总时长 / N（去掉同步噪声）；
- compile：首次调用单独计时，不计入性能，但记录下来（证明不是缓存作弊）。
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import json
import os
import platform as host_platform
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import journal as journal_mod
from . import manifest as manifest_mod

# ---------------------------------------------------------------- device


def device_module(device: str) -> Any:
    import torch

    name = device.split(":")[0].lower()
    if name == "musa":
        # torch_musa installs the torch.musa namespace on import.
        try:
            import torch_musa  # noqa: F401
        except Exception:  # noqa: BLE001
            pass
    mapping = {
        "cuda": "cuda",
        "npu": "npu",
        "musa": "musa",
        "xpu": "xpu",
        "gcu": "cuda",
        "mlu": "mlu",
        "cpu": "cpu",
    }
    return getattr(torch, mapping.get(name, name), None)


def sync(device: str) -> None:
    module = device_module(device)
    if module is None or device == "cpu":
        return
    fn = getattr(module, "synchronize", None)
    if fn is not None:
        fn()


def device_name(device: str) -> str:
    module = device_module(device)
    try:
        fn = getattr(module, "get_device_name", None)
        if fn is not None:
            return str(fn(0))
        if device.split(":")[0] == "cpu":
            return host_platform.processor() or "cpu"
        return str(module.current_device())
    except Exception:  # noqa: BLE001
        return "unknown"


def make_events(device: str, count: int) -> list[Any] | None:
    module = device_module(device)
    if module is None or device == "cpu":
        return None
    cls = getattr(module, "Event", None)
    if cls is None:
        return None
    try:
        return [cls(enable_timing=True) for _ in range(count)]
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- comparison


def _max_abs(actual: Any, expected: Any) -> float:
    import torch

    if not isinstance(actual, torch.Tensor) or not isinstance(expected, torch.Tensor):
        return 0.0
    if actual.numel() == 0:
        return 0.0
    diff = (actual.float() - expected.float()).abs()
    finite = torch.isfinite(diff)
    return float(diff[finite].max().item()) if bool(finite.any()) else 0.0


def _same(actual: Any, expected: Any, atol: float, rtol: float) -> tuple[bool, float, str]:
    import torch

    if isinstance(actual, (tuple, list)) or isinstance(expected, (tuple, list)):
        a = list(actual) if isinstance(actual, (tuple, list)) else [actual]
        e = list(expected) if isinstance(expected, (tuple, list)) else [expected]
        if len(a) != len(e):
            return False, float("inf"), "length"
        worst = 0.0
        for x, y in zip(a, e):
            ok, err, note = _same(x, y, atol, rtol)
            worst = max(worst, err)
            if not ok:
                return False, worst, note
        return True, worst, "tuple"

    if isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor):
        if actual.shape != expected.shape:
            return False, float("inf"), f"shape {tuple(actual.shape)} vs {tuple(expected.shape)}"
        if actual.dtype == torch.bool or expected.dtype == torch.bool:
            return bool(torch.equal(actual.bool(), expected.bool())), 0.0, "bool"
        if actual.dtype.is_complex or expected.dtype.is_complex:
            pass
        err = _max_abs(actual, expected)
        try:
            ok = bool(torch.allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=True))
        except Exception:  # noqa: BLE001
            ok = bool(torch.allclose(actual.float(), expected.float(), atol=atol, rtol=rtol, equal_nan=True))
        return ok, err, "tensor"

    return bool(actual == expected), 0.0, "scalar"


def _clone(inputs: Any) -> Any:
    import torch

    if isinstance(inputs, (tuple, list)):
        return [_clone(item) for item in inputs]
    if isinstance(inputs, torch.Tensor):
        return inputs.clone()
    return copy.deepcopy(inputs)


def _error_detail(error: BaseException) -> str:
    """把异常里可用的诊断（编译器 stderr / stdout）拼出来，截到 6 KB。"""
    chunks: list[str] = []

    for label in ("stderr", "output", "stdout"):
        value = getattr(error, label, None)
        if not value:
            continue
        if isinstance(value, bytes):
            value = value.decode("utf-8", "replace")
        text = str(value).strip()
        if text:
            chunks.append(f"[{label}]\n{text}")

    message = str(error)
    if message and not chunks:
        chunks.append(message)

    return "\n".join(chunks)[-6000:]


#: torch_npu 走 CPU 兜底时打印的告警片段（C++ 直接写 fd 2）。
_FALLBACK_MARKERS = (
    "fall back to run on the cpu",
    "not currently supported on the npu",
    "npu_cpu_fallback",
    "not currently supported on the musa",
    "musa_cpu_fallback",
)


def _fallback_hint(text: str) -> str:
    """从捕获到的 stderr 里找 torch 兜底告警；找到就返回那一行（截 240 字）。"""
    for line in (text or "").splitlines():
        lowered = line.lower()
        if any(marker in lowered for marker in _FALLBACK_MARKERS):
            return line.strip()[:240]
    return ""


@contextlib.contextmanager
def _stderr_capture():
    """临时把 fd 2 重定向到临时文件，退出时把内容放进 ``state["text"]``。

    为什么不用 ``contextlib.redirect_stderr``：torch_npu 的告警是 C++ 直接写
    fd 2 的，Python 层的重定向抓不到。任何一步失败都退化成"不捕获"，
    不影响计时和数值判定；捕获到的文本仍会原样写回 stderr（日志不丢）。
    """
    state: dict[str, Any] = {"text": "", "captured": False}
    saved = None
    temporary = None
    try:
        import tempfile

        saved = os.dup(2)
        temporary = tempfile.TemporaryFile()
        os.dup2(temporary.fileno(), 2)
        state["captured"] = True
    except Exception:  # noqa: BLE001
        state["captured"] = False
    try:
        yield state
    finally:
        if state["captured"] and saved is not None and temporary is not None:
            try:
                sys.stderr.flush()
                os.dup2(saved, 2)
            except Exception:  # noqa: BLE001
                pass
            try:
                temporary.seek(0)
                text = temporary.read().decode("utf-8", "replace")
                state["text"] = text
                if text.strip():
                    sys.stderr.write(text)
                    sys.stderr.flush()
            except Exception:  # noqa: BLE001
                pass
            for closer in (temporary.close, lambda: os.close(saved)):
                try:
                    closer()
                except Exception:  # noqa: BLE001
                    pass
        else:
            if temporary is not None:
                try:
                    temporary.close()
                except Exception:  # noqa: BLE001
                    pass
            if saved is not None:
                try:
                    os.close(saved)
                except Exception:  # noqa: BLE001
                    pass


def _nbytes(result: Any) -> int:
    import torch

    if isinstance(result, torch.Tensor):
        return result.numel() * result.element_size()
    total = 0
    if isinstance(result, (tuple, list)):
        for item in result:
            total += _nbytes(item)
    return total


# ---------------------------------------------------------------- measurement


@dataclass
class Timing:
    latency_us: float = float("nan")
    p50_us: float = float("nan")
    p90_us: float = float("nan")
    throughput_us: float = float("nan")
    samples: list[float] = field(default_factory=list)


#: 采样次数上限（默认 30）。设备上想更快出全量数时可 `NT_ITERS_MAX=8`。
_ITERS_MAX = int(os.environ.get("NT_ITERS_MAX", "30"))

#: 预热次数（默认 10）。`NT_WARMUP=2` 可显著缩短全量扫描时间。
_WARMUP = int(os.environ.get("NT_WARMUP", "10"))


def _iters_for(probe_us: float, budget_us: float) -> int:
    if probe_us <= 0:
        return 30
    allowed = budget_us / probe_us
    return int(max(3, min(_ITERS_MAX, allowed)))


def _record_switches(switches: dict[str, str]) -> dict[str, str]:
    """逐测点只存开关值，不重复存 REPO / CACHE 长路径（env.switches 里有完整版）。"""
    return {
        key: value
        for key, value in switches.items()
        if not key.endswith(("_REPO", "_CACHE_DIR"))
    }


def measure(
    fn: Callable[[], Any],
    device: str,
    warmup: int = _WARMUP,
    budget_us: float = 2.0e6,
    prepare: Callable[[], None] | None = None,
) -> Timing:
    """``prepare`` 在每次计时前执行（并在设备上同步），**不计入** events。

    用途：`NT_FAIR_TIMING=1` 时把 ``_clone(inputs)`` 移出计时窗，得到纯调用时间；
    默认 None 保持旧口径（clone 在窗内）。

    **2026-12-12 修正（必须两侧对称）**：prepare 里带 ``sync``，会把设备队列排空，
    于是计时窗从"流水线稳态"变成"每次冷启动"。如果只给 NT 侧加 prepare、torch 侧
    不加，NT 测到的是"冷启动 = 宿主发射 + 内核"，torch 测到的是"流水线稳态 = 内核"，
    差值会被误读成 233–330 µs 的"固定开销"。``run_cell`` 现在给两侧用同一套
    prepare；不变量写在这里，改的人请保持。

    ``throughput_us`` 在 12-12 之前只在 ``prepare is None`` 时计算，导致 fair
    模式下 NT 侧吞吐字段为空、torch 侧有值；现在两侧都按"复用输入、连续发射、
    只同步一次"计算，保持对称。
    """
    out = Timing()

    def call() -> Any:
        if prepare is not None:
            prepare()
            sync(device)
        return fn()

    for _ in range(warmup):
        call()
    sync(device)

    t0 = time.perf_counter()
    call()
    sync(device)
    probe = (time.perf_counter() - t0) * 1e6

    iters = _iters_for(probe, budget_us)
    events = make_events(device, iters * 2)
    if events is not None:
        for index in range(iters):
            if prepare is not None:
                prepare()
                sync(device)
            events[2 * index].record()
            fn()
            events[2 * index + 1].record()
        sync(device)
        samples = [events[2 * i].elapsed_time(events[2 * i + 1]) * 1000.0 for i in range(iters)]
    else:
        samples = []
        for _ in range(iters):
            if prepare is not None:
                prepare()
                sync(device)
            start = time.perf_counter()
            fn()
            sync(device)
            samples.append((time.perf_counter() - start) * 1e6)

    out.samples = [round(value, 3) for value in samples]
    out.latency_us = statistics.fmean(samples)
    out.p50_us = statistics.median(samples)
    ordered = sorted(samples)
    out.p90_us = ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]

    if probe < 5_000:  # 只在便宜算子上量 throughput（两侧同一口径：不做 prepare，复用输入）
        repeat = max(20, min(200, int(budget_us / max(probe, 1.0))))
        start = time.perf_counter()
        for _ in range(repeat):
            fn()
        sync(device)
        out.throughput_us = (time.perf_counter() - start) * 1e6 / repeat
    return out


def _call_compiled(spec: Any, inputs: Any) -> Any:
    return spec.run(*inputs)


def run_cell(
    cell: dict[str, Any],
    device: str,
    torch_only: bool = False,
    nt_only: bool = False,
    switches: dict[str, str] | None = None,
) -> dict[str, Any]:
    import torch

    compile_only = os.environ.get("NT_COMPILE_ONLY", "0") not in ("", "0")
    if compile_only:
        # 只编译：不跑 torch 基线、不比较、不计时；执行一次只为触发编译。
        nt_only = True
        torch_only = False

    record: dict[str, Any] = {
        "id": cell["id"],
        "op": cell["op"],
        "category": cell["category"],
        "bucket": cell["bucket"],
        "recipe": cell.get("recipe"),
        "priority": cell.get("priority"),
        "audit_verdict": cell.get("audit_verdict"),
        "status": "ok",
    }
    if switches:
        record["switches"] = _record_switches(switches)
    spec = importlib.import_module(cell["spec"])
    dtype = getattr(torch, cell.get("dtype", "float32"))
    kwargs = {k: v for k, v in cell["kwargs"].items() if k in cell["params"]}
    if "device" in cell["params"]:
        kwargs["device"] = device
    if "dtype" in cell["params"]:
        kwargs["dtype"] = dtype

    torch.manual_seed(0)
    inputs = spec.make_inputs(**kwargs)
    if not isinstance(inputs, (tuple, list)):
        inputs = (inputs,)
    inputs = list(inputs)
    manual = cell.get("manual")

    reference = None
    fair_timing = os.environ.get("NT_FAIR_TIMING", "0") not in ("", "0")
    if not nt_only:
        torch.manual_seed(0)
        ref_inputs = _clone(inputs)
        torch_kwargs = manifest_mod.manual_run_kwargs(manual, ref_inputs, "torch")
        # 参考值计算时顺手抓 fd 2：torch_npu 的 "fall back to run on the CPU"
        # 是 C++ 打的，只有这样才能自动标出"基线其实是 CPU"（12-12 教训：
        # copysign/fmin 那些 146–222× 的绿灯全是 CPU 兜底）。
        with _stderr_capture() as captured:
            reference = spec.run_pytorch(*ref_inputs, **torch_kwargs)
        sync(device)
        fallback = _fallback_hint(captured.get("text", ""))
        if fallback:
            record["torch_fallback"] = True
            record["torch_fallback_hint"] = fallback
        if fair_timing:
            torch_holder = {"inputs": _clone(ref_inputs)}

            def call_torch() -> Any:
                return spec.run_pytorch(*torch_holder["inputs"], **torch_kwargs)

            def prepare_torch() -> None:
                torch_holder["inputs"] = _clone(ref_inputs)

            torch_timing = measure(call_torch, device, prepare=prepare_torch)
            record["fair_timing"] = True
        else:
            torch_timing = measure(lambda: spec.run_pytorch(*ref_inputs, **torch_kwargs), device)
        record["t_torch_p50_us"] = round(torch_timing.p50_us, 3)
        record["t_torch_p90_us"] = round(torch_timing.p90_us, 3)
        record["t_torch_throughput_us"] = round(torch_timing.throughput_us, 3)
        record["t_torch_samples"] = torch_timing.samples

    if not torch_only:
        run_kwargs = manifest_mod.manual_run_kwargs(manual, inputs, "run")
        run_kwargs.update(manifest_mod.run_extra_kwargs(spec, device, dtype))
        nt_inputs = _clone(inputs)
        start = time.perf_counter()
        actual = spec.run(*nt_inputs, **run_kwargs)
        sync(device)
        record["compile_us"] = round((time.perf_counter() - start) * 1e6, 3)
        actual = spec.run(*_clone(inputs), **run_kwargs)  # 第二次拿到干净输出
        sync(device)

        ok, err, note = True, 0.0, "skip"
        if reference is not None:
            ok, err, note = _same(actual, reference, float(cell.get("atol", 1e-3)), float(cell.get("rtol", 1e-3)))
        record.update({"passed": ok, "max_abs": err, "compare": note})
        record["nbytes_out"] = _nbytes(actual)

        if os.environ.get("NT_COMPILE_ONLY", "0") not in ("", "0"):
            # 只编译不测量：内核已经在上面编译并跑过一次，这里直接收工
            record["status"] = "compiled" if ok else "compiled_mismatch"
            record["compile_only"] = True
            return record

        if fair_timing:
            holder = {"inputs": _clone(inputs)}

            def call() -> Any:
                return spec.run(*holder["inputs"], **run_kwargs)

            def prepare() -> None:
                holder["inputs"] = _clone(inputs)

            timing = measure(call, device, prepare=prepare)
            record["fair_timing"] = True
        else:
            timing = measure(lambda: spec.run(*_clone(inputs), **run_kwargs), device)
        record.update(
            {
                "t_nt_latency_us": round(timing.latency_us, 3),
                "t_nt_p50_us": round(timing.p50_us, 3),
                "t_nt_p90_us": round(timing.p90_us, 3),
                "t_nt_throughput_us": round(timing.throughput_us, 3),
                "t_nt_samples": timing.samples,
            }
        )
        # "ok" 只说明数值对；>5 ms 的 ok 基本都是标量回退（向量路径 L 档也 <1 ms）。
        # 用独立字段标记，不改变 status，避免破坏既有合并/判绿脚本。
        if record.get("t_nt_p50_us") and record["t_nt_p50_us"] > 5_000:
            record["perf_flag"] = "slow_fallback"
        if not ok:
            record["status"] = "mismatch"
    return record


def probe_env(device: str) -> dict[str, Any]:
    """记录环境指纹：型号、显存、驱动、时钟、torch/cuda/cudnn —— 跨机器比较的前提。"""
    import subprocess

    info: dict[str, Any] = {}
    for tool, args in (
        ("nvidia-smi", ["--query-gpu=name,memory.total,clocks.sm,clocks.max.sm,power.draw,temperature.gpu,driver_version",
                        "--format=csv,noheader"]),
        ("npu-smi", ["info"]),
        ("ixsmi", ["info"]),
        ("mx-smi", ["info"]),
        ("mthreads-gmi", []),
    ):
        try:
            done = subprocess.run([tool, *args], capture_output=True, text=True, timeout=15)
            if done.returncode == 0 and done.stdout.strip():
                info[tool] = done.stdout.strip().splitlines()[:6]
        except Exception:  # noqa: BLE001
            continue
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["musa"] = getattr(torch.version, "musa", None)
        info["cudnn"] = torch.backends.cudnn.version() if hasattr(torch.backends, "cudnn") else None
        if device.split(":")[0] == "musa":
            try:
                import torch_musa  # noqa: F401
            except Exception:  # noqa: BLE001
                pass
            if hasattr(torch, "musa") and torch.musa.is_available():
                info["device_count"] = torch.musa.device_count()
        elif device.split(":")[0] != "cpu" and hasattr(torch, "cuda") and torch.cuda.is_available():
            info["device_count"] = torch.cuda.device_count()
    except Exception:  # noqa: BLE001
        pass
    return info


def run(
    manifest_path: str,
    platform: str,
    device: str,
    out_dir: str,
    only: str = "",
    exclude: str = "",
    category: str = "",
    bucket: str = "",
    priority: str = "",
    limit: int = 0,
    shard: str = "",
    torch_only: bool = False,
    nt_only: bool = False,
    quiet: bool = False,
    journal: str = "",
) -> dict[str, Any]:
    manifest = manifest_mod.load(manifest_path)
    manifest_mod.ensure_syspath()
    cells = list(manifest["cells"])
    if only:
        tokens = [item.strip() for item in only.split(",") if item.strip()]
        op_names = {c["op"] for c in cells}
        exact = {t for t in tokens if t in op_names}
        # 名字能对上就精确匹配；对不上才当子串（避免 `--only add` 捞进 addmm/addbmm 一大家族）
        cells = [
            c for c in cells
            if c["op"] in exact or any((t not in op_names) and (t in c["op"]) for t in tokens)
        ]
    if category:
        cells = [c for c in cells if c["category"] == category]
    if bucket:
        cells = [c for c in cells if c["bucket"] == bucket]
    if priority:
        cells = [c for c in cells if c.get("priority") == priority]
    ids = os.environ.get("NT_IDS", "")
    if ids:
        wanted = {item.strip() for item in ids.split(",") if item.strip()}
        found = {c["id"] for c in cells if c["id"] in wanted}
        missing = sorted(wanted - found)
        if missing:
            print(f"[NT_IDS] 未在 manifest 中找到：{missing}", flush=True)
        cells = [c for c in cells if c["id"] in wanted]
    exclude = exclude or os.environ.get("NT_EXCLUDE_IDS", "")
    if exclude:
        blocked = {item.strip() for item in exclude.split(",") if item.strip()}
        cells = [c for c in cells if c["id"] not in blocked]
    if shard:
        index, total = (int(x) for x in shard.split("/"))
        cells = cells[index::total]
    if limit:
        cells = cells[:limit]

    switches = {
        key: os.environ[key]
        for key in sorted(os.environ)
        if key.startswith("NINETOOTHED_")
    }
    switches["NT_PROFILE"] = os.environ.get("NT_PROFILE", "")

    # 逐 cell 追加落盘：崩溃只丢当前 cell（旧版跑完才写 json，崩一次整批全丢）。
    journal_path = journal or os.environ.get("NT_JOURNAL", "")
    journal_file = Path(journal_path) if journal_path else None
    if journal_file is not None:
        journal_mod.append_header(
            journal_file,
            journal_mod.provenance(
                Path(__file__).resolve().parents[1],
                profile=os.environ.get("NT_PROFILE", ""),
                switches=switches,
            ),
        )
        if os.environ.get("NT_RESUME", "1") not in ("0", "", "false", "False"):
            _, previous = journal_mod.load([journal_file])
            done = journal_mod.settled(previous)
            if done:
                before = len(cells)
                cells = [c for c in cells if c["id"] not in done]
                print(
                    f"[journal] 续跑：跳过 {before - len(cells)} 个已有结论的 cell（剩 {len(cells)}）",
                    flush=True,
                )

    env = {
        "platform": platform,
        "device": device,
        "device_name": device_name(device),
        "host": host_platform.node(),
        "torch": __import__("torch").__version__,
        "python": sys.version.split()[0],
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "switches": switches,
        "mode": "torch-only" if torch_only else ("nt-only" if nt_only else "ab"),
        "probe": probe_env(device),
    }

    records: list[dict[str, Any]] = []
    started = time.time()
    total = len(cells)
    def _reclaim() -> None:
        """OOM 后把缓存与垃圾收掉再用。共享卡上这一条能救回大半测点。"""
        import gc

        gc.collect()
        try:
            import torch

            if device.split(":")[0] != "cpu" and hasattr(torch, "cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    for index, cell in enumerate(cells, start=1):
        if index % 200 == 0:
            _reclaim()
        try:
            record = run_cell(cell, device, torch_only=torch_only, nt_only=nt_only, switches=switches)
        except Exception as error:  # noqa: BLE001
            text = f"{type(error).__name__}: {str(error)[:300]}"
            detail = _error_detail(error)
            record = None
            if "out of memory" in text.lower():
                _reclaim()
                try:
                    record = run_cell(cell, device, torch_only=torch_only, nt_only=nt_only, switches=switches)
                    record["retried"] = "oom"
                except Exception as second:  # noqa: BLE001
                    text = f"{type(second).__name__}: {str(second)[:300]}"
                    detail = _error_detail(second)
                    record = None
            if record is None:
                record = {
                    "id": cell["id"],
                    "op": cell["op"],
                    "category": cell["category"],
                    "bucket": cell["bucket"],
                    "status": "error",
                    "error": text,
                    "error_detail": detail,
                    "switches": _record_switches(switches),
                }
                _reclaim()
        records.append(record)
        if journal_file is not None:
            journal_mod.append(journal_file, record)
        if not quiet and (index % 25 == 0 or index == total):
            elapsed = time.time() - started
            eta = elapsed / index * (total - index)
            print(f"[{index}/{total}] {cell['id']} elapsed={elapsed:.0f}s eta={eta:.0f}s", flush=True)

    summary = {
        "cells": len(records),
        "ok": sum(1 for r in records if r["status"] == "ok"),
        "mismatch": sum(1 for r in records if r["status"] == "mismatch"),
        "error": sum(1 for r in records if r["status"] == "error"),
        "compiled": sum(1 for r in records if r.get("compile_only")),
        "slow": sum(1 for r in records if r.get("perf_flag")),
        "elapsed_s": round(time.time() - started, 1),
    }
    errors = [r for r in records if r["status"] == "error"]
    summary["errors_by_type"] = {}
    for record in errors:
        key = (record.get("error") or "").split(":")[0] or "unknown"
        summary["errors_by_type"][key] = summary["errors_by_type"].get(key, 0) + 1
    summary["first_bad"] = [r["id"] for r in errors[:5]]
    output = {"env": env, "summary": summary, "records": records}
    if journal_file is not None:
        summary["journal"] = str(journal_file)
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{platform}.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"out": str(path), "summary": summary}, ensure_ascii=False))
    return output
