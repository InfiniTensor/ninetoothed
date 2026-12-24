"""roofline：每个平台先量出"这台机器的物理上限"，再谈输赢。

用 torch 自己的算子当被测对象（它在该平台通常已是厂商最优实现），所以得到的是
**可达上限的下界** —— 这正好符合"打满申报"的保守要求：我们说 95%，实际可能更高。

用法：
    python -m bench.cli roofline --device npu --out results/ascend-910b2c/roofline.json
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from .runner import device_name, make_events, sync


def _time(fn: Any, device: str, warmup: int = 5, iters: int = 15) -> float:
    import torch  # noqa: F401

    for _ in range(warmup):
        fn()
    sync(device)
    events = make_events(device, iters * 2)
    if events is not None:
        for index in range(iters):
            events[2 * index].record()
            fn()
            events[2 * index + 1].record()
        sync(device)
        samples = [events[2 * i].elapsed_time(events[2 * i + 1]) * 1000.0 for i in range(iters)]
    else:
        samples = []
        for _ in range(iters):
            start = time.perf_counter()
            fn()
            sync(device)
            samples.append((time.perf_counter() - start) * 1e6)
    return statistics.median(samples)


def measure(device: str) -> dict[str, Any]:
    import torch

    result: dict[str, Any] = {"device": device, "device_name": device_name(device)}
    n = 1 << 26  # 256 MB fp32：远超任何卡的最后一级缓存
    x = torch.randn(n, device=device, dtype=torch.float32)
    y = torch.empty_like(x)

    # copy：读 N + 写 N
    result["copy_gbps"] = round(n * 4 * 2 / (_time(lambda: y.copy_(x), device) * 1e3), 2)
    # read：读 N（归约）
    result["read_gbps"] = round(n * 4 / (_time(lambda: torch.sum(x), device) * 1e3), 2)
    # write：写 N
    result["write_gbps"] = round(n * 4 / (_time(lambda: y.fill_(1.0), device) * 1e3), 2)

    for dtype, name, size in ((torch.float32, "fp32", 2048), (torch.float16, "fp16", 4096)):
        try:
            a = torch.randn((size, size), device=device, dtype=dtype)
            b = torch.randn((size, size), device=device, dtype=dtype)
            seconds = _time(lambda: torch.mm(a, b), device, warmup=3, iters=10) * 1e-6
            result[f"{name}_tflops"] = round(2 * size**3 / seconds / 1e12, 2)
        except Exception as error:  # noqa: BLE001
            result[f"{name}_tflops"] = None
            result[f"{name}_error"] = f"{type(error).__name__}: {str(error)[:160]}"

    result["measured_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return result


def run(device: str, out: str) -> dict[str, Any]:
    payload = {"schema": "ntbench-roofline/1", "platform": measure(device)}
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    return payload
