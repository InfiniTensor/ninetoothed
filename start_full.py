#!/usr/bin/env python3
"""九齿 AscendC 全量实测 · 启动器（无需解压、无压缩包）

用法（在 Jupyter 里）：

    %run /data/ntpack/start_full.py

可选环境变量（在 %run 之前一行 set）：

    NT_SHARD=0/4        # 分片，i/n；不设 = 全量
    NT_LIMIT=100        # 只跑前 N 个测点（冒烟用）
    NT_ONLY=abs,add     # 只跑这些算子
    NT_IDS=a@S,b@M      # 只跑这些测点 id（编译排查用，逗号分隔）
    NT_PROFILE=all-on   # 口径：default / validated / all-on（见 bench/profiles.py）
    NT_CHECK=1          # 只编译 3 个算子验证链路，不跑全量
    NT_COMPILE_ONLY=1   # 只编译并执行一次，不测性能、不跑 torch 基线
    NT_FAIR_TIMING=1    # 公平计时：把输入 clone 移出计时窗（默认 0，旧口径）
    NT_ITERS_MAX=8      # 采样次数上限（默认 30）
    NT_WARMUP=2         # 预热次数（默认 10）
    NT_OUT=/data/ntbench/results
    NINETOOTHED_CACHE_DIR=/data/ntbench/cache

说明：本目录是**纯源码**（src/ + bench/ + manifest.json），没有任何 zip/base64 包。
"""

from __future__ import annotations

import os
import pathlib
import sys
import time

PACK = pathlib.Path(__file__).resolve().parent
PLATFORM = os.environ.get("NT_PLATFORM", "ascend-910b2c")
DEVICE = os.environ.get("NT_DEVICE", "npu")
OUT = os.environ.get("NT_OUT", "/data/ntbench/results")
CACHE = os.environ.get("NINETOOTHED_CACHE_DIR", "/data/ntbench/cache")


def banner(text: str) -> None:
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78, flush=True)


banner("九齿 AscendC 全量实测 · 启动器")
print(f"pack      : {PACK}")
print(f"platform  : {PLATFORM}")
print(f"device    : {DEVICE}")
print(f"out       : {OUT}")
print(f"cache     : {CACHE}")

# ---- 环境 ----
os.environ.setdefault("NTOPS_REPO", "/data/nt/ntops.lab")
os.environ.setdefault("NINETOOTHED_REPO", str(PACK))
os.environ.setdefault("NINETOOTHED_CACHE_DIR", CACHE)
os.environ.setdefault("NINETOOTHED_PLATFORM", PLATFORM)
os.environ.setdefault("NINETOOTHED_BACKEND", "ascendc")
os.environ.setdefault("PYTHONUTF8", "1")
pathlib.Path(CACHE).mkdir(parents=True, exist_ok=True)
pathlib.Path(OUT).mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PACK))
sys.path.insert(0, str(PACK / "src"))

# ---- 口径（必须在 import ninetoothed 之前应用：部分开关在模块导入时读环境） ----
from bench.profiles import apply as apply_profile  # noqa: E402

PROFILE = os.environ.get("NT_PROFILE", "default")
switches = apply_profile(PROFILE)
print(f"profile   : {PROFILE}（{len(switches)} 个 NINETOOTHED_* 生效）")
print(
    "switches  : "
    + ", ".join(
        f"{key.replace('NINETOOTHED_', '')}={value}"
        for key, value in switches.items()
        if key.startswith(("NINETOOTHED_ASCENDC_", "NINETOOTHED_HOST_FAST", "NINETOOTHED_FUSION"))
    )
)

# ---- 依赖体检 ----
try:
    import torch  # noqa: F401

    print(f"torch     : {torch.__version__} (cuda={torch.cuda.is_available()})")
except Exception as error:  # noqa: BLE001
    print(f"torch     : 导入失败 {error}")

try:
    import torch_npu  # noqa: F401

    print("torch_npu : OK")
except Exception as error:  # noqa: BLE001
    print(f"torch_npu : 导入失败 {error}  ← 后续 NPU 路径会失败")

# ---- 把 make 钉到 AscendC（不能只靠 env） ----
import importlib

import ninetoothed  # noqa: E402

# 注意：`ninetoothed/__init__.py` 把 `make` 暴露成了**函数**，因此
# `import ninetoothed.make as make_module` 拿到的是函数（不是子模块），
# 随后的 `make_module.make` 会抛 AttributeError —— 12-11 shard0..3 就是这么挂的。
make_module = importlib.import_module("ninetoothed.make")

_original_make = make_module.make
if getattr(make_module, "_nt_ascendc", False):
    print("make      : 已钉 AscendC（此前已打过补丁）")
else:
    def _pinned_make(*args, **kwargs):
        kwargs.setdefault("backend", "ascendc")
        kwargs.setdefault("platform", PLATFORM)
        return _original_make(*args, **kwargs)

    make_module.make = _pinned_make
    make_module._nt_ascendc = True
    ninetoothed.make = _pinned_make
    print("make      : 已钉到 backend=ascendc / platform=" + PLATFORM)

# ---- 版本标记（证明跑的是优化后的编译器） ----
from ninetoothed.compiler import redundancy as _redundancy  # noqa: E402
from ninetoothed.backends.emitters import ssa as _ssa  # noqa: E402

print("markers   : EliminateRedundancy=%s  LOAD_OPCODE=%s  dedupe=%s" % (
    hasattr(_redundancy, "EliminateRedundancy"),
    hasattr(_ssa, "LOAD_OPCODE"),
    hasattr(_ssa, "_dedupe_scalar_text"),
))

# ---- 跑 ----
from bench.runner import run  # noqa: E402

manifest_path = str(PACK / "bench" / "manifest.json")
shard = os.environ.get("NT_SHARD", "")
only = os.environ.get("NT_ONLY", "")
limit = int(os.environ.get("NT_LIMIT", "0"))
check = os.environ.get("NT_CHECK", "") not in ("", "0")

if check:
    banner("CHECK 模式：只编译 abs / add / relu，验证链路")
    from bench.runner import run as run_batch

    run_batch(manifest_path, PLATFORM, DEVICE, os.path.join(OUT, "check"),
              only="abs,add,relu", limit=6, quiet=False)
    banner("CHECK 完成；没问题就把 NT_CHECK 删掉重跑全量")
    raise SystemExit(0)

banner("开始：" + (f"shard={shard}" if shard else "未分片")
       + (f" limit={limit}" if limit else "")
       + (f" only={only}" if only else "")
       + (f" ids={os.environ.get('NT_IDS', '')}" if os.environ.get("NT_IDS") else "")
       + (f" compile_only={os.environ.get('NT_COMPILE_ONLY', '0')}"
          if os.environ.get("NT_COMPILE_ONLY", "0") not in ("", "0") else ""))
started = time.time()
summary = run(manifest_path, PLATFORM, DEVICE, OUT,
              only=only, limit=limit, shard=shard, quiet=False)
elapsed = time.time() - started
banner(f"完成，用时 {elapsed/60:.1f} 分钟")
print(summary)
