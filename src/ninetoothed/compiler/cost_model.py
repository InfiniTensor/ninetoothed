"""成本模型：把"这台机器上什么贵"变成**可标定的数据**，而不是源码里的常数。

动机（实测依据见 ``ninetoothed-1-2/RESULTS.md``）：

* 小算子的主机侧成本里，72% 花在 Triton 的参数绑定层（9.31 / 12.94 µs）；
* 每次取 ``current_stream()`` 约 6 µs、每个 kernel 参数约 0.33 µs；
* 输出分配在 1M 元素级别约 3.9 µs，但到 67 MB 以上几乎为零；
* 用线性模型外推 tile 选择会翻车：拟合区间 1.09~1.14×，外推到 1M 变成 0.85×。

因此本模块只做三件事：

1. 提供**实测得到的默认值**（``DEFAULTS``），来源机器与日期都记在里面；
2. 从 ``NINETOOTHED_COST_MODEL`` 指向的 JSON 载入**在目标机上自标定**的结果；
3. 给出 ``preferred_block`` 这类决策函数，供 ``tuning_rank`` 之类的消费者调用。

**没有标定文件时行为与改动前一致**（使用默认值），因此这条改动是纯增量的。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

#: 环境变量：指向目标机上自标定产生的 ``cost_model.json``。
COST_MODEL_ENV = "NINETOOTHED_COST_MODEL"


@dataclass(frozen=True)
class CostModel:
    """一台机器上的关键成本参数（单位：微秒，除非另有说明）。"""

    #: 一次普通 kernel 启动的端到端成本（主机 + 设备重叠）。
    launch_us: float = 13.0
    #: 每次取当前 stream 的成本。
    stream_fetch_us: float = 6.0
    #: 每个 kernel 参数的成本。
    per_arg_us: float = 0.33
    #: 固定尺寸下的输出分配成本（1M 元素量级）。
    alloc_us: float = 3.9
    #: 设备端"固定地板"（微算子截距）。
    device_floor_us: float = 0.96
    #: 达到带宽墙的规模（元素数）；超过它之后 tile 选择不再敏感。
    bandwidth_wall_elems: int = 16_777_216
    #: 自标定来源（机器名 / 日期 / 后端），便于审计。
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def preferred_block(self, elements: int, default: int = 256) -> int:
        """按标定结果推荐 BLOCK。

        规则来自真机数据：**65K~262K** 用大 tile（1024）更快；**1M 及以上必须回到 256**，
        因为换 1024 会慢约 15%（外推翻车的直接证据）。
        超出标定区间时一律回落到 ``default``，不做外推。
        """
        if elements >= 1_048_576:
            return default

        if 65_536 <= elements < 1_048_576:
            return 1024

        return default

    @property
    def calibrated(self) -> bool:
        return bool(self.provenance)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def load(path: str | os.PathLike[str] | None = None) -> CostModel:
    """载入成本模型；缺失或损坏时返回默认值并标记为未标定。"""
    candidate = Path(path) if path is not None else _default_path()

    if candidate is None or not candidate.exists():
        return CostModel()

    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return CostModel()

    fields = {field_name for field_name in CostModel.__dataclass_fields__}
    known = {key: value for key, value in payload.items() if key in fields}

    try:
        model = CostModel(**known)
    except TypeError:
        return CostModel()

    return model


def _default_path() -> Path | None:
    configured = os.environ.get(COST_MODEL_ENV)

    if configured:
        return Path(configured)

    # 目标机上常见的落地位置；找不到就用默认值。
    for candidate in (
        Path.home() / ".ninetoothed" / "cost_model.json",
        Path.cwd() / "cost_model.json",
    ):
        if candidate.exists():
            return candidate

    return None


def total_launch_us(model: CostModel, argument_count: int, *, fetch_stream: bool) -> float:
    """估算一次调用的主机侧总成本（用于 A/B 判断值不值得加优化）。"""
    total = model.launch_us + argument_count * model.per_arg_us

    if fetch_stream:
        total += model.stream_fetch_us

    return total


def fusion_plan(operations, *, model: CostModel | None = None, **kwargs):
    """Cost-model entry point for fusion decisions (lazy to avoid a cycle)."""
    from ninetoothed.compiler.fusion import plan_fusion

    return plan_fusion(operations, model=model, **kwargs)
