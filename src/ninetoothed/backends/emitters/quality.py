"""产物质量闸门：对已生成的 AscendC 产物打退化分，并归因到具体修复。

## 为什么存在

国产加速卡上最常见的事故不是"算错"，而是**悄悄退化到病态执行模型**：
单核、逐元素 DMA、每个元素一次谓词。这类产物能编译、能跑对，但慢两个数量级，
在业务侧只表现为"这张卡不行"。

``ascendc_vector.attach`` 已经能在形态命中时追加多核/向量内核，但它是"尽力而为"——
它自己不知道**这次到底救回来了没有**。本模块补上这个观测面：

* :func:`measure`   只读产物文本，算 6 个结构指标（不跑设备、不看源码树）；
* :func:`classify`  判「已向量化 / 已整块搬运 / 已多核 / 仍退化」；
* :func:`check`     一次调用出 ``{metrics, verdict, reason}``，可直接进 metadata。

指标只在**内核区间**统计（``extern "C" __global__`` 到 launcher 之间），
避免把固定支架里的 ``DataCopyPad`` 误算成向量化。

## 边界

这是**静态结构判断**，不是 Roofline：它不知道实际带宽、也不预测 IPC。
判据是"产物里还剩下哪种执行模型"，因此结论可逐行复核、可用反例测试锁住。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: 指标名 → 报告表头直接用它。
METRIC_KEYS = (
    "block_guard",
    "elem_dma",
    "scalar_math",
    "per_elem_pred",
    "for_loops",
    "vectorish",
)

#: 逐元素 DMA 到这个数就认为"没做整块搬运"（一次 store + 一次 load 已属正常）。
ELEMENT_DMA_LIMIT = 2

VECTORIZED = "vectorized"
BULK = "bulk"
MULTICORE = "multicore"
MULTICORE_SCALAR = "multicore_scalar"
DEGENERATE = "degenerate"

_KERNEL_START = re.compile(r'extern\s+"C"\s+__global__')
_LAUNCHER = re.compile(r'extern\s+"C"\s+int\s+launch_')


@dataclass(frozen=True)
class Report:
    """一次质量检查的结论（可直接序列化进 metadata）。"""

    metrics: dict
    verdict: str
    reason: str

    def as_dict(self) -> dict:
        return {"metrics": dict(self.metrics), "verdict": self.verdict, "reason": self.reason}


def kernel_region(source: str) -> str:
    """只取内核本体（含所有追加内核），不含 launcher 与固定支架。"""
    start = _KERNEL_START.search(source)
    end = _LAUNCHER.search(source)

    if start is None:
        return ""

    return source[start.start() : end.start() if end is not None else len(source)]


def measure(source: str) -> dict:
    """算结构指标。全部是产物文本上的计数，不做语义推断。"""
    region = kernel_region(source)

    return {
        "block_guard": len(re.findall(r"GetBlockIdx\(\)\s*!=\s*0", region)),
        "elem_dma": region.count("nt_scalar_load(") + region.count("nt_scalar_store("),
        "scalar_math": len(re.findall(r"\bnt_(?:exp|log|sin|cos|sqrt|pow)\(", region)),
        "per_elem_pred": len(re.findall(r"\bnt_pred_\d+", region)),
        "for_loops": len(re.findall(r"\bfor\s*\(", region)),
        "vectorish": len(
            re.findall(
                r"\b(?:ReduceSum|ReduceMax|DataCopy|DataCopyPad|Compare|Select|Muls|Adds|"
                r"Duplicate|Muls|matmul::Matmul|Mmad)\b",
                region,
            )
        ),
    }


def classify(metrics: dict, *, recipe: str | None = None, bulk: bool = False, multicore: bool = False) -> tuple[str, str]:
    """→ (verdict, reason)。``recipe``/``bulk`` 是 attach 阶段实际生效的修复。"""
    if recipe:
        return VECTORIZED, f"recipe:{recipe}"

    if bulk:
        return BULK, "bulk_dma"

    if metrics.get("block_guard", 0) >= 1:
        if metrics.get("elem_dma", 0) >= 1:
            return DEGENERATE, "single_unit+elementwise_dma"

        return DEGENERATE, "single_unit"

    if metrics.get("vectorish", 0) >= 1:
        return MULTICORE, "structured_multi_unit"

    if multicore:
        return MULTICORE_SCALAR, "multicore_scalar"

    if metrics.get("elem_dma", 0) >= ELEMENT_DMA_LIMIT:
        return DEGENERATE, "elementwise_dma"

    return DEGENERATE, "no_vector_instruction"


def check(source: str, *, recipe: str | None = None) -> Report:
    """对一份产物做一次检查。"""
    metrics = measure(source)
    bulk = "nt_bulk_base" in source
    multicore = "nt_scalar_begin" in source
    verdict, reason = classify(metrics, recipe=recipe, bulk=bulk, multicore=multicore)

    return Report(metrics=metrics, verdict=verdict, reason=reason)


def summarize(reports) -> dict:
    """把多份报告汇总成一张表（计数 + 指标中位数）。"""
    verdicts: dict[str, int] = {}
    reasons: dict[str, int] = {}

    for report in reports:
        verdicts[report.verdict] = verdicts.get(report.verdict, 0) + 1
        key = f"{report.verdict}:{report.reason}"
        reasons[key] = reasons.get(key, 0) + 1

    medians = {}

    for key in METRIC_KEYS:
        values = sorted(report.metrics.get(key, 0) for report in reports)

        if values:
            medians[key] = values[len(values) // 2]

    return {"verdicts": verdicts, "reasons": reasons, "metric_medians": medians}
