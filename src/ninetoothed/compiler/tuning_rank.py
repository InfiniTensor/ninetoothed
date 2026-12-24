"""Tuning-candidate ranking for platforms with a small configuration budget.

Motivation
----------
``compiler/driver.py`` truncates the Triton candidate list by *uniform stride
sampling*:

    candidates = [candidates[i * len(candidates) // limit] for i in range(limit)]

With ``limit == 1`` - which is what the Ascend 910B3/910B4 and Cambricon MLU590
platform profiles force - this always keeps the **first** candidate, i.e. the
smallest meta-parameter tile with ``num_warps=4, num_stages=3``. That constant is
unrelated to the operator's reduction width or to the device, so every operator
on those platforms runs exactly one, arbitrary, configuration.

This module ranks candidates with analytic estimates (no device access, no
timing) and keeps the best ``limit`` of them. When the budget is not binding the
order is returned unchanged, so platforms that can afford autotuning keep their
current behaviour.

The ranking is deliberately conservative:

* it never invents new candidates,
* it is deterministic (ties keep the original order),
* it only reorders, so a wrong estimate costs performance, never correctness.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

# 每个 warp 处理的线程数按 32 计（NVIDIA / Ascend 向量单元都以此为基本单位）。
THREADS_PER_WARP = 32

# 目标 warp 数的上限：再多也不会让一行归约更快，只会浪费占用率。
ELEMENTS_PER_THREAD = 4
MAX_TARGET_WARPS = 16


def _schedule(metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    schedule = metadata.get("ssa_schedule")

    return schedule if isinstance(schedule, Mapping) else {}


def _reduction_extent(schedule: Mapping[str, Any]) -> int | None:
    reduction = schedule.get("reduction")

    if not isinstance(reduction, Mapping):
        return None

    for key in ("extent", "width", "value_extent"):
        value = reduction.get(key)

        try:
            number = int(str(value))

            if number > 0:
                return number
        except (TypeError, ValueError):
            continue

    shape = reduction.get("value_shape")

    if isinstance(shape, (tuple, list)) and len(shape) == 1:
        try:
            number = int(str(shape[0]))

            if number > 0:
                return number
        except (TypeError, ValueError):
            pass

    return None


def _target_warps(extent: int | None) -> int | None:
    if extent is None:
        return None

    return max(1, min(MAX_TARGET_WARPS, math.ceil(extent / THREADS_PER_WARP)))


def _tile_volume(candidate: Mapping[str, Any]) -> int:
    volume = 1

    for key in ("meta_parameters", "tile"):
        source = candidate.get(key)

        if not isinstance(source, Mapping):
            continue

        for value in source.values():
            if isinstance(value, bool):
                continue

            if isinstance(value, int) and value > 0:
                volume *= value

    return volume


def score(candidate: Mapping[str, Any], metadata: Mapping[str, Any]) -> tuple[float, ...]:
    """Lower is better. All terms are analytic, no device queries."""
    schedule = _schedule(metadata)
    extent = _reduction_extent(schedule)
    target = _target_warps(extent)

    try:
        warps = int(candidate.get("num_warps") or 1)
    except (TypeError, ValueError):
        warps = 1

    try:
        stages = int(candidate.get("num_stages") or 1)
    except (TypeError, ValueError):
        stages = 1

    # 1) warp 数是否贴近归约宽度（log2 距离：warp 数是指数空间的量）。
    if target is None:
        warp_distance = 0.0
    else:
        warp_distance = abs(math.log2(warps) - math.log2(target))

    # 2) 归约类算子通常不需要软件流水，stages=1 更省 shared memory。
    granularity = str(schedule.get("granularity") or "")
    if granularity == "parallel-reduction":
        stage_penalty = 0.0 if stages == 1 else 1.0
    else:
        stage_penalty = 0.0

    # 3) 块大小：以"每线程约 4 个元素"为目标（4 元素/线程是 128-bit 向量化的常见粒度）。
    #    太小的块会用满线程但每次搬得太少；太大的块会抬高寄存器压力。
    volume = _tile_volume(candidate)
    target_volume = max(1, warps * THREADS_PER_WARP * ELEMENTS_PER_THREAD)

    if volume > 0:
        tile_penalty = abs(math.log2(volume / target_volume))
    else:
        tile_penalty = 0.0

    return (round(warp_distance, 4), stage_penalty, round(tile_penalty, 4))


def rank_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    metadata: Mapping[str, Any],
    limit: int | None,
    wave: tuple[int, int] | None = None,
) -> tuple[Mapping[str, Any], ...]:
    """Return at most ``limit`` candidates, best-first.

    ``wave`` 是 ``(SM 数, 每 SM 最大线程数)``，给了才启用波次量化项；
    没有设备信息时该项恒为 0，排序退化为纯解析分。

    ``limit is None`` 或预算不紧张时原样返回输入顺序。
    """
    if limit is None or limit <= 0 or len(candidates) <= limit:
        return tuple(candidates)

    tiles = reduction_tiles(metadata)
    indexed = list(enumerate(candidates))
    preference = calibrated_block_preference(metadata)

    def key(item: tuple[int, Mapping[str, Any]]) -> tuple:
        index, candidate = item
        penalty = 0.0

        if wave is not None and tiles:
            sms, threads_per_sm = wave

            try:
                warps = int(candidate.get("num_warps") or 1)
            except (TypeError, ValueError):
                warps = 1

            blocks_per_sm = max(1, threads_per_sm // (warps * THREADS_PER_WARP))
            penalty = wave_penalty(tiles, sms * blocks_per_sm, warps, threads_per_sm)

        return (
            score(candidate, metadata),
            round(penalty, 4),
            _calibrated_mismatch(candidate, preference),
            index,
        )

    indexed.sort(key=key)

    return tuple(candidate for _, candidate in indexed[:limit])


def calibrated_block_preference(metadata: Mapping[str, Any]) -> int | None:
    """读取**已标定**的成本模型，给出这台机器上该用的 tile 大小。

    只有 ``cost_model.load()`` 找到标定文件（``provenance`` 非空）时才返回具体值；
    否则返回 ``None``，``rank_candidates`` 的排序与改动前**完全一致**。
    """
    from ninetoothed.compiler import cost_model as cost_model_module

    model = cost_model_module.load()

    if not model.calibrated:
        return None

    elements = _element_count(metadata)

    if elements is None:
        return None

    return model.preferred_block(elements)


def _element_count(metadata: Mapping[str, Any]) -> int | None:
    """尽量从元数据里取"元素总数"；取不到就返回 ``None``（不做猜测）。"""
    for key in ("numel", "elements", "element_count"):
        value = metadata.get(key)

        if isinstance(value, int) and value > 0:
            return value

    shape = metadata.get("shape")

    if isinstance(shape, (list, tuple)) and shape:
        total = 1

        for dim in shape:
            if not isinstance(dim, int) or dim <= 0:
                return None

            total *= dim

        return total

    return None


def _candidate_block(candidate: Mapping[str, Any]) -> int | None:
    """取候选配置里的"每程序元素数"。

    成本模型标定的是 **BLOCK**（每程序一次处理的元素数），不是 meta 的乘积体积，
    所以优先读显式的 block 键；都没有时才退回 ``_tile_volume``。
    """
    for key in ("BLOCK", "block", "BLOCK_SIZE", "block_size"):
        value = candidate.get(key)

        if isinstance(value, int) and value > 0:
            return value

        if isinstance(value, str) and value.isdigit():
            return int(value)

    volume = _tile_volume(candidate)

    return volume if volume > 0 else None


def _calibrated_mismatch(candidate: Mapping[str, Any], preference: int | None) -> int:
    """标定偏好的错配惩罚（仅作为**并列时的次要键**，不改变主排序）。"""
    if preference is None:
        return 0

    block = _candidate_block(candidate)

    if block is None:
        return 0

    return 0 if block == preference else 1

# --------------------------------------------------------------------------- #
# 波次（wave）模型
# --------------------------------------------------------------------------- #
def reduction_tiles(metadata: Mapping[str, Any]) -> int | None:
    """归约算子的 program 数（= 网格大小）。逐元素算子通常无法在编译期得知。"""
    schedule = _schedule(metadata)
    reduction = schedule.get("reduction")

    if not isinstance(reduction, Mapping):
        return None

    shape = reduction.get("program_shape")

    if not isinstance(shape, (tuple, list)) or not shape:
        return None

    tiles = 1

    for axis in shape:
        try:
            number = int(str(axis))
        except (TypeError, ValueError):
            return None

        if number <= 0:
            return None

        tiles *= number

    return tiles


def wave_penalty(
    tiles: int | None, capacity: int | None, warps: int, threads_per_sm: int | None
) -> float:
    """波次量化浪费比例：最后一批没填满的比例（0 表示刚好整除）。

    capacity 是"一次能同时驻留多少个块"，实践中约等于
    ``SM 数 × (max_threads_per_sm / (warps × 32))``。
    """
    if not tiles or not capacity or tiles <= 0 or capacity <= 0:
        return 0.0

    waves = -(-tiles // capacity)
    wasted = waves * capacity - tiles

    return wasted / (waves * capacity)