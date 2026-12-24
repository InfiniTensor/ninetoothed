"""模块级打包：把多个算子的产物合成一个翻译单元，共享固定支架。

## 为什么需要

同一个后端、同一批 dtype 的算子，产物里有**过半是逐字节相同的固定支架**
（真机实测：单份 AscendC 产物 6 099 B，其中支架 3 170 B，占 52%）。
每个算子单独编译一次，等于把这段运行时复制 N 遍、也让工具链编译 N 遍。

按 1124 个算子外推，重复量约 **3.5 MB**；模块化后产物可降 **约 47%**
（8 个昇腾算子的实测：47 166 → 24 693 B）。

## 关键约束

支架**不能只取其中一份**：不同算子用到的辅助函数不同（例如 ``abs`` 需要 ``nt_fabs``，
而最长的支架未必包含它）。因此本模块按**顶层定义取并集**，覆盖性由构造保证。

每个算子自带 ``extern "C" launch_<name>`` 入口，所以合并后**不需要额外的派发表**：
一个 ``.so`` 里就是 N 个可 ``dlsym`` 的入口。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

#: 后端产物里 kernel 与 launcher 的分界标记。
KERNEL_MARKER = 'extern "C" __global__'
LAUNCH_MARKER = 'extern "C" int launch_'


@dataclass(frozen=True)
class SplitSource:
    """一份产物拆成三段。"""

    scaffold: str
    kernel: str
    launcher: str

    @property
    def kernel_symbol(self) -> str | None:
        marker = self.kernel.find("void ")

        if marker < 0:
            return None

        tail = self.kernel[marker + len("void ") :]

        return tail.split("(", 1)[0].strip() or None


def split_source(text: str) -> SplitSource | None:
    """把一份后端产物拆成（固定支架, kernel, launcher）。

    结构不符合预期时返回 ``None`` —— 调用方应**拒绝合并**而不是猜测。
    """
    kernel_at = text.find(KERNEL_MARKER)

    if kernel_at < 0:
        return None

    launch_at = text.find(LAUNCH_MARKER, kernel_at)

    if launch_at < 0:
        return None

    return SplitSource(
        scaffold=text[:kernel_at],
        kernel=text[kernel_at:launch_at],
        launcher=text[launch_at:],
    )


def split_definitions(scaffold: str) -> list[str]:
    """把支架拆成**顶层定义**（函数 / 结构体 / 模板 / ``using`` / ``#include`` / 注释）。

    用大括号深度识别边界：深度从 0 上升再回落到 0 即为一整个定义；
    ``using`` / ``#include`` / 单行注释没有花括号，各算一条。
    """
    definitions: list[str] = []
    current: list[str] = []
    depth = 0
    opened = False

    for line in scaffold.splitlines():
        stripped = line.strip()
        current.append(line)
        depth += line.count("{") - line.count("}")

        if "{" in line:
            opened = True

        single_line = stripped.startswith(("#include", "using ", "//")) or not stripped

        if opened:
            if depth <= 0:
                definitions.append("\n".join(current).rstrip())
                current = []
                opened = False
                depth = 0
        elif single_line:
            text = "\n".join(current).rstrip()

            if text.strip():
                definitions.append(text)

            current = []

    if current and "\n".join(current).strip():
        definitions.append("\n".join(current).rstrip())

    return definitions


def merge_scaffolds(scaffolds: Iterable[str]) -> tuple[str, int]:
    """按顶层定义取并集（保留首次出现顺序），返回（合并结果, 定义数）。"""
    ordered: list[str] = []
    seen: set[str] = set()

    for scaffold in sorted(scaffolds, key=len, reverse=True):
        for definition in split_definitions(scaffold):
            key = " ".join(definition.split())

            if key in seen:
                continue

            seen.add(key)
            ordered.append(definition)

    return "\n\n".join(ordered), len(ordered)


def bundle_sources(sources: Sequence[str]) -> tuple[str, dict[str, object]]:
    """合并多份产物；返回（模块源码, 统计信息）。

    统计信息里带 ``skipped`` 列表（结构不识别或符号重复的条目），
    调用方可以据此决定是否接受合并结果。
    """
    scaffolds: list[str] = []
    kernels: list[str] = []
    launchers: list[str] = []
    symbols: set[str] = set()
    skipped: list[str] = []
    total_input = 0

    for index, text in enumerate(sources):
        total_input += len(text.encode("utf-8"))
        parts = split_source(text)

        if parts is None:
            skipped.append(f"#{index}: 结构不识别")
            continue

        symbol = parts.kernel_symbol

        if symbol is not None and symbol in symbols:
            skipped.append(f"#{index}: kernel 符号重复（{symbol}）")
            continue

        if symbol is not None:
            symbols.add(symbol)

        scaffolds.append(parts.scaffold)
        kernels.append(parts.kernel.rstrip())
        launchers.append(parts.launcher.rstrip())

    if not kernels:
        raise ValueError("没有可合并的产物")

    shared, definition_count = merge_scaffolds(scaffolds)
    bundle = shared.rstrip() + "\n\n" + "\n".join(kernels) + "\n" + "\n".join(launchers) + "\n"
    bundle_bytes = len(bundle.encode("utf-8"))

    statistics = {
        "sources": len(sources),
        "kernels": len(kernels),
        "definitions": definition_count,
        "input_bytes": total_input,
        "bundle_bytes": bundle_bytes,
        "saved_bytes": total_input - bundle_bytes,
        "saved_ratio": 1 - bundle_bytes / total_input if total_input else 0.0,
        "brace_balance": bundle.count("{") - bundle.count("}"),
        "skipped": skipped,
    }

    return bundle, statistics
