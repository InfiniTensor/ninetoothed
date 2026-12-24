"""骨架键：把"这一段代码到底在算什么"从"它叫什么名字"里分离出来。

## 要解决的问题

现在的缓存与产物是**按名字**索引的：``app_add`` 与 ``app_sub`` 哪怕生成出
逐字节相同的结构（只差标识符），也会各占一份产物、各编译一次。

实测（1124 个算子）：逐算子编译是 **1124** 个编译单元；按"原语集合"归并后只剩
**78** 个（14.4×），按"精确结构签名"是 570 个（2.0×）。详见 `ARCHITECTURE-V2.md`。

## 归一化规则

1. **标识符** → 位置占位符（``v0``/``v1``…），名字不参与骨架；
2. **字面量** → ``C``；但 ``0``/``1`` 这类**结构性常量**保留（它们影响控制流）；
3. **内核名**去掉（``app_add_kernel`` 与 ``app_sub_kernel`` 视为同构）；
4. 空白归一。

## 边界

这是**产物级**骨架键（文本层，快、可解释），不是 IR 级规范形。
IR 级规范形还需要交换律算子排序与常量提升，见 `ARCHITECTURE-V2.md` 的第一期。
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

#: 结构性常量：只有**整数** ``0``/``1`` 参与骨架（``0.5f`` 是普通常量）
_STRUCTURAL = frozenset({"0", "1"})

#: 这些名字不参与重命名（关键字 / 类型 / CUDA 内建），否则同一结构会被判成不同骨架
_KEYWORDS = frozenset(
    {
        "extern", "C", "__global__", "__device__", "__shared__", "__restrict__",
        "void", "const", "constexpr", "static", "inline", "struct", "class",
        "template", "typename", "if", "else", "for", "while", "return", "auto",
        "float", "double", "half", "bool", "int", "long", "short", "char",
        "int32_t", "int64_t", "uint32_t", "uint64_t", "size_t",
        "blockIdx", "blockDim", "threadIdx", "gridDim",
        "static_cast", "reinterpret_cast",
    }
)

_IDENTIFIER = re.compile(r"\b[A-Za-z_]\w*\b")
_NUMBER = re.compile(r"\b\d+(?:\.\d*)?(?:[eE][-+]?\d+)?f?\b")
_KERNEL_NAME = re.compile(r"\b\w*_kernel\b|\blaunch_\w+\b")


def _keep_constant(token: str) -> bool:
    """只有整数 ``0``/``1`` 保留；``0.5f`` 这类浮点字面量按普通常量折叠。"""
    return token in _STRUCTURAL


def canonicalize_source(source: str, *, kernel_name: str | None = None) -> str:
    """把一份产物归一化成"只保留结构"的形式。"""
    text = source

    if kernel_name:
        text = text.replace(kernel_name, "KERNEL")

    text = _KERNEL_NAME.sub("KERNEL", text)
    text = _NUMBER.sub(lambda match: match.group(0) if _keep_constant(match.group(0)) else "C", text)

    names: dict[str, str] = {}

    def rename(match: "re.Match[str]") -> str:
        token = match.group(0)

        if token in {"KERNEL", "C"}:
            return token

        if token.isdigit():
            return token

        # **被调用者必须保留**：``exp`` 与 ``sqrt`` 结构相同但语义不同，
        # 若把调用名也归一化，两者会被判成同一个骨架，复用即算错。
        following = text[match.end() :].lstrip()

        if following.startswith("("):
            return token

        if token.startswith(("nt_", "ninetoothed_")):
            return token

        if token in _KEYWORDS:
            return token

        # **成员名必须保留**：``blockIdx.x`` 里的 ``x`` 与参数名无关；
        # 若把它也按出现顺序重命名，两个同构的 kernel 会因为参数名不同而分叉。
        if text[: match.start()].rstrip().endswith("."):
            return token

        if token not in names:
            names[token] = f"v{len(names)}"

        return names[token]

    text = _IDENTIFIER.sub(rename, text)
    text = " ".join(text.split())

    return text


def skeleton_key(sources: Iterable[str], *, kernel_name: str | None = None) -> str:
    """按骨架内容算键（与算子名无关）。"""
    joined = "\n".join(
        canonicalize_source(source, kernel_name=kernel_name) for source in sources
    )

    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def same_skeleton(left: str, right: str) -> bool:
    """两份产物是否是同一个骨架（用于缓存命中判断）。"""
    return skeleton_key([left]) == skeleton_key([right])
