"""按引用裁剪 C 风格产物的支持段（死声明消除）。

后端把「可能用到的辅助代码」整段拼在产物开头，只有一部分会被内核真正引用。
大算子因为本体够大而不明显，小算子则被这些死声明支配（实测 BANG 87.3%、
AscendC 46.1% 的支持段占比）。

做法：
1. 在「第一个内核入口」处切开，前面视为支持段、后面视为执行段；
2. 支持段按空行切成顶层块；每块抽出它声明的名字（struct/class/函数/using/define）；
3. 反复丢弃「声明的名字在**执行段和其余保留块**里都不出现」的块，直到稳定；
4. 含 ``#include`` / ``using namespace`` / ``namespace`` / ``typedef`` 的块永不丢弃；
5. 兜底：结果里必须仍有内核入口与 launcher，否则原样返回。

只做整块删除，不重排、不改写任何一行，所以产物语义逐字不变。
"""

from __future__ import annotations

import re

#: 这些块是"环境声明"，整块删除可能破坏命名空间/类型别名，永不丢弃。
PROTECTED = ("#include", "using namespace", "namespace ", "typedef ")

DECLARATORS = (
    re.compile(r"\b(?:struct|class)\s+(\w+)"),
    re.compile(r"\b(?:enum)\s+(\w+)"),
    re.compile(r"\busing\s+(\w+)\s*="),
    re.compile(r"#define\s+(\w+)"),
    re.compile(r"(?:^|\n)\s*(?:template\s*<[^;{}]*>\s*)?[A-Za-z_][\w:<>,\s\*&]*?\b(\w+)\s*\("),
)

IDENTIFIER = re.compile(r"[A-Za-z_]\w*")

#: 本项目的支持符号一律带这些前缀；模板参数（T / V / base / count）会到处出现，
#: 拿它们判活会让每个块都"被引用"，所以只按前缀取声明名。
NAME_PREFIXES = ("nt_", "_nt_", "Nt", "NT_")


def declared_names(chunk: str) -> set[str]:
    names: set[str] = set()

    for pattern in DECLARATORS:
        names.update(pattern.findall(chunk))

    return {
        name
        for name in names
        if name and not name.isdigit() and name.startswith(NAME_PREFIXES)
    }


def _references(chunk: str) -> set[str]:
    return set(IDENTIFIER.findall(chunk))


def prune_unreferenced_support(
    source: str, *, boundary_markers: tuple[str, ...]
) -> str:
    boundaries = [
        position
        for marker in boundary_markers
        for position in (source.find(marker),)
        if position > 0
    ]

    if not boundaries:
        return source

    split = min(boundaries)
    support, rest = source[:split], source[split:]

    if not support.strip():
        return source

    chunks = [chunk for chunk in re.split(r"\n\s*\n", support) if chunk.strip()]

    if len(chunks) < 2:
        return source

    kept = [index for index, chunk in enumerate(chunks)]
    dropped: set[int] = set()

    rest_names = _references(rest)

    changed = True

    while changed:
        changed = False

        for index in list(kept):
            chunk = chunks[index]

            if index in dropped:
                continue

            if any(marker in chunk for marker in PROTECTED):
                continue

            names = declared_names(chunk)

            if not names:
                continue

            visible = set(rest_names)

            for other in kept:
                if other != index:
                    visible |= _references(chunks[other])

            if names & visible:
                continue

            dropped.add(index)
            kept.remove(index)
            changed = True

    if not dropped:
        return source

    pruned = "\n\n".join(chunks[index] for index in kept) + "\n" + rest

    for marker in boundary_markers:
        if marker not in pruned:
            return source

    return pruned if pruned.strip() else source
