"""AscendC 产物的编译前静态闸门（零设备、零外部依赖）。

## 为什么存在（两次真机事故）

1. **2026-12-11**：cube 收尾 kernel 的定义名少了一个 ``_kernel``，launch 名对不上，
   真机 30+29 个 ``addmm_*`` / ``bmm_*`` 编不过——**只有上机、等到 bisheng 才暴露**；
2. **2026-12-12**：row-norm generic 模板里参数 ``GM_ADDR nt_gamma`` 与局部
   ``LocalTensor<float> nt_gamma`` 同名（``redefinition ... with a different type``），
   29+31 个 ``add_layer_norm_*`` / ``add_rms_norm_*`` 编不过——同样是上机才发现。

两个都是**产物文本上就能看出来的不变量**，却要等到设备上跑 20% 语料才被撞见。
本模块把这类检查前置成"编译前闸门"：

- ``launch_without_definition``：每个 ``<<< >>>`` 启动的 kernel 必须在同一份源码里有定义
  （12-11 的 cube 事故）；
- ``param_shadow`` / ``redeclared``：kernel 形参与函数体顶层声明不得同名（12-12 的 rownorm
  事故）；同一层重复声明也不行；
- ``unresolved_placeholder``：模板占位符（``@GAMMA@`` 之类）必须已替换；
- ``unbalanced_braces`` / ``unterminated_kernel``：花括号必须配平；
- ``host_symbol_in_kernel``（warning）：核内出现 ``std::`` / ``numeric_limits`` /
  ``c10::`` / ``torch::`` 等宿主机符号——能编过也是隐患。

均为**纯文本静态判断**（不看设备、不用 tree-sitter），因此能用反例单测锁住；
材料化层（``ninetoothed.backends.materializers.ascendc._compile_library``）在调用
bisheng 之前调用 :func:`check_source`，``NINETOOTHED_CODEGEN_GATE=0`` 可关闭，
``=warn`` 只告警不拦截（默认 ``strict``）。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True)
class Finding:
    rule: str
    message: str
    line: int = 0
    severity: str = "error"


def format_findings(findings: list[Finding] | tuple[Finding, ...]) -> str:
    rows = [f"  - [{item.rule}] L{item.line}: {item.message}" for item in findings]
    return "\n".join(rows)


# --------------------------------------------------------------------- masking

#: 注释 / 字符串 / 字符字面量：用空格等长替换，保证下标与行号不变。
_MASK = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', re.S)


def mask(source: str) -> str:
    """把注释与字符串内容替换成空格（换行保留），便于做记号检查。"""

    def blank(match: re.Match[str]) -> str:
        text = match.group(0)
        return "".join("\n" if char == "\n" else " " for char in text)

    return _MASK.sub(blank, source)


def _line_of(source: str, index: int) -> int:
    return source.count("\n", 0, index) + 1


def _balanced(text: str, start: int) -> int | None:
    """``text[start]`` 是 ``{``；返回匹配的 ``}`` 下标（不存在返回 None）。"""
    depth = 0
    for pos in range(start, len(text)):
        char = text[pos]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return pos
    return None


_KERNEL_DEF = re.compile(r"__global__[^;{}]*?\bvoid\s+(\w+)\s*\(([^)]*)\)\s*\{", re.S)
_LAUNCH = re.compile(r"\b(\w+)\s*<<<")
_PLACEHOLDER = re.compile(r"@[A-Za-z_][A-Za-z0-9_]*@")
_DECL_KEYWORDS = (
    "LocalTensor",
    "GlobalTensor",
    "TBuf",
    "TQue",
    "TQueBind",
    "TPipe",
    "GM_ADDR",
    "int64_t",
    "uint64_t",
    "int32_t",
    "uint32_t",
    "int16_t",
    "uint16_t",
    "int8_t",
    "uint8_t",
    "float",
    "half",
    "bfloat16_t",
    "bool",
    "int",
    "uint",
    "auto",
)
_DECL = re.compile(
    r"\b(" + "|".join(_DECL_KEYWORDS) + r")\s*(?:<[^;{}]*?>)?\s*\**\s*(\w+)\s*(?=[=;,\[\)])"
)
_HOST_SYMBOLS = ("std::", "numeric_limits", "c10::", "torch::", "__host__")


def kernel_functions(masked: str) -> list[dict[str, object]]:
    """解析 ``__global__`` kernel 定义：名字、形参、函数体区间。"""
    found: list[dict[str, object]] = []
    for match in _KERNEL_DEF.finditer(masked):
        name = match.group(1)
        params = match.group(2)
        body_start = match.end() - 1  # 指到 "{"
        body_end = _balanced(masked, body_start)
        found.append(
            {
                "name": name,
                "params": params,
                "body_start": body_start,
                "body_end": body_end,
                "line": _line_of(masked, match.start()),
            }
        )
    return found


def _param_names(params: str) -> list[str]:
    names: list[str] = []
    for piece in params.split(","):
        piece = piece.split("=")[0].strip()
        match = re.search(r"(\w+)\s*(?:\[[^\]]*\])?\s*$", piece)
        if match:
            names.append(match.group(1))
    return names


def _top_level_declarations(masked: str, start: int, end: int) -> list[tuple[str, int]]:
    """函数体顶层（brace/paren 深度 0）的声明：返回 (名字, 绝对下标)。"""
    body = masked[start:end]
    # 预计算每个位置的花括号/圆括号深度
    brace = 0
    paren = 0
    depths: list[tuple[int, int]] = []
    for char in body:
        depths.append((brace, paren))
        if char == "{":
            brace += 1
        elif char == "}":
            brace = max(0, brace - 1)
        elif char == "(":
            paren += 1
        elif char == ")":
            paren = max(0, paren - 1)
    names: list[tuple[str, int]] = []
    for match in _DECL.finditer(body):
        position = match.start()
        if position >= len(depths):
            continue
        if depths[position] != (0, 0):
            continue
        names.append((match.group(2), start + position))
    return names


def check_source(source: str) -> list[Finding]:
    """对一份 AscendC 产物做静态检查；返回 findings（空列表 = 通过）。"""
    findings: list[Finding] = []
    if not source or not source.strip():
        return findings
    masked = mask(source)
    kernels = kernel_functions(masked)
    definitions = [str(item["name"]) for item in kernels]
    launches = list(_LAUNCH.finditer(masked))

    for match in launches:
        name = match.group(1)
        if name in set(definitions):
            continue
        findings.append(
            Finding(
                "launch_without_definition",
                f"launch 了未在本文件定义的 kernel `{name}`（定义名与 launch 名不一致？）",
                _line_of(masked, match.start()),
            )
        )

    duplicate_defs = [name for name, count in Counter(definitions).items() if count > 1]
    for name in sorted(duplicate_defs):
        findings.append(Finding("duplicate_kernel", f"kernel `{name}` 被定义了多次", 0))

    for kernel in kernels:
        name = str(kernel["name"])
        line = int(kernel["line"])
        body_start = int(kernel["body_start"])
        body_end = kernel["body_end"]
        if body_end is None:
            findings.append(Finding("unterminated_kernel", f"kernel `{name}` 的函数体没有闭合", line))
            continue
        params = _param_names(str(kernel["params"]))
        declared: set[str] = set()
        for ident, position in _top_level_declarations(masked, body_start + 1, int(body_end)):
            where = _line_of(masked, position)
            if ident in params:
                findings.append(
                    Finding(
                        "param_shadow",
                        f"kernel `{name}` 的局部声明 `{ident}` 与形参同名（C++ 会报 redefinition；12-12 rownorm 事故）",
                        where,
                    )
                )
            elif ident in declared:
                findings.append(Finding("redeclared", f"kernel `{name}` 在同一层重复声明 `{ident}`", where))
            declared.add(ident)

    for match in _PLACEHOLDER.finditer(masked):
        findings.append(
            Finding(
                "unresolved_placeholder",
                f"模板占位符 {match.group(0)} 没有替换",
                _line_of(masked, match.start()),
            )
        )

    if masked.count("{") != masked.count("}"):
        findings.append(
            Finding(
                "unbalanced_braces",
                f"花括号不配平：{{={masked.count('{')} }}={masked.count('}')}",
                0,
            )
        )

    for kernel in kernels:
        body_start = int(kernel["body_start"])
        body_end = kernel["body_end"]
        if body_end is None:
            continue
        body = masked[body_start : int(body_end)]
        for token in _HOST_SYMBOLS:
            if token in body:
                findings.append(
                    Finding(
                        "host_symbol_in_kernel",
                        f"kernel `{kernel['name']}` 核内出现宿主机符号 `{token}`",
                        int(kernel["line"]),
                        severity="warning",
                    )
                )
                break
    return findings


__all__ = ["Finding", "check_source", "format_findings", "kernel_functions", "mask"]
