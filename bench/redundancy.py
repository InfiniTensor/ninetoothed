"""冗余审计：在 SSA IR 与后端产物文本上找出「可消除的重复计算」。

## 为什么存在

NineToothed 的 SSA 管线只有 `Canonicalize`（只清 dtype 操作数）、`AnalyzeEffects`、
`SelectSchedule`、`DecomposeLinalg`、`ValidateTargetCapabilities`
（见 `ninetoothed/compiler/passes.py:create_default_registry`）。
**没有 CSE、没有 DCE、没有常量折叠、没有代数规范化、没有 load CSE。**

结果是前端 Python 里写了几个 `x - y`，产物里就出现几个 `x - y`，逐后端一模一样：

    %0 = arith.sub x, y
    %3 = arith.sub y, x      # = neg(%0)
    %4 = arith.sub x, y      # 与 %0 完全相同

本模块只做**检测**，不改任何东西：它给每个算子 × 每个后端打一份冗余账，
用来决定"先清哪条冗余"以及"清完值多少"。

## 三层

* ``IR``   —— SSA 块内逐 op 的重复/死码/代数等价，跨后端共享，改一次全平台收益；
* ``TEXT`` —— 产物文本上的重复访存、重复谓词、未化简的索引表达式（后端各自产生）；
* ``HOST`` —— 由 `bench/report.py` 的 dispatch floor 覆盖，这里不重复。

## 边界

纯静态。它证明"这段可以删"，但不证明"删了更快"——后者必须回 `bench/runner.py` 实测。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

# ---------------------------------------------------------------- 常量与词表

#: 有副作用、永不算冗余的 opcode 前缀/名字。
EFFECTFUL_PREFIXES = ("mem.", "atomic", "launch", "control.")
EFFECTFUL_NAMES = frozenset({"mem.store", "mem.load", "yield"})

#: 交换律可用的 opcode。
COMMUTATIVE = frozenset({"arith.add", "arith.mul", "arith.maximum", "arith.minimum"})

#: 常量 0 / 1 的识别（布尔与浮点统一按 repr 比）。
ZERO = {0, 0.0, False, "0", "0.0", "0.0f"}
ONE = {1, 1.0, True, "1", "1.0", "1.0f"}


def is_effectful(opcode: str) -> bool:
    if opcode in EFFECTFUL_NAMES:
        return True

    return opcode.startswith(EFFECTFUL_PREFIXES)


# ---------------------------------------------------------------- IR 层


def _walk(operations: Iterable[Any]) -> Iterable[Any]:
    """展平所有 op（含嵌套 region）。"""
    for operation in operations:
        yield operation

        for region in getattr(operation, "regions", ()) or ():
            yield from _walk(region.operations)


def _const_value(operation: Any) -> Any:
    if operation.opcode != "arith.constant":
        return None

    return operation.attrs.get("value")


def _is_const(operation: Any, needles: set) -> bool:
    value = _const_value(operation)

    return value is not None and repr(value) in needles


def _key(operation: Any) -> tuple:
    """CSE 等价键：opcode + 操作数 + 属性（属性不可哈希就 repr）。"""
    attrs = tuple(sorted((k, repr(v)) for k, v in operation.attrs.items()))

    return (operation.opcode, operation.operands, attrs)


@dataclass(frozen=True)
class Rule:
    """一条冗余规则的一句话说明，报告里直接引用。"""

    name: str
    layer: str
    why: str
    fix: str


RULES: dict[str, Rule] = {
    "ir.cse": Rule("ir.cse", "ir", "同一表达式被定义多次（含重复常量）", "块内 CSE：后定义改指向首个定义"),
    "ir.dead": Rule("ir.dead", "ir", "结果从未被引用的纯 op", "DCE"),
    "ir.algebra": Rule(
        "ir.algebra",
        "ir",
        "代数恒等：a-b 的正反版、where(c,-a,a)=abs(a)、x+0/x*1、cmp(x,x)、夹逼越界",
        "代数规范化 + 恒等折叠",
    ),
    "text.load_dup": Rule("text.load_dup", "text", "同一 (张量, 下标) 被重复访存", "load CSE：一表达式一次访存"),
    "text.stmt_dup": Rule("text.stmt_dup", "text", "产物里逐字相同的语句重复出现", "交给上一条 + IR 层解决"),
    "text.pred_conj": Rule(
        "text.pred_conj",
        "text",
        "谓词由 3 项合取拼成，其中 2 项在循环边界下恒真",
        "谓词化简：outer<ceil / inner<BLOCK 用循环不变式消掉",
    ),
    "text.ceil_idiom": Rule(
        "text.ceil_idiom",
        "text",
        "ceil(S/B) 被展开成 S-(B-1)-1+B-1 形式",
        "抽成 S-1 再除，或直接 int ceildiv",
    ),
    "text.index_mul": Rule("text.index_mul", "text", "同一下标乘 stride 重复计算", "下标表达式提升为一次"),
    "text.unused_param": Rule("text.unused_param", "text", "函数签名里传了但函数体不用的参数", "参数裁剪"),
}


def ir_report(program: Any) -> dict[str, Any]:
    """对一份 SSA program 做冗余审计。返回计数，不改 program。"""
    if program is None:
        return {"ops": 0, "removable": 0, "rules": {}, "samples": []}

    operations = [op for block in program.blocks for op in _walk(block.operations)]

    used: set[str] = set()

    for operation in operations:
        used.update(operation.operands)

    used.update(value.name for value in getattr(program, "outputs", ()))

    counts: dict[str, int] = {}
    samples: list[dict[str, str]] = []

    def hit(rule: str, operation: Any, detail: str) -> None:
        counts[rule] = counts.get(rule, 0) + 1

        if len(samples) < 12:
            samples.append({"rule": rule, "op": operation.opcode, "detail": detail})

    # --- CSE / 重复常量 -------------------------------------------------
    seen: dict[tuple, str] = {}

    for operation in operations:
        if not operation.results or is_effectful(operation.opcode):
            continue

        key = _key(operation)
        first = seen.get(key)

        if first is None:
            seen[key] = operation.results[0].name
            continue

        hit("ir.cse", operation, f"{operation.results[0].name} == {first}")

    # --- DCE ------------------------------------------------------------
    for operation in operations:
        if is_effectful(operation.opcode) or not operation.results:
            continue

        if not any(result.name in used for result in operation.results):
            hit("ir.dead", operation, operation.results[0].name)

    # --- 代数等价 -------------------------------------------------------
    by_result = {operation.results[0].name: operation for operation in operations if operation.results}
    definitions: dict[tuple, Any] = {}

    for operation in operations:
        definitions.setdefault((operation.opcode,) + operation.operands, operation)

    for operation in operations:
        opcode = operation.opcode
        operands = operation.operands

        if opcode == "arith.sub" and len(operands) == 2:
            left, right = operands

            if (opcode, right, left) in definitions and right != left:
                hit("ir.algebra", operation, f"{left}-{right} 与反序版本重复（应为 neg）")

            if right in by_result and _is_const(by_result[right], ZERO):
                hit("ir.algebra", operation, f"{left}-0")

            if left in by_result and _is_const(by_result[left], ZERO):
                hit("ir.algebra", operation, f"0-{right}")

        elif opcode in {"arith.add", "arith.mul"} and len(operands) == 2:
            left, right = operands
            identity = ZERO if opcode == "arith.add" else ONE
            absorbing = ONE if opcode == "arith.add" else ZERO

            for value, other in ((left, right), (right, left)):
                if value in by_result and _is_const(by_result[value], identity):
                    hit("ir.algebra", operation, f"{opcode} 的恒等元 {value}")

                if value in by_result and _is_const(by_result[value], absorbing):
                    hit("ir.algebra", operation, f"{opcode} 的零元 {value}")

            if left == right:
                hit("ir.algebra", operation, f"{opcode} 同操作数")

        elif opcode in {"arith.neg", "arith.abs", "arith.reciprocal"}:
            if len(operands) == 1:
                source = by_result.get(operands[0])

                if source is not None and source.opcode in {opcode, "arith.neg"}:
                    hit("ir.algebra", operation, f"{opcode}({opcode})")

        elif opcode in {"arith.maximum", "arith.minimum"} and len(operands) == 2:
            if operands[0] == operands[1]:
                hit("ir.algebra", operation, f"{opcode} 同操作数")

            # clamp(x, lo, hi) 其中 lo > hi：结果恒为 lo 或 min 先命中
            inner = by_result.get(operands[0])
            other = by_result.get(operands[1])
            lo = _const_value(inner) if inner is not None else None
            hi = _const_value(other) if other is not None else None

            if inner is not None and inner.opcode == "arith.minimum" and lo is not None and hi is not None:
                if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and hi <= lo:
                    hit("ir.algebra", operation, f"maximum(minimum(x,{lo}),{hi}) 全被 {hi} 夹住")

            if inner is not None and inner.opcode == "arith.maximum" and lo is not None and hi is not None:
                if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and hi <= lo:
                    hit("ir.algebra", operation, f"minimum(maximum(x,{lo}),{hi}) 全被 {hi} 夹住")

        elif opcode.startswith("cmp.") and len(operands) == 2:
            if operands[0] == operands[1]:
                hit("ir.algebra", operation, f"{opcode} 自比较")

        elif opcode.startswith("select.") and len(operands) == 3:
            _, when_true, when_false = operands

            if when_true == when_false:
                hit("ir.algebra", operation, "select 两支相同")
                continue

            true_op = by_result.get(when_true)
            false_op = by_result.get(when_false)

            if (
                true_op is not None
                and true_op.opcode == "arith.neg"
                and true_op.operands
                and true_op.operands[0] == when_false
            ):
                hit("ir.algebra", operation, "where(c,-a,a) = abs(a)")

            if (
                false_op is not None
                and false_op.opcode == "arith.neg"
                and false_op.operands
                and false_op.operands[0] == when_true
            ):
                hit("ir.algebra", operation, "where(c,a,-a) = copysign")

    removable = sum(counts.values())

    return {
        "ops": len(operations),
        "removable": removable,
        "ratio": round(removable / len(operations), 4) if operations else 0.0,
        "rules": dict(sorted(counts.items())),
        "samples": samples,
    }


# ---------------------------------------------------------------- TEXT 层

_CEIL_IDIOM = re.compile(r"\((\w+) - \((\w+) - 1\) - 1 \+ \2 - 1\)")
_PRED_DEF = re.compile(r"\bbool\s+(nt_pred_\d+|v\d+)\s*=\s*(.+?);\s*$", re.MULTILINE)
_KERNEL_START = re.compile(r'extern\s+"C"\s+__global__')
_LAUNCHER = re.compile(r'extern\s+"C"\s+int\s+launch_')
_TRITON_KERNEL = re.compile(r"@triton\.jit\s*\ndef\s+(\w+)\s*\(")
_STRIDE_MUL = re.compile(r"\*\s*(ninetoothed_\w*stride\w*)")


def _balanced(text: str, start: int) -> int:
    """从 `start` 处的 '(' 起，返回配对 ')' 之后的位置。"""
    depth = 0

    for index in range(start, len(text)):
        char = text[index]

        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1

            if depth == 0:
                return index + 1

    return len(text)


def _call_sites(text: str, name: str) -> list[str]:
    """所有 `name(...)` 的完整实参文本（含括号），用于判重。"""
    sites: list[str] = []
    start = 0

    while True:
        position = text.find(name + "(", start)

        if position < 0:
            return sites

        end = _balanced(text, position + len(name))
        sites.append(text[position:end])
        start = end


def _kernel_body(source: str, backend: str) -> str:
    """只取内核本体：C 家族切 __global__ 到 launcher；triton 切到下一个顶层 def。"""
    if backend == "triton":
        lines = source.splitlines()
        start = None

        for index, line in enumerate(lines):
            if line.startswith("@triton.jit"):
                start = index
                break

        if start is None:
            return source

        end = len(lines)

        for index in range(start + 1, len(lines)):
            if index > start + 1 and lines[index][:1] not in {"", " ", "\t", ")"}:
                end = index
                break

        return "\n".join(lines[start:end])

    start_match = _KERNEL_START.search(source)

    if start_match is None:
        return source

    end_match = _LAUNCHER.search(source)

    return source[
        start_match.start() : end_match.start() if end_match is not None else len(source)
    ]


def text_report(source: str, backend: str) -> dict[str, Any]:
    """对一份产物文本做冗余审计。只读文本。"""
    body = _kernel_body(source, backend)
    counts: dict[str, int] = {}
    samples: list[dict[str, str]] = []

    def hit(rule: str, count: int, detail: str) -> None:
        if count <= 0:
            return

        counts[rule] = counts.get(rule, 0) + count

        if len(samples) < 12:
            samples.append({"rule": rule, "detail": detail})

    # --- 重复访存 -------------------------------------------------------
    load_names = (
        ["tl.load("]
        if backend == "triton"
        else ["nt_scalar_load(", "DataCopyPad(", "DataCopy(", "tl.load("]
    )
    load_sites: list[str] = []

    for name in load_names:
        load_sites.extend(_call_sites(body, name.rstrip("(")))

    unique_loads = len(set(load_sites))
    hit("text.load_dup", len(load_sites) - unique_loads, f"{len(load_sites)} 次访存 / {unique_loads} 种")

    # --- 逐字重复语句 ---------------------------------------------------
    statements = [
        line.strip()
        for line in body.splitlines()
        if len(line.strip()) > 24
        and not line.strip().startswith(("if", "for", "while", "}", "//", "#"))
    ]
    hit("text.stmt_dup", len(statements) - len(set(statements)), f"{len(statements)} 条语句")

    # --- 谓词合取项 -----------------------------------------------------
    extra_conjuncts = 0
    predicate_defs = 0

    for _, expression in _PRED_DEF.findall(body):
        conjuncts = _top_level_conjuncts(expression)

        if len(conjuncts) < 2:
            continue

        predicate_defs += 1
        extra_conjuncts += len(conjuncts) - 1

    hit("text.pred_conj", extra_conjuncts, f"{predicate_defs} 个谓词，多出 {extra_conjuncts} 项合取")

    # triton 把谓词内联在每个访存里：`mask=(mask) & ((index) < size)`
    inline_conjuncts = body.count("mask=(mask) & (")
    hit("text.pred_conj", inline_conjuncts, f"{inline_conjuncts} 处内联合取掩码")

    # --- ceil 习语 ------------------------------------------------------
    hits = _CEIL_IDIOM.findall(source)
    hit("text.ceil_idiom", len(hits), f"{len(hits)} 处 ceil(S/B) 未化简")

    # --- 重复下标乘 -----------------------------------------------------
    stride_muls = _STRIDE_MUL.findall(body)
    hit("text.index_mul", len(stride_muls) - len(set(stride_muls)), f"{len(stride_muls)} 处下标乘 stride")

    # --- 未用参数 -------------------------------------------------------
    unused = _unused_parameters(body)

    if unused:
        hit("text.unused_param", len(unused), ", ".join(unused[:6]))

    return {
        "kernel_bytes": len(body),
        "artifact_bytes": len(source),
        "rules": dict(sorted(counts.items())),
        "samples": samples,
    }


def _top_level_conjuncts(expression: str) -> list[str]:
    """按顶层 `&&` / `&` 切合取项（跳过括号与三目里的）。"""
    parts: list[str] = []
    depth = 0
    current = ""
    index = 0

    while index < len(expression):
        char = expression[index]

        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1

        if depth == 0 and expression.startswith("&&", index):
            parts.append(current.strip())
            current = ""
            index += 2
            continue

        current += char
        index += 1

    parts.append(current.strip())

    return [part for part in parts if part]


def _unused_parameters(body: str) -> list[str]:
    """签名里有、函数体里没出现的参数名。"""
    open_paren = body.find("(")

    if open_paren < 0:
        return []

    close_paren = _balanced(body, open_paren)
    signature = body[open_paren + 1 : close_paren - 1]
    rest = body[close_paren:]

    names = []

    for raw in signature.split(","):
        token = raw.split("=")[0].split(":")[0].strip()

        if not token:
            continue

        name = token.split()[-1]

        if name and not name.isdigit():
            names.append(name)

    return [
        name
        for name in names
        if re.fullmatch(r"[A-Za-z_]\w*", name)
        and not re.search(rf"\b{re.escape(name)}\b", rest)
    ]


# ---------------------------------------------------------------- 汇总


#: 排序用的权重：一次重复访存 ≈ 一次重复谓词 ≈ 一条冗余 op。
WEIGHTS = {
    "ir.cse": 1.0,
    "ir.dead": 1.0,
    "ir.algebra": 1.0,
    "text.load_dup": 2.0,
    "text.stmt_dup": 0.5,
    "text.pred_conj": 1.5,
    "text.ceil_idiom": 0.5,
    "text.index_mul": 1.0,
    "text.unused_param": 0.5,
}


def score(rules: Mapping[str, int]) -> float:
    return round(sum(WEIGHTS.get(key, 1.0) * value for key, value in rules.items()), 2)


def merge(*reports: Mapping[str, Any]) -> dict[str, Any]:
    """把同一算子的多个后端报告合成一份（规则计数累加）。"""
    total: dict[str, int] = {}

    for report in reports:
        for key, value in (report.get("rules") or {}).items():
            total[key] = total.get(key, 0) + value

    return {"rules": dict(sorted(total.items())), "score": score(total)}
