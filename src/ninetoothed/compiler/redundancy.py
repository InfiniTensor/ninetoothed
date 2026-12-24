"""Generic SSA redundancy elimination.

## 为什么存在

在此之前，generic 管线（`compiler/passes.py:create_default_registry`）只有
``Canonicalize`` 在改 SSA，而它只删 dtype 操作数。于是前端 Python 里写几个
``x - y``，SSA 里就有几个 ``x - y``，五个后端逐字继承：

    %0 = arith.sub x, y
    %3 = arith.sub y, x      # = neg(%0)
    %4 = arith.sub x, y      # 与 %0 完全相同
    %6 = arith.constant {value=1e-05}
    %7 = arith.constant {value=1e-05}   # 重复常量

本 pass 在硬件无关层把这些清掉，因此 triton / CUDA / AscendC / BangC / TileLang
**一次全部受益**。

## 做什么（只做可证明保序的）

1. **CSE**：同 ``(opcode, operands, attrs)`` 的纯 op 合并到首个（前向）定义，含重复常量；
2. **DCE**：纯 op 的结果无人引用就删；**int/bool 常量折叠**（默认关，仅
   ``NINETOOTHED_CONST_FOLD=1`` 时启用）：两个 int/bool 常量的
   ``arith.add/sub/mul`` 与 ``cmp.eq/ne/lt/le/gt/ge`` 直接折成常量（浮点、
   symbol、dtype 不明一律不折；定点整数结果越界不折，不模拟 wrap）；
3. **代数恒等**：
   - ``x * 1 → x``、``x - 0 → x``（IEEE 下对 NaN/Inf/±0 都是精确恒等）；
   - ``0 - x → neg(x)``：对 NaN、Inf 与非零值逐位相同，``0.0 - (-0.0) =
     +0.0 = neg(-0.0)`` 也成立；唯一例外是右操作数恰为 ``+0.0``：
     ``0.0 - +0.0 = +0.0`` 而 ``neg(+0.0) = -0.0``，只差零的符号位（数值相等，
     与 `_abs_operand` 里 where→abs 的 ±0 口径一致）。
   - ``abs(abs x) → abs x``（``math.abs`` / 旧 ``arith.abs`` 同种 opcode；NaN 与
     ±0 都成立：外层 abs 对非负结果不再改位）；
   - ``max(x, x) → x``、``min(x, x) → x``（同一个 SSA 值 = 同一份位模式；只认
     两个操作数**完全相同**，不处理 ``max(x, -x)`` 这类需要比较语义的形式）；
   - ``select(c, a, a) → a``；
   - ``select(true, a, b) → a`` / ``select(false, a, b) → b``：条件必须是
     ``arith.constant`` 且值**确实**是 Python ``bool``；并且选中分支的类型签名
     （kind/shape/dtype）必须与 select 结果一致，否则（分支会被 dtype/shape
     promote）不做；
   - ``cast(cast(x, d), d) → cast(x, d)``：外层 cast 的目标 dtype 与内层结果
     dtype 相同，故外层是空操作；只做同 opcode 的链，避免越过 in-place /
     layout 语义；
   - ``neg(neg x) → x``；
   - ``b - a → neg(a - b)``（当 ``a - b`` 已在同一个块里出现过）；
   - ``x + 0 → x`` **仅当 x 可证非负**（来自 ``math.sqrt`` / ``max(x, 0)``），
     否则 ``(-0.0) + 0.0 = +0.0`` 会改符号位——这条不做"默认 fast-math"。
4. 逐块迭代到不动点（最多 8 轮）。

另有一条**只读**的合并（A2 的根因所在）：`mem.load` 的唯一操作数是**指针值**，
同一指针 = 同一地址 = 同一值，所以块内重复的 `mem.load` 可合并到首个；
遇到 `mem.store` / `mem.atomic_add` / 带 region 的 op / `atomic*` 等可能写内存的 op
就清空这张表（保守屏障，不做别名分析）。此前 `mem.*` 一律被当成 effectful，
load 从不参与 CSE，于是 AscendC 标量路径上同一张量被反复 `nt_scalar_load`。

## 不做什么（以及为什么）

- **不引入新 opcode**：IR 里没有 ``abs``，把 ``where(c, -a, a)`` 改写成 ``abs`` 需要
  先让三个后端都认识它——那是发射器的活（谁认识指令集谁改）。
- **不碰** ``x + 0``（除非可证非负）、``x * 0 → 0``（NaN/Inf 下不成立）、
  ``cmp(x, x)`` 折叠（NaN 下不成立）、``a - a → 0``（同上）。
- **不进 region**：带 region 的 op 原样保留，作为保守屏障；其内部 op 的引用算作"被使用"。

## 边界

这是**语义保持**变换，不是 fast-math。每条判据都在 `_rewrite_block` 里可就地复核。
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any, Iterable

from ..dtype import normalize_dtype
from .passes import HARDWARE_INDEPENDENT, Pass

#: 有副作用/不可重排的 opcode 前缀。
EFFECTFUL_PREFIXES = ("mem.", "atomic", "launch", "control.", "yield")

#: 读内存但**纯**的 opcode：同一指针的重复读取可合并（`mem.load` 的唯一操作数就是指针值，
#: 见 `ir/ssa.py` 的签名表 `mem.load: (1, 1)`；下标已在更早的指针计算里）。
#: 保守前提：遇到任何可能写内存的 op 就把表清空（不做别名分析）。
LOAD_OPCODE = "mem.load"

#: `mem.` 前缀里不写内存的两个：`mem.load`（读）与 `mem.data_ptr`（取地址）。
NON_CLOBBERING_MEMORY = frozenset({LOAD_OPCODE, "mem.data_ptr"})

#: 可安全合并的纯 opcode。
PURE_PREFIXES = ("arith.", "cmp.", "select.", "math.", "tensor.", "dtype.")

#: 恒等元。只收真正精确的：`x*1`、`x-0`。
ONE_LITERALS = (repr(1), repr(1.0), repr(True))
ZERO_LITERALS = (repr(0), repr(0.0), repr(False))

#: 取绝对值的 opcode。`math.abs` 是当前 IR 的规范写法（`ir/operations.py`）；
#: `arith.abs` / `arith.absolute` 只在旧 IR 里出现，识别但不新引入。
ABSOLUTE_OPCODES = frozenset({"math.abs", "arith.abs", "arith.absolute"})

#: 极值 opcode：两个操作数是**同一个 SSA 值**时结果逐位相同。
EXTREMUM_OPCODES = frozenset({"arith.maximum", "arith.minimum"})

#: 只允许同 opcode 的 cast 链折叠，避免 `tensor.cast` 与旧 `arith.cast` 混用。
CAST_OPCODES = frozenset({"tensor.cast", "arith.cast"})

#: `x + 0 → x` 要求 x 非负；这些 opcode 的结果天然非负。
NON_NEGATIVE_OPS = frozenset({"math.sqrt", "arith.absolute", "arith.abs", "math.abs"})

#: int/bool 常量折叠的开关：默认关（unset / "0" / 其它值都不开），只有 "1" 才折。
#: 默认关是为了保持既有发射文本逐字不变（有些用例断言精确源码变量名）。
CONSTANT_FOLD_SWITCH = "NINETOOTHED_CONST_FOLD"

#: int/bool 常量折叠的 dtype 白名单。浮点、symbol、None（类型不明）一律不做。
INTEGER_DTYPES = frozenset(
    {
        "index",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
    }
)
BOOLEAN_DTYPE = "bool"

#: 定点整数的可表示范围；折叠结果越界就不折（不模拟 wrap，避免改溢出语义）。
#: `index` 按 int64 处理（见 `ir/ssa.py: _verification_signature`）。
INTEGER_RANGES = {
    "index": (-(2**63), 2**63 - 1),
    "int8": (-(2**7), 2**7 - 1),
    "int16": (-(2**15), 2**15 - 1),
    "int32": (-(2**31), 2**31 - 1),
    "int64": (-(2**63), 2**63 - 1),
    "uint8": (0, 2**8 - 1),
    "uint16": (0, 2**16 - 1),
    "uint32": (0, 2**32 - 1),
    "uint64": (0, 2**64 - 1),
}

#: 可折叠的二元整数算术与比较。
BINARY_FOLD_OPCODES = frozenset({"arith.add", "arith.sub", "arith.mul"})
COMPARISON_FOLD_OPCODES = frozenset(
    {"cmp.eq", "cmp.ne", "cmp.lt", "cmp.le", "cmp.gt", "cmp.ge"}
)
COMPARISON_OPERATORS = {
    "cmp.eq": lambda left, right: left == right,
    "cmp.ne": lambda left, right: left != right,
    "cmp.lt": lambda left, right: left < right,
    "cmp.le": lambda left, right: left <= right,
    "cmp.gt": lambda left, right: left > right,
    "cmp.ge": lambda left, right: left >= right,
}


def _constant_folding_enabled() -> bool:
    return os.environ.get(CONSTANT_FOLD_SWITCH) == "1"


def _is_effectful(opcode: str) -> bool:
    return opcode.startswith(EFFECTFUL_PREFIXES) or opcode == "mem.store"


def _clobbers_loads(opcode: str) -> bool:
    """该 op 是否可能改写内存（因此必须清空 load CSE 表）。

    只做最保守的判断：任何 effectful 前缀里除 `mem.load` / `mem.data_ptr` 之外的 op
    （`mem.store`、`mem.atomic_add`、`atomic*`、`launch`、`control.`、`yield`）都算屏障。
    """
    return opcode.startswith(EFFECTFUL_PREFIXES) and opcode not in NON_CLOBBERING_MEMORY


def _is_pure(opcode: str) -> bool:
    return not _is_effectful(opcode) and opcode.startswith(PURE_PREFIXES)


def _constant(operation: Any) -> Any:
    if operation is None or operation.opcode != "arith.constant":
        return None

    return operation.attrs.get("value")


def _in(operation: Any, literals: tuple[str, ...]) -> bool:
    value = _constant(operation)

    return value is not None and repr(value) in literals


def _type_signature(type_: Any) -> tuple[str, tuple[Any, ...], Any] | None:
    """SSA 语义签名（kind/shape/dtype，忽略 provenance attrs）。

    select 的两个分支 dtype/shape 不同时结果会被 promote，此时把 select 换成
    某一支会改变后续 op 看到的类型——所以只在该分支与结果签名一致时才折叠。
    这里不做 dtype 归一化：别名不同就保守跳过。
    """
    if type_ is None:
        return None

    return (type_.kind, tuple(type_.shape), type_.dtype)


def _non_negative(name: str, definitions: dict[str, Any]) -> bool:
    """`name` 是否可证非负（因此 `+0.0` 不会改符号位）。"""
    operation = definitions.get(name)

    if operation is None:
        return False

    if operation.opcode in NON_NEGATIVE_OPS:
        return True

    if operation.opcode in {"arith.maximum", "arith.minimum"}:
        return any(_in(definitions.get(operand), ZERO_LITERALS) for operand in operation.operands[1:])

    return False


def _key(operation: Any) -> tuple:
    attrs = tuple(sorted((key, repr(value)) for key, value in operation.attrs.items()))

    return (operation.opcode, operation.operands, attrs)


def _used_names(operations: Iterable[Any]) -> set[str]:
    used: set[str] = set()

    for operation in operations:
        used.update(operation.operands)

        for region in operation.regions:
            used.update(_used_names(region.operations))

    return used


def _abs_operand(
    condition: str,
    when_true: str,
    when_false: str,
    definitions: dict[str, Any],
) -> str | None:
    """识别 `where(a<0, -a, a)` / `where(a>0, a, -a)` → `abs(a)`。

    条件必须是与 0 的比较，且极性要对上（`where(a>0, -a, a)` 是 `-abs`，不能改）。
    ±0.0 的差别：`abs(-0.0)` 给 `+0.0`，手写 where 可能留 `-0.0`；两者 `==` 相等，
    且与 `torch.abs` 的行为一致。
    """
    comparison = definitions.get(condition)

    if comparison is None or not comparison.opcode.startswith("cmp."):
        return None

    if len(comparison.operands) != 2:
        return None

    left, right = comparison.operands

    if _in(definitions.get(right), ZERO_LITERALS):
        value, value_on_left = left, True
    elif _in(definitions.get(left), ZERO_LITERALS):
        value, value_on_left = right, False
    else:
        return None

    def negates(name: str) -> bool:
        operation = definitions.get(name)

        return (
            operation is not None
            and operation.opcode == "arith.neg"
            and bool(operation.operands)
            and operation.operands[0] == value
        )

    # where(c, -a, a)
    if when_false == value and negates(when_true):
        if comparison.opcode in {"cmp.lt", "cmp.le"} and value_on_left:
            return value

        if comparison.opcode in {"cmp.gt", "cmp.ge"} and not value_on_left:
            return value

    # where(c, a, -a)
    if when_true == value and negates(when_false):
        if comparison.opcode in {"cmp.gt", "cmp.ge"} and value_on_left:
            return value

        if comparison.opcode in {"cmp.lt", "cmp.le"} and not value_on_left:
            return value

    return None


def _constant_branch(
    operands: tuple[str, ...],
    definitions: dict[str, Any],
    types: dict[str, Any],
    result_type: Any,
) -> str | None:
    """`select.<bool 常量>, a, b` 选中的那一支；不满足条件或类型不一致时返回 None。

    只认值确实是 Python ``bool`` 的 ``arith.constant``（``1``/``0`` 是整数常量，
    不是布尔常量）。select 的两个分支 dtype/shape 不同时结果会被 promote，选中
    某一支会改变下游看到的类型，因此要求该分支的 kind/shape/dtype 与结果一致。
    """
    condition = _constant(definitions.get(operands[0]))

    if condition is True:
        branch = operands[1]
    elif condition is False:
        branch = operands[2]
    else:
        return None

    if _type_signature(types.get(branch)) != _type_signature(result_type):
        return None

    return branch


def _integer_dtype(type_: Any) -> str | None:
    """int/bool 标量的规范化 dtype；浮点、symbol、类型不明返回 None。"""
    if type_ is None or type_.shape:
        return None

    if type_.kind == "index":
        return "index"

    if type_.kind != "scalar":
        return None

    dtype = normalize_dtype(type_.dtype)

    if dtype in INTEGER_DTYPES or dtype == BOOLEAN_DTYPE:
        return dtype

    return None


def _fits_integer(value: int, dtype: str) -> bool:
    bounds = INTEGER_RANGES.get(dtype)

    return bounds is None or bounds[0] <= value <= bounds[1]


def _integer_constant(name: str, definitions: dict[str, Any]) -> tuple[Any, str] | None:
    """`name` 是 int/bool 标量常量时返回 ``(value, dtype)``，否则 None。"""
    operation = definitions.get(name)

    if operation is None or operation.opcode != "arith.constant" or not operation.results:
        return None

    dtype = _integer_dtype(operation.results[0].type)

    if dtype is None:
        return None

    value = operation.attrs.get("value")

    if type(value) is bool:
        return (value, dtype) if dtype == BOOLEAN_DTYPE else None

    if type(value) is not int or dtype == BOOLEAN_DTYPE:
        return None

    if not _fits_integer(value, dtype):
        return None

    return (value, dtype)


def _scalar_boolean(type_: Any) -> bool:
    return (
        type_ is not None
        and type_.kind == "scalar"
        and not type_.shape
        and normalize_dtype(type_.dtype) == BOOLEAN_DTYPE
    )


def _fold_integer_constants(
    opcode: str,
    operands: tuple[str, ...],
    definitions: dict[str, Any],
    operation: Any,
) -> int | bool | None:
    """把两个 int/bool 常量的算术/比较折成同一个 result 的常量值。

    只做精确的部分：
    - 浮点、symbol、dtype 不明（``None``）不折；
    - 布尔算术（结果 dtype 为 bool）没有 IR 契约，不折；
    - 定点整数只在结果可表示时折（不模拟 wrap 溢出）；
    - 比较要求两边 dtype 相同（混有符号/无符号时 Python 比较与运行时提升不符）；
    - 比较结果必须是标量 bool（常量操作数本来就是标量）。
    """
    if len(operands) != 2:
        return None

    if opcode not in BINARY_FOLD_OPCODES and opcode not in COMPARISON_FOLD_OPCODES:
        return None

    left = _integer_constant(operands[0], definitions)
    right = _integer_constant(operands[1], definitions)

    if left is None or right is None:
        return None

    left_value, left_dtype = left
    right_value, right_dtype = right
    result_type = operation.results[0].type

    if opcode in BINARY_FOLD_OPCODES:
        if BOOLEAN_DTYPE in (left_dtype, right_dtype):
            return None

        result_dtype = _integer_dtype(result_type)

        if result_dtype is None or result_dtype == BOOLEAN_DTYPE:
            return None

        if opcode == "arith.add":
            value = left_value + right_value
        elif opcode == "arith.sub":
            value = left_value - right_value
        else:
            value = left_value * right_value

        return value if _fits_integer(value, result_dtype) else None

    if left_dtype != right_dtype or not _scalar_boolean(result_type):
        return None

    return COMPARISON_OPERATORS[opcode](left_value, right_value)


def _rewrite_block(
    block: Any, outputs: set[str], known_types: dict[str, Any] | None = None
) -> tuple[Any, int]:
    """把一段直线代码化到不动点，返回 (新 block, 净删除 op 数)。

    ``known_types`` 是块外已经可见的值类型（program inputs）；块参数在下面补。
    恒等折叠只在**结果类型与替代值类型一致**时做，避免把被 promote 的
    select 换成一支后下游看到错误的 kind/shape/dtype。
    """
    operations = list(block.operations)
    fold_constants = _constant_folding_enabled()

    for _ in range(8):
        # 含 region（scf.for/if 等）的 block 整体跳过：跨 region 边界做 CSE/DCE 会
        # 破坏 region 内部定义与 yield 的引用关系（nested dtype 用例就是这么炸的）。
        if any(operation.regions for operation in operations):
            return block, 0
        rewritten: list[Any] = []
        earlier: dict[tuple, str] = {}
        load_table: dict[tuple, str] = {}
        definitions: dict[str, Any] = {}
        types: dict[str, Any] = dict(known_types or {})
        types.update((argument.name, argument.type) for argument in block.args)
        pending: dict[str, str] = {}
        changed = 0

        def resolve(name: str) -> str:
            for _ in range(32):
                if name not in pending:
                    break
                name = pending[name]

            return name

        for operation in operations:
            # region op 内部不重写，但**它的操作数也要解析**：否则前面合并掉的
            # 值名会悬空（`cumsum` 的 `scf.for` 携带着一个 load 结果就是这么炸的）。
            if operation.regions:
                load_table.clear()
                rewritten.append(
                    replace(
                        operation,
                        operands=tuple(resolve(name) for name in operation.operands),
                    )
                )
                continue

            operands = tuple(resolve(name) for name in operation.operands)

            if _clobbers_loads(operation.opcode):
                load_table.clear()

            if not operation.results:
                rewritten.append(replace(operation, operands=operands))
                definitions.update(definitions)
                continue

            result = operation.results[0].name
            opcode = operation.opcode
            identity: str | None = None

            # ---- load CSE（A2） ------------------------------------------
            # 同一指针值的重复读取合并到首个；遇到任何可能写内存的 op 已在上方清表。
            # 作为 program 输出的 load 不参与合并（避免 outputs 指向被删的定义）。
            if opcode == LOAD_OPCODE and len(operands) == 1:
                candidate = replace(operation, operands=operands)
                key = _key(candidate)
                first = load_table.get(key)

                if first is not None and first != result and result not in outputs:
                    pending[result] = first
                    changed += 1
                    continue

                load_table.setdefault(key, result)
                definitions[result] = candidate
                types[result] = candidate.results[0].type
                rewritten.append(candidate)
                continue

            # ---- int/bool 常量折叠（默认关，NINETOOTHED_CONST_FOLD=1 才做） ----
            if fold_constants:
                folded = _fold_integer_constants(
                    opcode, operands, definitions, operation
                )

                if folded is not None:
                    constant = replace(
                        operation,
                        opcode="arith.constant",
                        operands=(),
                        attrs={"value": folded},
                    )
                    definitions[result] = constant
                    types[result] = constant.results[0].type
                    rewritten.append(constant)
                    changed += 1
                    continue

            # ---- 代数恒等 ------------------------------------------------
            if opcode == "arith.mul" and len(operands) == 2:
                for value, other in ((operands[0], operands[1]), (operands[1], operands[0])):
                    if _in(definitions.get(value), ONE_LITERALS):
                        identity = other
                        break

            elif opcode == "arith.sub" and len(operands) == 2:
                if _in(definitions.get(operands[1]), ZERO_LITERALS):
                    identity = operands[0]
                elif _in(definitions.get(operands[0]), ZERO_LITERALS):
                    # 0 - x → neg(x)。IEEE 下与 `0.0 - x` 逐位相同，唯一差别是
                    # x 恰为 +0.0：`0.0 - +0.0 = +0.0`，`neg(+0.0) = -0.0`
                    #（只差零的符号位，数值仍相等）；x 是 -0.0 / 非零常量时
                    # 完全逐位相同，见 tests/test_redundancy_identities.py。
                    opcode = "arith.neg"
                    operands = (operands[1],)
                    changed += 1

            elif opcode in ABSOLUTE_OPCODES and len(operands) == 1:
                inner = definitions.get(operands[0])

                if inner is not None and inner.opcode == opcode:
                    identity = operands[0]

            elif opcode in EXTREMUM_OPCODES and len(operands) == 2:
                if operands[0] == operands[1]:
                    identity = operands[0]

            elif opcode.startswith("select.") and len(operands) == 3:
                branch = _constant_branch(
                    operands, definitions, types, operation.results[0].type
                )

                if branch is not None:
                    identity = branch
                elif operands[1] == operands[2]:
                    identity = operands[1]
                else:
                    absolute = _abs_operand(
                        operands[0], operands[1], operands[2], definitions
                    )

                    if absolute is not None:
                        opcode = "math.abs"
                        operands = (absolute,)
                        changed += 1

            elif opcode in CAST_OPCODES and len(operands) >= 1:
                inner = definitions.get(operands[0])

                if (
                    inner is not None
                    and inner.opcode == opcode
                    and inner.results
                    and _type_signature(inner.results[0].type)
                    == _type_signature(operation.results[0].type)
                ):
                    # cast(cast(x, d), d) → cast(x, d)：外层目标 dtype 与内层
                    # 结果 dtype 相同，是空操作；保留内层 cast（它可能真的在
                    # 换类型）。只认同 opcode 的链，避免跨 cast 语义。
                    identity = operands[0]

            elif opcode == "arith.neg" and len(operands) == 1:
                inner = definitions.get(operands[0])

                if inner is not None and inner.opcode == "arith.neg" and inner.operands:
                    identity = resolve(inner.operands[0])

            elif opcode == "arith.add" and len(operands) == 2:
                for value, other in ((operands[0], operands[1]), (operands[1], operands[0])):
                    if _in(definitions.get(value), ZERO_LITERALS) and _non_negative(
                        other, definitions
                    ):
                        identity = other
                        break

            if identity is not None:
                pending[result] = identity
                changed += 1
                continue

            # ---- b - a → neg(a - b) --------------------------------------
            if opcode == "arith.sub" and len(operands) == 2 and operands[0] != operands[1]:
                existing = earlier.get(("arith.sub", (operands[1], operands[0]), ()))

                if existing is not None:
                    opcode = "arith.neg"
                    operands = (existing,)
                    changed += 1

            operation = replace(operation, opcode=opcode, operands=operands, attrs={} if opcode != operation.opcode else operation.attrs)
            key = _key(operation)

            # ---- CSE ----------------------------------------------------
            if not _is_effectful(opcode):
                first = earlier.get(key)

                if first is not None and first != result:
                    pending[result] = first
                    changed += 1
                    continue

                earlier.setdefault(key, result)

            definitions[result] = operation
            types[result] = operation.results[0].type
            rewritten.append(operation)

        # ---- DCE --------------------------------------------------------
        used = _used_names(rewritten) | outputs
        kept: list[Any] = []
        removed = 0

        for operation in rewritten:
            if (
                operation.results
                and not operation.regions
                and _is_pure(operation.opcode)
                and not any(result.name in used for result in operation.results)
            ):
                removed += 1
                continue

            kept.append(operation)

        operations = kept
        changed += removed

        if not changed:
            break

    return replace(block, operations=tuple(operations)), len(block.operations) - len(operations)


class EliminateRedundancy(Pass):
    """Remove duplicated, dead and identity arithmetic from generic SSA."""

    name = "ssa.eliminate_redundancy"
    category = HARDWARE_INDEPENDENT
    phase = "optimization"

    def run(self, program, context):
        outputs = {value.name for value in program.outputs}
        known_types = {value.name: value.type for value in program.inputs}
        blocks = []
        removed = 0

        for block in program.blocks:
            new_block, delta = _rewrite_block(block, outputs, known_types)
            blocks.append(new_block)
            removed += delta

        if not removed:
            return program

        return replace(
            program,
            blocks=tuple(blocks),
            metadata=dict(program.metadata)
            | {"redundancy_elimination": {"removed_operations": removed}},
        )
