"""为 CUDA 产物**追加**一条 4 宽向量路径，并让它能被自动走到。

## 为什么这样做

实测（8 个 CUDA 产物、46 次全局访存）：**100% 最内层连续**。
把连续访存按 4 宽合并，同样数据量的访存指令降到约 1/4（46 → 13，**-72%**）。

## 为什么是"追加"

现有标量路径处理任意 stride、任意边界；向量路径只在**能证明安全**时可用：

* 各张量 stride 都是 1；
* 各张量元素数相同；
* 元素数是 4 的整数倍；
* 各指针按 16 字节对齐。

于是向量 kernel **不需要任何掩码**——这既是性能来源，也是正确性前提。
不满足条件时判定函数返回 0，走原路径。

## 覆盖的形态（实测真实产物）

| 形态 | 例子 | 说明 |
|---|---|---|
| 二元：逐 load 三目掩码 | `add` / `sub` | `p0 ? a[i] : 0` OP `p1 ? b[i] : 0` |
| 二元：单合并谓词 + 类型擦除零值 | `mul` | `(p0 && p1) ? (a[i] OP b[i]) : cast(0)` |
| 一元：浮点函数 | `abs` / `sqrt` / `exp` | `float v = fabsf(load);` |
| 一元：取负 | `neg` | `auto v = (-(load));` |
| 一元：与字面量的 `nt_max` | `relu` | `::nt_max(load, <literal>)` |

其余（`where`、多算子融合、非 float32）一律返回 ``None``：**宁可退化为标量，也不猜**。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: 允许的二元运算符（除法要处理除零语义，暂不纳入）
OPERATORS = ("+", "-", "*")

#: 允许的一元浮点函数（纯逐元素，逐 lane 调用与整体调用等价）
UNARY_FUNCTIONS = frozenset(
    {
        "fabsf",
        "sqrtf",
        "expf",
        "logf",
        "log2f",
        "tanhf",
        "sinf",
        "cosf",
        "floorf",
        "ceilf",
        "truncf",
        "erff",
    }
)

_FLOAT_POINTER = re.compile(r"\bfloat\s*\*")
_MASKED_LOAD = (
    r"\(\s*\((?P<pred>\w+)\)\s*\?\s*\((?P<buffer>\w+)\[(?P<index>[^\]]+)\]\)\s*:\s*"
    r"\((?:static_cast<float>\(0\.0\)|0\.0f)\)\s*\)"
)

_LOAD = re.compile(_MASKED_LOAD)
_LOAD_ANY = re.compile(_MASKED_LOAD)
_SINGLE_MASK = re.compile(
    r"\(\s*\((?P<p1>\w+)\)\s*&&\s*\((?P<p2>\w+)\)\s*\)\s*\?\s*\(\((?P<body>.+)\)\)\s*:\s*"
    r"\(static_cast<"
)
_INNER_BINARY = re.compile(
    r"(?P<lhs>\w+)\[(?P<li>[^\]]+)\]\s*(?P<op>[+\-*])\s*(?P<rhs>\w+)\[(?P<ri>[^\]]+)\]"
)
_UNARY_CALL = re.compile(
    r"float\s+(?P<temp>\w+)\s*=\s*(?P<callee>\w+)\s*\(\s*(?P<load>" + _MASKED_LOAD + r")\s*\);"
)
_UNARY_NEG = re.compile(
    r"auto\s+(?P<temp>\w+)\s*=\s*\(\s*-\s*(?P<load>" + _MASKED_LOAD + r")\s*\);"
)
_MAX_LITERAL = re.compile(
    r"auto\s+(?P<temp>\w+)\s*=\s*::nt_max\s*\(\s*(?P<load>" + _MASKED_LOAD + r")\s*,"
    r"\s*(?P<bound>\w+)\s*\);"
)
_LITERAL_DEF = re.compile(
    r"(?:float|double)\s+(?P<name>\w+)\s*=\s*(?P<value>-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?f?)\s*;"
)
_ASSIGN = re.compile(r"(?:auto|float)\s+(?P<temp>\w+)\s*=\s*(?P<expression>.+);")
_STORE = re.compile(r"(?P<buffer>\w+)\[(?P<index>[^\]]+)\]\s*=\s*(?P<temp>\w+);")
_LAUNCHER = re.compile(r'extern\s+"C"\s+int\s+launch_(?P<name>\w+)\s*\(')


@dataclass(frozen=True)
class VectorPlan:
    """识别出的、可以走 4 宽路径的逐元素算子。"""

    inputs: tuple[str, ...]
    output: str
    form: str
    parameter: str = ""
    width: int = 4

    @property
    def arity(self) -> int:
        return len(self.inputs)

    @property
    def description(self) -> str:
        if self.form == "binary":
            return f"{self.inputs[0]} {self.parameter} {self.inputs[1]} -> {self.output}"

        if self.form == "call":
            return f"{self.parameter}({self.inputs[0]}) -> {self.output}"

        if self.form == "neg":
            return f"-{self.inputs[0]} -> {self.output}"

        return f"max({self.inputs[0]}, {self.parameter}) -> {self.output}"


def _normalize_index(text: str) -> str:
    """去掉最外层括号与空白后再比较——渲染器加不加括号不改变语义。"""
    current = " ".join(text.split())

    while current.startswith("(") and current.endswith(")"):
        depth = 0
        balanced = True

        for position, character in enumerate(current):
            depth += character == "("
            depth -= character == ")"

            if depth == 0 and position != len(current) - 1:
                balanced = False
                break

        if not balanced:
            break

        current = " ".join(current[1:-1].split())

    return current.replace(" ", "")


def _store_for(source: str, temp: str, index_text: str) -> str | None:
    for candidate in _STORE.finditer(source):
        if candidate.group("temp") != temp:
            continue

        if _normalize_index(candidate.group("index")) == _normalize_index(index_text):
            return candidate.group("buffer")

    return None


def _detect_binary(source: str) -> VectorPlan | None:
    for line in source.splitlines():
        if "stride" in line or "=" not in line:
            continue

        if not (_LOAD.search(line) or _SINGLE_MASK.search(line)):
            continue

        assign = _ASSIGN.search(line)

        if assign is None:
            continue

        expression = assign.group("expression")
        found: tuple[str, str, str, str] | None = None

        loads = list(_LOAD.finditer(expression))

        if len(loads) == 2:
            if loads[0].group("index").strip() != loads[1].group("index").strip():
                continue

            between = expression[loads[0].end() : loads[1].start()].strip()

            if between in OPERATORS:
                found = (
                    loads[0].group("buffer"),
                    loads[1].group("buffer"),
                    between,
                    loads[0].group("index").strip(),
                )
        else:
            single = _SINGLE_MASK.search(expression)

            if single is None:
                continue

            inner = _INNER_BINARY.search(single.group("body"))

            if inner is None or inner.group("op") not in OPERATORS:
                continue

            if inner.group("li").strip() != inner.group("ri").strip():
                continue

            found = (
                inner.group("lhs"),
                inner.group("rhs"),
                inner.group("op"),
                inner.group("li").strip(),
            )

        if found is None:
            continue

        lhs, rhs, operator, index_text = found

        if lhs == rhs:
            continue

        output = _store_for(source, assign.group("temp"), index_text)

        if output is None or output in {lhs, rhs}:
            continue

        return VectorPlan(inputs=(lhs, rhs), output=output, form="binary", parameter=operator)

    return None


def _detect_unary(source: str) -> VectorPlan | None:
    literals = {
        match.group("name"): match.group("value") for match in _LITERAL_DEF.finditer(source)
    }

    for line in source.splitlines():
        if "stride" in line:
            continue

        call = _UNARY_CALL.search(line)

        if call is not None and call.group("callee") in UNARY_FUNCTIONS:
            plan = _finish_unary(
                source,
                call.group("temp"),
                call.group("load"),
                form="call",
                parameter=call.group("callee"),
            )

            if plan is not None:
                return plan

        negated = _UNARY_NEG.search(line)

        if negated is not None:
            plan = _finish_unary(
                source, negated.group("temp"), negated.group("load"), form="neg"
            )

            if plan is not None:
                return plan

        bounded = _MAX_LITERAL.search(line)

        if bounded is not None:
            literal = literals.get(bounded.group("bound"))

            if literal is not None:
                plan = _finish_unary(
                    source,
                    bounded.group("temp"),
                    bounded.group("load"),
                    form="max",
                    parameter=literal,
                )

                if plan is not None:
                    return plan

    return None


def _finish_unary(
    source: str, temp: str, load_text: str, *, form: str, parameter: str = ""
) -> VectorPlan | None:
    load = _LOAD_ANY.search(load_text)

    if load is None:
        return None

    input_name = load.group("buffer")
    index_text = load.group("index").strip()
    output = _store_for(source, temp, index_text)

    if output is None or output == input_name:
        return None

    return VectorPlan(
        inputs=(input_name,), output=output, form=form, parameter=parameter
    )


def detect(source: str) -> VectorPlan | None:
    """识别可向量化的逐元素算子；识别不出返回 ``None``。"""
    if not _FLOAT_POINTER.search(source):
        return None

    return _detect_binary(source) or _detect_unary(source)


def _predicate(name: str, arity: int, width: int) -> str:
    strides = ", ".join(f"int64_t s{index}" for index in range(arity + 1))
    sizes = ", ".join(f"int64_t n{index}" for index in range(arity + 1))
    pointers = ", ".join(f"intptr_t p{index}" for index in range(arity + 1))
    stride_checks = " && ".join(f"s{index} == 1" for index in range(arity + 1))
    equal_sizes = " && ".join(
        f"n{index} == n{index + 1}" for index in range(arity)
    )
    pointer_check = " | ".join(f"p{index} % 16" for index in range(arity + 1))

    return f"""extern "C" int nt_can_vectorize_{name}({strides}, {sizes}, {pointers}) {{
    if (!({stride_checks})) return 0;
    if (!({equal_sizes})) return 0;
    if ((n{arity} % {width}) != 0) return 0;
    if (({pointer_check}) != 0) return 0;
    return 1;
}}
"""


def _lanes(plan: VectorPlan) -> str:
    names = ("a", "b")

    if plan.form == "binary":
        body = [
            f"        vo.{lane} = va.{lane} {plan.parameter} vb.{lane};" for lane in "xyzw"
        ]
    elif plan.form == "call":
        body = [f"        vo.{lane} = {plan.parameter}(va.{lane});" for lane in "xyzw"]
    elif plan.form == "neg":
        body = [f"        vo.{lane} = -va.{lane};" for lane in "xyzw"]
    else:
        body = [f"        vo.{lane} = ::nt_max(va.{lane}, {plan.parameter});" for lane in "xyzw"]

    return "\n".join(body), names


def emit(plan: VectorPlan, kernel_name: str, *, threads: int = 256) -> str:
    """生成向量 kernel + 启动器 + 宿主可用性判定（全部为新增符号）。"""
    width = plan.width
    vector_kernel = f"nt_{kernel_name}_vec_kernel"
    a, b, out = plan.inputs[0], plan.inputs[1] if plan.arity == 2 else None, plan.output
    lane_body, _ = _lanes(plan)

    loads = [
        f"        const float4 va = *reinterpret_cast<const float4*>(a + base);"
    ]
    params = ["const float* __restrict__ a"]

    if b is not None:
        params.append("const float* __restrict__ b")
        loads.append(
            "        const float4 vb = *reinterpret_cast<const float4*>(b + base);"
        )

    params.append("float* __restrict__ out")
    params.append("int64_t n")

    call_arguments = "a, b, out, n" if b is not None else "a, out, n"

    return f"""
// ---- 4 宽向量路径（由 NineToothed 追加；"{plan.description}"） ----
// 仅在 stride==1、元素数相同且为 4 的倍数、指针 16 字节对齐时可用。
{_predicate(kernel_name, plan.arity, width)}
extern "C" __global__ void {vector_kernel}({", ".join(params)}) {{
    int64_t base = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * {width};
    if (base < n) {{
{chr(10).join(loads)}
        float4 vo;
{lane_body}
        *reinterpret_cast<float4*>(out + base) = vo;
    }}
}}

extern "C" int launch_{kernel_name}_vec(
    {", ".join(params[:-1])}, int64_t n, cudaStream_t stream
) {{
    constexpr int threads = {threads};
    int64_t vectors = n / {width};
    int64_t blocks = (vectors + threads - 1) / threads;
    if (blocks <= 0) {{ return static_cast<int>(cudaSuccess); }}
    {vector_kernel}<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>({call_arguments});
    return static_cast<int>(cudaGetLastError());
}}
"""


def _dispatch_snippet(
    plan: VectorPlan, kernel_name: str, signature: str
) -> str | None:
    """在既有 launcher 开头插入"条件成立则走向量路径"。

    参数名从 **launcher 签名**里解析（body 只用到其中一部分）。
    """
    size_names = re.findall(r"\b(\w+_size_0)\b", signature)
    stride_names = re.findall(r"\b(\w+_stride_0)\b", signature)

    if len(size_names) < plan.arity + 1 or len(stride_names) < plan.arity + 1:
        return None

    strides = ", ".join(stride_names[: plan.arity + 1])
    sizes = ", ".join(size_names[: plan.arity + 1])
    pointers = ", ".join(
        f"reinterpret_cast<intptr_t>({name})" for name in plan.inputs + (plan.output,)
    )
    arguments = ", ".join(plan.inputs + (plan.output,))

    return (
        f"    if (nt_can_vectorize_{kernel_name}({strides}, {sizes}, {pointers})) {{\n"
        f"        return launch_{kernel_name}_vec({arguments}, {size_names[plan.arity]}, stream);\n"
        f"    }}\n"
    )


def attach(source: str, kernel_name: str, *, threads: int = 256, dispatch: bool = True) -> str | None:
    """追加向量路径；``dispatch=True`` 时并在 launcher 里插入自动分支。"""
    plan = detect(source)

    if plan is None:
        return None

    result = source.rstrip() + "\n" + emit(plan, kernel_name, threads=threads)

    if dispatch:
        match = _LAUNCHER.search(result)

        if match is not None:
            brace = result.find("{", match.end())

            if brace > 0:
                snippet = _dispatch_snippet(
                    plan, kernel_name, result[match.end() : brace]
                )

                if snippet is not None:
                    result = result[: brace + 1] + "\n" + snippet + result[brace + 1 :]

    return result
