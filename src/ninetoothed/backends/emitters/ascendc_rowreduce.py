"""AscendC 行归约 recipe：``out[row] = reduce(x[row, :])``（sum / max / min，可带常数缩放）。

## 覆盖什么

语料里 168 个 reduction 算子的大头是这种形态：入参 2D、出参 1D（或 keepdim 的
``(rows, 1)``）、沿最后一维归约，尾上最多再跟一层 ``/ k``（mean）或 ``* k``。默认
路径是"每个元素两次 DMA + 逐元素谓词"，1M 元素要 16 ms 量级；这里追加一个向量
内核：每 block 吃若干行，整行 DataCopy 进 UB，``ReduceSum`` / ``ReduceMax`` /
``ReduceMin`` 一次算完整行，标量读回后写一个 float 到输出。

## 为什么单独一个模块

行归约和行归一化（softmax/rms/layer）共用"每 block 若干行"的骨架，但归一化 recipe
需要匹配完整的计算图（减最大值、除和、sqrt…）。这里只接**单次归约 + 可选线性收尾**，
匹配面窄、可判定，失败了也不会污染既有 recipe。

## 判据（任一不满足即不命中）

* 单输出、单 store，dtype 均为 float32；归约之外**没有别的计算节点**
  （图里除 ``arith.constant`` 外只能出现 reduce / 缩放 / keepdim 视图 / 无损 cast）；
* 输入 2D、单变量；输出 1D，或 keepdim 视图出来的 ``(rows, 1)``；
* 归约轴必须是最后一维（``axis == 1``）；
* 归约长度（``value_types[输入]`` 的 tile 第二维）必须是静态宽度 W 且 8 的倍数、
  ``W <= MAX_COLS``；或者等于源张量最后一维符号（``tile((1, -1))`` 这种整行铺排，
  内核用运行时列宽 + 守卫 ``cols % 8 == 0 && cols <= MAX_COLS``）；
* 收尾只允许「除以常数」「乘常数」「除以/乘以 0 维 float 参数」（mean 的 ``/ dim``）；
* 行必须连续：``stride(-1) == 1`` 且 ``stride(0) == cols``（守卫里核对）。

## 两个曾经的坑（本模块已修）

1. 旧版把**所有** stride 都要求 ``== 1``，包括 2D 输入的行步长；连续 2D 输入的行步长
   就是列宽，所以那条守卫恒假——recipe 即使挂上也永远回退到标量体。
2. 旧版只认**静态**源列宽（``source_shape`` 是字面量），而语料里列宽全是运行时符号
   （``..._size_1``），所以 170 个 reduction 算子一个都没挂上。

## 2026-12-11 扩面（新形态默认关）

在第一版「单次归约 + 收尾」之外，按 family 加了 6 组新形态，**默认关**、各自一个
``NINETOOTHED_ASCENDC_ROWREDUCE_*`` 开关、命中才追加；默认口径下旧 103 个命中与产物逐项不变。

* ``_BOOL``：``cmp.ne(reduce.max/min(x,1), 0)`` → ``row-any`` / ``row-all``（any/all 5 个）；
* ``_SIGMOID``：``sum(1/(1+exp(0-x)))`` → 行内 ``Muls/Exp/Adds/Div`` 后一次 ReduceSum（``row-sigmoid[-mean]``，8 个）；
* ``_LOGSUMEXP``：``max + log(sum(exp(x-max)))`` → 两遍归约 + 标量 ``nt_log``（``row-logsumexp`` / ``row-logmeanexp``，9 个）；
* ``_EXTRA``：``sqrt(sum(x*x)+eps)``、``1/rsqrt(...)``、``block_size()`` 元参数切块（amax）（6 个）；
* ``_TWOPASS``：``E[x*x]-E[x]^2``（var/std）与 ``sum|x|/sqrt(sum(x*x)+eps)``（l1_l2_ratio）（6 个）；
* ``_OUTROW``：2D **整行输出**：center / normalize / normalize_l2 / normalize_rms /
  log_softmax（inline 与 CSE 共享 centered 两种写法）/ softmin / _safe_softmax / softmax_entropy
  （熵走 1D 输出 + 三遍归约）（23 个，``row-out-*`` / ``row-softmax-entropy``）；
* ``_MULTI``：**两输入**行归约：``pairwise_distance`` / ``pdist``（``sqrt(sum(((x-y)+eps)^2))``）
  与 ``cosine_similarity``（三个 ReduceSum + 标量收尾）（3 个，``row-pairwise-distance`` / ``row-cosine-similarity``）。

新形态与本模块既有路径共用 ``_head`` / ``_strip`` / ``_finish`` 的判定与守卫风格；
``_finish(..., allow_full_row=True)`` 用于整行输出（写回收紧 ``out`` 的列数/步长/行数守卫），
``allow_meta_extent=True`` 只放行 ``block_size()`` 元参数切块且 ``outer_axes`` 仅行一维的形态。
以上均只做过**本机离线自检**（产物结构 + launcher 守卫用真实 CPU 形状/步长代值求值），
未真机对拍；打开新开关前建议先按原 recipe 的方式补一次 910B2 ``bad=0``。

## 开关

``NINETOOTHED_ASCENDC_ROWREDUCE``，默认**开**（2026-12-10 产物本体在 910B2 上 `bad=0`：
4096×256 与 2048×512 三算子 `bad=0`，快于 torch 1.3–2.2×）。静/动态列宽两条路径共用
同一段指令序列，动态路径只是把 ``NT_COLS`` 从 ``constexpr`` 换成守卫过的运行时值。

``NINETOOTHED_ASCENDC_ROWREDUCE_VECSTORE``（默认 **0**，实验）：简单归约（``_render``）的输出
从"逐行 GM ``SetValue``"改为"UB 内聚合 + 每批一次 ``DataCopyPad``"；只影响 1D 输出、不需要
改 block 分发/行批大小。**在 910B2 上做过 bad=0 + 性能 A/B 之前不要默认打开**
（验收矩阵见 ``代码实现/rowreduce-向量写回-方案.md``）。
"""

from __future__ import annotations

import os
import re

from ninetoothed.backends.emitters import ssa as _ssa

_normalize_dtype = _ssa.normalize_dtype

SWITCH = "NINETOOTHED_ASCENDC_ROWREDUCE"

#: 2026-12-11 扩面：新形态一律**默认关**、各自独立开关、命中才追加；旧 103 个命中只看
#: ``SWITCH``（默认开），因此默认口径下产物与命中逐项不变。
SWITCH_SIGMOID = "NINETOOTHED_ASCENDC_ROWREDUCE_SIGMOID"
SWITCH_BOOL = "NINETOOTHED_ASCENDC_ROWREDUCE_BOOL"
SWITCH_LOGSUMEXP = "NINETOOTHED_ASCENDC_ROWREDUCE_LOGSUMEXP"
SWITCH_EXTRA = "NINETOOTHED_ASCENDC_ROWREDUCE_EXTRA"
SWITCH_TWOPASS = "NINETOOTHED_ASCENDC_ROWREDUCE_TWOPASS"
SWITCH_OUTROW = "NINETOOTHED_ASCENDC_ROWREDUCE_OUTROW"
SWITCH_MULTI = "NINETOOTHED_ASCENDC_ROWREDUCE_MULTI"
SWITCH_DOT = "NINETOOTHED_ASCENDC_ROWREDUCE_DOT"
SWITCH_VECSTORE = "NINETOOTHED_ASCENDC_ROWREDUCE_VECSTORE"

#: 新形态（默认关）的开关表，供 attach 逐个尝试。
_NEW_SWITCHES = (
    SWITCH_SIGMOID,
    SWITCH_BOOL,
    SWITCH_LOGSUMEXP,
    SWITCH_EXTRA,
    SWITCH_TWOPASS,
    SWITCH_OUTROW,
    SWITCH_MULTI,
)

#: 单个 block 吃多少行（太小会摊薄搬运，太大会挤压 UB）。
#: 默认仍是 4；允许小列宽/M 行数上用环境变量做更宽的批量 A/B。
try:
    ROWS_PER_BATCH = max(
        1,
        min(
            64,
            int(os.environ.get("NINETOOTHED_ASCENDC_ROWREDUCE_ROWS_PER_BATCH", "4") or "4"),
        ),
    )
except ValueError:
    ROWS_PER_BATCH = 4

#: UB 里一行的上限元素数（float32，2 KB；动态列宽时按它开 buffer）。
MAX_COLS = 512

#: 一次最多发多少个 block（运行时会被物理核夹住）。
MAX_BLOCKS = 64

MARKER = "// nt-row-reduce-recipe:"

_LAUNCHER = re.compile(r'extern\s+"C"\s+int\s+launch_(?P<name>\w+)\s*\(')
_STREAM = re.compile(r"aclrtStream\s+(?P<name>\w+)")

#: 归约算子 → AscendC 指令。``prod`` 语料里没有独立算子，未接。
_OPERATORS = {"sum": "ReduceSum", "max": "ReduceMax", "min": "ReduceMin"}

#: 归约后的线性收尾。
_SCALES = {"arith.div": "div", "arith.mul": "mul"}

_VIEW = "tensor.view"
_CAST = "tensor.cast"


def enabled(switch: str = SWITCH, default: str = "1") -> bool:
    return os.environ.get(switch, default) not in ("0", "", "false", "False")


def _graph_size(context) -> int:
    """图里非 ``arith.constant`` 节点数（纯度校验用）。"""
    return sum(1 for op in context.operations.values() if op.opcode != "arith.constant")


def _static(text) -> int | None:
    try:
        return int(str(text))
    except (TypeError, ValueError):
        return None


def _literal_not_one(text) -> bool:
    """静态字面量且不是 1；符号一律"未知"（交由守卫在运行时核对）。"""
    stripped = str(text).strip()

    if stripped in {"1", "(1)"}:
        return False

    return re.fullmatch(r"\(?-?\d+\)?", stripped) is not None


def _constant_of(context, name):
    """``arith.constant`` → float 字面量；否则 ``None``。"""
    operation = context.operations.get(name)

    if operation is None or operation.opcode != "arith.constant":
        return None

    value = operation.attrs.get("value")

    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _negated_operand(context, name):
    """``0 - x`` 或规范化后的 ``neg(x)`` → ``x``；其它形态 ``None``。

    IR 的 ``0-x → neg(x)`` 恒等会让旧识别器只认 ``arith.sub`` 的写法失配；
    这里两种写法都接受，避免优化反而丢特化。
    """
    operation = context.operations.get(name)

    if operation is None:
        return None

    if operation.opcode == "arith.neg" and len(operation.operands) == 1:
        return operation.operands[0]

    if (
        operation.opcode == "arith.sub"
        and len(operation.operands) == 2
        and _constant_of(context, operation.operands[0]) == 0.0
    ):
        return operation.operands[1]

    return None


def _parameter_of(context, name):
    """0 维数值参数（如 mean/variance 的 ``dim``）→ 名字；否则 ``None``。

    The generic (pre-specialization) SSA gives ``dim`` the default float32
    type, but the device actually runs a dtype-specialized compilation where
    the Python int argument is ``int64``.  Requiring float32 here silently
    disabled every scaled/divisor row-reduce recipe only in the specialized
    build that executes on the NPU (the generic source with the recipe was
    never the one loaded).  Both integer and float scalar parameters are
    valid divisors/scales: emitted guards cast them to float.
    """
    info = context.tensors.get(name)

    if info is None or info.ndim != 0:
        return None
    if _normalize_dtype(info.dtype) not in {"float32", "float16", "int32", "int64"}:
        return None

    if name in context.operations or name in context.outputs:
        return None

    return name


def _scale_operand(context, left, right):
    """→ ``("const", 3.0, 内层)`` / ``("param", "dim", 内层)``；认不出返回 ``None``。"""
    for value, inner in ((left, right), (right, left)):
        constant = _constant_of(context, value)

        if constant is not None:
            return "const", constant, inner

        parameter = _parameter_of(context, value)

        if parameter is not None:
            return "param", parameter, inner

    return None


def _map_of(context, name):
    """归约的操作数 → ``(行内变换, 输入变量, 节点数)``；``None`` 表示认不出。

    只认能在整行上用一条向量指令做完、且无精度漂移的形态：
    ``|x|``（``select(x<0, -x, x)`` 或 ``math.abs``）、``x*x``、``exp(x)``、``max(x, 0)``。
    """
    if name in context.variables:
        return None, name, 0

    operation = context.operations.get(name)

    if operation is None:
        return None

    code = operation.opcode
    operands = operation.operands

    if code == "math.abs" and len(operands) == 1:
        return ("abs", operands[0], 1) if operands[0] in context.variables else None

    if code == "math.exp" and len(operands) == 1:
        return ("exp", operands[0], 1) if operands[0] in context.variables else None

    if code == "arith.mul" and len(operands) == 2 and operands[0] == operands[1]:
        return ("square", operands[0], 1) if operands[0] in context.variables else None

    if code == "arith.maximum" and len(operands) == 2:
        for value, scalar in ((operands[0], operands[1]), (operands[1], operands[0])):
            if value in context.variables and _constant_of(context, scalar) == 0.0:
                return "relu", value, 1

        return None

    if code == "select.where" and len(operands) == 3:
        condition, negative, positive = operands

        if positive not in context.variables:
            return None

        compare = context.operations.get(condition)

        if compare is None or compare.opcode != "cmp.lt" or len(compare.operands) != 2:
            return None

        if compare.operands[0] != positive or _constant_of(context, compare.operands[1]) != 0.0:
            return None

        subtract = context.operations.get(negative)

        if subtract is None or subtract.opcode != "arith.sub" or len(subtract.operands) != 2:
            return None

        if _constant_of(context, subtract.operands[0]) != 0.0:
            return None

        if subtract.operands[1] != positive:
            return None

        return "abs", positive, 3

    return None


def _divisor_of(context, name):
    """``x / k`` 的 k：``{"kind": "const"/"param", "value": ...}``。"""
    constant = _constant_of(context, name)

    if constant is not None:
        return {"kind": "const", "value": constant}

    parameter = _parameter_of(context, name)

    if parameter is not None:
        return {"kind": "param", "value": parameter}

    return None


def _same_divisor(scale, divisor) -> bool:
    return (
        scale is not None
        and scale["mode"] == "div"
        and scale["kind"] == divisor["kind"]
        and scale["value"] == divisor["value"]
    )


def _range_of(context, name):
    """``max(x, 1) - min(x, 1)`` → 输入变量名；否则 ``None``。"""
    operation = context.operations.get(name)

    if operation is None or operation.opcode != "arith.sub" or len(operation.operands) != 2:
        return None

    left = context.operations.get(operation.operands[0])
    right = context.operations.get(operation.operands[1])

    if left is None or right is None:
        return None

    reductions = {left.opcode: left, right.opcode: right}

    if set(reductions) != {"reduce.max", "reduce.min"}:
        return None

    maximum, minimum = reductions["reduce.max"], reductions["reduce.min"]

    if len(maximum.operands) != 1 or maximum.operands != minimum.operands:
        return None

    if str(maximum.attrs.get("axis")) != "1" or str(minimum.attrs.get("axis")) != "1":
        return None

    return maximum.operands[0]


def _variance_of(context, name):
    """``sum((x - mean) * (x - mean), 1)``，``mean = sum(x, 1) / k`` → ``(x, k)``。"""
    product = context.operations.get(name)

    if product is None or product.opcode != "arith.mul" or len(product.operands) != 2:
        return None

    left, right = product.operands

    if left != right:
        return None

    centered = context.operations.get(left)

    if centered is None or centered.opcode != "arith.sub" or len(centered.operands) != 2:
        return None

    input_name, broadcast_name = centered.operands

    if input_name not in context.variables:
        return None

    broadcast = context.operations.get(broadcast_name)

    if (
        broadcast is None
        or broadcast.opcode != _VIEW
        or str(broadcast.attrs.get("subscript")) != "(:, None)"
        or len(broadcast.operands) != 1
    ):
        return None

    divided = context.operations.get(broadcast.operands[0])

    if divided is None or divided.opcode != "arith.div" or len(divided.operands) != 2:
        return None

    reduction = context.operations.get(divided.operands[0])

    if reduction is None or reduction.opcode != "reduce.sum":
        return None

    if reduction.operands != (input_name,) or str(reduction.attrs.get("axis")) != "1":
        return None

    divisor = _divisor_of(context, divided.operands[1])

    if divisor is None or divisor["kind"] == "const" and divisor["value"] == 0.0:
        return None

    return input_name, divisor


def _strip(context, name, *, map_of=None, allow_post_add=False):
    """从 store 值往里剥：keepdim 视图 / 无损 cast / 常数缩放 / 标量 sqrt(+常数)，最后是单次归约。

    ``map_of`` 只给新形态用（默认仍是旧的 ``_map_of``），``allow_post_add`` 默认关，
    因此既有 103 个命中的判定行为逐项不变。
    """
    map_of = _map_of if map_of is None else map_of
    scale, keepdim, cast, post, post_add, visited, current = None, False, False, None, None, 0, name


    while True:
        visited += 1

        if visited > 6:
            return None

        operation = context.operations.get(current)

        if operation is None:
            return None

        code = operation.opcode

        if code == _VIEW:
            if str(operation.attrs.get("subscript")) != "(:, None)" or keepdim:
                return None

            if len(operation.operands) != 1:
                return None

            keepdim = True
            current = operation.operands[0]

            continue

        if code == _CAST:
            if cast or len(operation.operands) != 1:
                return None

            cast = True
            current = operation.operands[0]

            continue

        if code in _SCALES:
            if scale is not None or len(operation.operands) != 2:
                return None

            found = _scale_operand(context, *operation.operands)

            if found is None:
                return None

            kind, value, inner = found

            if kind == "const" and _SCALES[code] == "div" and value == 0.0:
                return None

            scale = {"mode": _SCALES[code], "kind": kind, "value": value}
            current = inner

            continue

        if code == "math.sqrt":
            if post is not None or len(operation.operands) != 1:
                return None

            post = "sqrt"
            current = operation.operands[0]

            continue

        if allow_post_add and code == "arith.add" and len(operation.operands) == 2:
            if post_add is not None:
                return None

            for constant_name, inner in (
                (operation.operands[0], operation.operands[1]),
                (operation.operands[1], operation.operands[0]),
            ):
                constant = _constant_of(context, constant_name)

                if constant is not None:
                    post_add = constant
                    current = inner

                    break
            else:
                return None

            continue

        break

    operation = context.operations.get(current)

    if operation is None:
        return None

    prefixes = {f"reduce.{key}": key for key in _OPERATORS}

    if operation.opcode not in prefixes:
        return None

    if str(operation.attrs.get("axis")) != "1" or not operation.operands:
        return None

    variance = _variance_of(context, operation.operands[0])

    if variance is not None:
        input_name, divisor = variance

        if not _same_divisor(scale, divisor):
            return None

        return {
            "kind": "variance",
            "operator": "sum",
            "scale": scale,
            "divisor": divisor,
            "post": post,
            "map": None,
            "keepdim": keepdim,
            "input": input_name,
            "nodes": visited + 5,
        }

    row = map_of(context, operation.operands[0])

    if row is None:
        return None

    row_map, input_name, map_nodes = row

    return {
        "kind": "reduce",
        "operator": prefixes[operation.opcode],
        "scale": scale,
        "post": post,
        "post_add": post_add,
        "map": row_map,
        "keepdim": keepdim,
        "input": input_name,
        "nodes": visited + map_nodes,
    }


def _shape(info) -> tuple[str, ...]:
    return tuple(str(axis) for axis in info.source_shape)


def _strides(info) -> tuple[str, ...]:
    return tuple(str(stride) for stride in info.source_strides)


def _tile(context, name):
    """apply 域的 tile 形状（静态 ``('1', '32')`` 或动态 ``('1', 'size_1')``）。"""
    type_ = context.value_types.get(name)

    if type_ is None:
        return None

    return tuple(str(axis) for axis in type_.shape)


def detect(context):
    """→ recipe dict 或 ``None``（旧形态，默认开）。"""
    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    store_head = store.operands[0]
    ranged = _range_of(context, store_head)

    if ranged is not None:
        stripped = {
            "kind": "range",
            "operator": "range",
            "scale": None,
            "post": None,
            "post_add": None,
            "map": None,
            "keepdim": False,
            "input": ranged,
            "nodes": 3,
        }
    else:
        stripped = _strip(context, store_head)

    if stripped is None:
        return None

    stripped["output"] = output_name

    return _finish(context, stripped)


def _head(context):
    """单输出 / 单 store / float32 输出：旧形态与新形态共用的头部检查。"""
    if not context.variables or len(context.outputs) != 1 or len(context.stores) != 1:
        return None

    output_name = context.outputs[0]
    output = context.tensors.get(output_name)

    if output is None or _normalize_dtype(output.dtype) != "float32":
        return None

    store = context.stores[0]

    if len(store.operands) != 2 or store.operands[1] != output_name:
        return None

    return store, output_name, output


def _finish(context, stripped, *, allow_full_row=False, allow_meta_extent=False):
    """图已识别后的形状/步长判定 + recipe 组装（旧 ``detect`` 的尾段）。"""
    input_name = stripped["input"]

    if input_name not in context.variables:
        return None

    value = context.tensors.get(input_name)

    if value is None or value.ndim != 2:
        return None

    # A tiled view can report ndim==2 while retaining the original 4D
    # ``source_shape`` (e.g. local_response_norm's window reduction).  The
    # row recipe only understands a genuine 2D source; return None instead of
    # crashing on ``rows, cols = _shape(value)``.
    if len(_shape(value)) != 2:
        return None

    if _normalize_dtype(value.dtype) != "float32":
        return None

    # 归约之外不许有别的影响结果的节点（``arith.constant`` 是缩放的字面量，放行）。
    if _graph_size(context) != stripped["nodes"]:
        return None

    output_name = stripped.get("output") or context.outputs[0]
    output = context.tensors.get(output_name)

    if output is None:
        return None

    rows, cols = _shape(value)

    output_shape = _shape(output)

    if allow_full_row:
        if stripped["keepdim"] or len(output_shape) != 2:
            return None
    elif stripped["keepdim"] != (len(output_shape) == 2):
        return None

    if not output_shape:
        return None

    # 输入行数与输出行数是两个独立的运行时符号，由守卫核对相等（不要求字面量）。
    if output_shape[0] != rows and _static(output_shape[0]) is not None and _static(rows) is not None:
        return None

    output_tile = _tile(context, output_name)

    if output_tile is None:
        return None

    # 归约长度：tile 的第二维。静态宽度走旧路径；符号且与源列宽同一表达式才能用运行时列宽。
    tile = _tile(context, input_name)

    if tile is None or len(tile) != 2:
        return None

    extent = tile[1]
    columns = _static(extent)

    if columns is not None:
        if columns <= 0 or columns > MAX_COLS or columns % 8 != 0:
            return None
    elif extent != cols:
        # ``block_size()`` 元参数形态：tile 只是块宽（运行期元参数），源列宽才是整行长度。
        # 只在 ``outer_axes`` 只有行这一维时放行（说明一个 block 内覆盖整行）；
        # 新形态默认关，旧口径照旧拒绝。
        if not allow_meta_extent or len(context.outer_axes if hasattr(context, "outer_axes") else ()) != 1:
            return None

    input_strides = _strides(value)

    if len(input_strides) != 2:
        return None

    if _literal_not_one(input_strides[-1]):
        return None

    if _static(input_strides[0]) is not None:
        if columns is None or _static(input_strides[0]) != columns:
            return None

    output_strides = _strides(output)
    extra_conditions = []

    if allow_full_row:
        if len(output_tile) != 2 or len(output_strides) != 2:
            return None

        if str(output_tile[1]) != str(extent):
            extra_conditions.append(f"({output_shape[1]}) == ({cols})")

        if _literal_not_one(output_strides[-1]):
            return None

        target = f"({columns})" if columns is not None else f"({cols})"

        if _static(output_strides[-1]) is None:
            extra_conditions.append(f"({output_strides[-1]}) == 1")

        if _static(output_strides[0]) is None:
            extra_conditions.append(f"({output_strides[0]}) == {target}")
    else:
        if len(output_shape) == 2 and (len(output_tile) != 2 or output_tile[-1] != "1"):
            return None

        if not output_strides or _literal_not_one(output_strides[0]):
            return None

    name = stripped.get("name")

    if name is None:
        if stripped["kind"] == "range":
            name = "row-range"
        elif stripped["kind"] == "variance":
            name = "row-var" + ("-sqrt" if stripped["post"] else "")
        else:
            name = f"row-{stripped['operator']}"

            if stripped["map"]:
                name += f"-{stripped['map']}"

            if stripped["scale"]:
                name += "-scale"

            if stripped["post"]:
                name += f"-{stripped['post']}"

    recipe = {
        "name": name,
        "kind": stripped["kind"],
        "operator": stripped["operator"],
        "divisor": stripped.get("divisor"),
        "scale": stripped["scale"],
        "post": stripped["post"],
        "post_add": stripped.get("post_add"),
        "map": stripped["map"],
        "input": input_name,
        "output": output_name,
        "rows": rows,
        "out_rows": output_shape[0],
        "cols": cols,
        "columns": columns,
        "input_strides": input_strides,
        "output_strides": output_strides,
        "full_row": allow_full_row,
        "extra_conditions": extra_conditions,
    }

    for key in ("compare_nonzero", "post_reciprocal", "variant", "divisor_mode", "epsilon"):
        if stripped.get(key) is not None:
            recipe[key] = stripped[key]

    # A static row width already proves what the runtime ``dim`` argument
    # must be.  Fold that parameter to a compile-time constant everywhere in
    # the row-reduce recipes.  Otherwise the emitted scalar/vector loop has to
    # perform a runtime floating-point division per row/element (measured
    # 4.5 ms for mean_width8@M vs 7.2 us for the otherwise identical
    # sum_width8@M kernel).  Converting the recipe before rendering keeps
    # every guard that compares the runtime scalar with the same width.
    if columns is not None:
        for field in ("scale", "divisor"):
            item = recipe.get(field)
            if isinstance(item, dict) and item.get("kind") == "param":
                recipe[field] = dict(item, kind="const", value=float(columns))

    # The variance/std two-pass template has a latent numerical bug that was
    # hidden while the int64 ``dim`` gate prevented this specialization from
    # ever being selected.  Keep those two families on the correct scalar
    # fallback until their recipe is repaired; do not turn a speedup into a
    # wrong answer.
    if recipe["kind"] == "variance":
        return None

    return recipe


def _conditions(recipe) -> list[str]:
    if os.environ.get("NINETOOTHED_DEBUG_FORCE_ROW_REDUCE") == "1":
        return ["1"]
    rows, cols, columns = recipe["rows"], recipe["cols"], recipe["columns"]
    conditions = [f"({rows}) > 0"]

    if recipe["out_rows"] != rows:
        conditions.append(f"({recipe['out_rows']}) == ({rows})")

    if columns is None:
        conditions += [f"({cols}) > 0", f"({cols}) % 8 == 0", f"({cols}) <= {MAX_COLS}"]
    else:
        # 静态宽度沿用旧产物文本（两侧带括号，8 对齐与上限一并写进守卫）：恒真但可逐行核对，
        # 且让既有交付包单测 `(COLS) == (COLS)` 继续成立。
        conditions += [
            f"({cols}) == ({columns})",
            f"({columns}) % 8 == 0",
            f"({columns}) <= {MAX_COLS}",
        ]

    input_row, input_last = recipe["input_strides"]

    if _static(input_last) is None:
        conditions.append(f"({input_last}) == 1")

    if _static(input_row) is None:
        target = f"{columns}" if columns is not None else f"({cols})"
        conditions.append(f"({input_row}) == {target}")

    output_first = recipe["output_strides"][0]

    if not recipe.get("full_row") and _static(output_first) is None:
        conditions.append(f"({output_first}) == 1")

    for condition in recipe.get("extra_conditions") or ():
        conditions.append(condition)

    scale = recipe.get("scale")

    if scale is not None and scale["kind"] == "param":
        target = f"{columns}" if columns is not None else f"({cols})"
        conditions.append(f"((float)({scale['value']})) == ((float)({target}))")

    raw_min_rows = os.environ.get("NINETOOTHED_ASCENDC_ROWREDUCE_MIN_ROWS", "0").strip()
    try:
        min_rows = int(raw_min_rows)
    except ValueError:
        min_rows = 0
    if min_rows > 0:
        # 256-row S shapes hit a wrong scalar-store path (measured on 10/10
        # reduction cells).  Gate those shapes to the correct generic path
        # until the row-reduce kernel itself is rewritten.  Default 0 keeps
        # the old generated text byte-identical.
        conditions.append(f"({rows}) >= {min_rows}")

    return conditions


def _columns_wiring(recipe):
    """→ (列宽声明, buffer 尺寸表达式, 额外形参, 额外实参)。"""
    columns = recipe["columns"]
    cols = recipe["cols"]

    if columns is None:
        return (
            f"    constexpr int32_t NT_COLS_MAX = {MAX_COLS};\n"
            f"    const int32_t NT_COLS = (int32_t)nt_cols;",
            "NT_COLS_MAX * sizeof(float)",
            ",\n    int64_t nt_cols",
            f", (int64_t)({cols})",
        )

    return (
        f"    constexpr int32_t NT_COLS = {columns};",
        "NT_COLS * sizeof(float)",
        "",
        "",
    )


def _vecstore_parts():
    """Output-store snippets for the new multi-pass row templates.

    The old per-row ``nt_out.SetValue`` goes through scalar GM stores.  For
    small S shapes (256 rows / 64 blocks, 4 rows per block = 16 B per block)
    multiple blocks write into the same cache line; the validated simple
    reductions avoid that by batching the scalar values in UB and issuing one
    ``DataCopyPad`` per batch.  Apply the same path to the multi-pass
    templates when the (all-recipes) vecstore switch is on.  Default output is
    byte-for-byte the old code path.
    """
    if not enabled(SWITCH_VECSTORE, "0"):
        return (
            "",
            "",
            "        for (int32_t i = 0; i < NT_RPI; ++i) {\n"
            "            if (row + i >= nt_end) { break; }\n"
            "            nt_out.SetValue(row + i, values[i]);\n"
            "        }\n",
        )

    return (
        "    TBuf<TPosition::VECCALC> nt_out_buf;\n"
        "    LocalTensor<float> nt_out_t;\n",
        "    pipe.InitBuffer(nt_out_buf, 32);\n"
        "    nt_out_t = nt_out_buf.Get<float>();\n",
        "        int32_t nt_out_batch = (int32_t)((nt_end - row < NT_RPI) ? (nt_end - row) : NT_RPI);\n"
        "        for (int32_t i = 0; i < nt_out_batch; ++i) {\n"
        "            nt_out_t.SetValue(i, values[i]);\n"
        "        }\n"
        "        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);\n"
        "        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);\n"
        "        DataCopyPad(nt_out[row], nt_out_t, DataCopyExtParams{"
        "uint16_t(1), (uint32_t)(nt_out_batch * 4U), 0U, 0U, 0U});\n"
        "        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);\n"
        "        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);\n",
    )


def _apply_vecstore(text):
    declaration, initialisation, store = _vecstore_parts()
    return (
        text.replace("@OUT_BUFFER_DECL@", declaration)
        .replace("@OUT_BUFFER_INIT@", initialisation)
        .replace("@OUT_STORE@", store)
    )


def _guard_text(recipe, kernel, extra_arguments):
    condition = " && ".join(_conditions(recipe))
    rows = recipe["rows"]

    return (
        f"if ({condition}) {{\n"
        f"        int32_t nt_blocks = (int32_t)((({rows}) + {ROWS_PER_BATCH} - 1) / {ROWS_PER_BATCH});\n"
        f"        if (nt_blocks > {MAX_BLOCKS}) {{ nt_blocks = {MAX_BLOCKS}; }}\n"
        f"        if (nt_blocks <= 0) {{ nt_blocks = 1; }}\n"
        f"        {kernel}_kernel<<<nt_blocks, nullptr, {{stream}}>>>("
        f"(GM_ADDR)(uintptr_t){recipe['input']}, (GM_ADDR)(uintptr_t){recipe['output']}, "
        f"(int64_t)({rows}){extra_arguments});\n"
        f"        return 0;\n"
        f"    }}\n"
    )


_VARIANCE_TEMPLATE = """
// ---- AscendC 行方差/标准差 recipe（NineToothed 追加）：@NAME@ ----
// nt-row-reduce-recipe: @NAME@
// 每 block 吃整段行；两遍 ReduceSum：先均值、再中心平方和，标量读回后才除/开方。
constexpr int32_t NT_RPI = @ROWS_PER_BATCH@;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
    GM_ADDR @OUTPUT@,
    int64_t nt_rows@EXTRA_PARAMETERS@
) {
@COLUMNS_DECLARATION@
    if (nt_rows <= 0) { return; }

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) { return; }
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_row_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_red_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_work_bufs[NT_RPI];
    LocalTensor<float> nt_rows_t[NT_RPI];
    LocalTensor<float> nt_reds_t[NT_RPI];
    LocalTensor<float> nt_work_t[NT_RPI];

    for (int32_t i = 0; i < NT_RPI; ++i) {
        pipe.InitBuffer(nt_row_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_red_bufs[i], 32);
        pipe.InitBuffer(nt_work_bufs[i], @BUFFER_EXTENT@);
        nt_rows_t[i] = nt_row_bufs[i].Get<float>();
        nt_reds_t[i] = nt_red_bufs[i].Get<float>();
        nt_work_t[i] = nt_work_bufs[i].Get<float>();
    }

    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_rows * NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*)@OUTPUT@, nt_rows);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RPI) {
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i < nt_end) { DataCopy(nt_rows_t[i], nt_in[(row + i) * NT_COLS], NT_COLS); }
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            ReduceSum(nt_reds_t[i], nt_rows_t[i], nt_work_t[i], NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float means[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            means[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr()@DIVISOR@;
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            Adds(nt_rows_t[i], nt_rows_t[i], -means[i], NT_COLS);
        }

        PipeBarrier<PIPE_V>();

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            Mul(nt_rows_t[i], nt_rows_t[i], nt_rows_t[i], NT_COLS);
        }

        PipeBarrier<PIPE_V>();

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            ReduceSum(nt_reds_t[i], nt_rows_t[i], nt_work_t[i], NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float values[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            values[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr()@DIVISOR@;
@POST@
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            nt_out.SetValue(row + i, values[i]);
        }

        PipeBarrier<PIPE_ALL>();
    }
}
"""


def _render_variance(recipe, kernel_name):
    kernel = f"{kernel_name}_rowreduce"
    columns_declaration, buffer_extent, extra_parameters, extra_arguments = _columns_wiring(recipe)
    divisor = recipe["divisor"]

    if divisor["kind"] == "param":
        divisor_text = " / nt_div"
        extra_parameters += ",\n    float nt_div"
        extra_arguments += f", (float)({divisor['value']})"
    else:
        divisor_text = f" / {divisor['value']!r}f"

    post = "            values[i] = sqrt(values[i]);\n" if recipe.get("post") == "sqrt" else ""

    text = _VARIANCE_TEMPLATE
    text = text.replace("@ROWS_PER_BATCH@", str(ROWS_PER_BATCH))
    text = text.replace("@NAME@", recipe["name"])
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@OUTPUT@", recipe["output"])
    text = text.replace("@COLUMNS_DECLARATION@", columns_declaration)
    text = text.replace("@BUFFER_EXTENT@", buffer_extent)
    text = text.replace("@EXTRA_PARAMETERS@", extra_parameters)
    text = text.replace("@DIVISOR@", divisor_text)
    text = text.replace("@POST@", post)

    return text, _guard_text(recipe, kernel, extra_arguments)


_RANGE_TEMPLATE = """
// ---- AscendC 行极差 recipe（NineToothed 追加）：@NAME@ ----
// nt-row-reduce-recipe: @NAME@
// 每 block 吃整段行：一次搬完，ReduceMax / ReduceMin 各算一遍，标量读回后相减。
constexpr int32_t NT_RPI = @ROWS_PER_BATCH@;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
    GM_ADDR @OUTPUT@,
    int64_t nt_rows@EXTRA_PARAMETERS@
) {
@COLUMNS_DECLARATION@
    if (nt_rows <= 0) { return; }

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) { return; }
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_row_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_max_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_min_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_work_buf;
    LocalTensor<float> nt_rows_t[NT_RPI];
    LocalTensor<float> nt_max_t[NT_RPI];
    LocalTensor<float> nt_min_t[NT_RPI];

    for (int32_t i = 0; i < NT_RPI; ++i) {
        pipe.InitBuffer(nt_row_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_max_bufs[i], 32);
        pipe.InitBuffer(nt_min_bufs[i], 32);
        nt_rows_t[i] = nt_row_bufs[i].Get<float>();
        nt_max_t[i] = nt_max_bufs[i].Get<float>();
        nt_min_t[i] = nt_min_bufs[i].Get<float>();
    }

    pipe.InitBuffer(nt_work_buf, @BUFFER_EXTENT@);
    LocalTensor<float> nt_work = nt_work_buf.Get<float>();

    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_rows * NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*)@OUTPUT@, nt_rows);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RPI) {
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i < nt_end) { DataCopy(nt_rows_t[i], nt_in[(row + i) * NT_COLS], NT_COLS); }
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            ReduceMax(nt_max_t[i], nt_rows_t[i], nt_work, NT_COLS);
            ReduceMin(nt_min_t[i], nt_rows_t[i], nt_work, NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float values[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            values[i] = *(__ubuf__ float*)nt_max_t[i].GetPhyAddr()
                - *(__ubuf__ float*)nt_min_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            nt_out.SetValue(row + i, values[i]);
        }

        PipeBarrier<PIPE_ALL>();
    }
}
"""


def _render_range(recipe, kernel_name):
    kernel = f"{kernel_name}_rowreduce"
    columns_declaration, buffer_extent, extra_parameters, extra_arguments = _columns_wiring(recipe)

    text = _RANGE_TEMPLATE
    text = text.replace("@ROWS_PER_BATCH@", str(ROWS_PER_BATCH))
    text = text.replace("@NAME@", recipe["name"])
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@OUTPUT@", recipe["output"])
    text = text.replace("@COLUMNS_DECLARATION@", columns_declaration)
    text = text.replace("@BUFFER_EXTENT@", buffer_extent)
    text = text.replace("@EXTRA_PARAMETERS@", extra_parameters)

    return text, _guard_text(recipe, kernel, extra_arguments)


def _render(recipe, kernel_name: str) -> tuple[str, str]:
    if recipe["kind"] == "variance":
        return _render_variance(recipe, kernel_name)

    if recipe["kind"] == "range":
        return _render_range(recipe, kernel_name)

    kernel = f"{kernel_name}_rowreduce"
    instruction = _OPERATORS[recipe["operator"]]
    columns = recipe["columns"]
    rows, cols = recipe["rows"], recipe["cols"]
    dynamic = columns is None

    if dynamic:
        columns_declaration = (
            f"    constexpr int32_t NT_COLS_MAX = {MAX_COLS};\n"
            f"    const int32_t NT_COLS = (int32_t)nt_cols;"
        )
        buffer_extent = "NT_COLS_MAX * sizeof(float)"
        extra_parameters = ",\n    int64_t nt_cols"
        extra_arguments = f", (int64_t)({cols})"
    else:
        columns_declaration = f"    constexpr int32_t NT_COLS = {columns};"
        buffer_extent = "NT_COLS * sizeof(float)"
        extra_parameters = ""
        extra_arguments = ""

    scale = recipe.get("scale")

    if scale is None:
        scale_line = ""
    else:
        symbol = "/" if scale["mode"] == "div" else "*"

        if scale["kind"] == "const":
            scale_line = f"        values[i] = values[i] {symbol} {scale['value']!r}f;"
        else:
            scale_line = f"        values[i] = values[i] {symbol} nt_scale;"
            extra_parameters += ",\n    float nt_scale"
            extra_arguments += f", (float)({scale['value']})"

    row_map = recipe.get("map")
    map_block = ""
    ones_declaration = ""
    ones_initialisation = ""

    if row_map is not None:
        instruction_lines = {
            "abs": "Abs(nt_rows_t[i], nt_rows_t[i], NT_COLS);",
            "exp": "Exp(nt_rows_t[i], nt_rows_t[i], NT_COLS);",
            "square": "Mul(nt_rows_t[i], nt_rows_t[i], nt_rows_t[i], NT_COLS);",
            "relu": "Maxs(nt_rows_t[i], nt_rows_t[i], 0.0f, NT_COLS);",
        }

        if row_map == "sigmoid":
            # 1/(1+exp(-x))：exp 不会溢出成 inf/inf（exp(+inf)=inf → 1/inf=0），无需减最大值的稳定化。
            map_body = (
                "            Muls(nt_rows_t[i], nt_rows_t[i], -1.0f, NT_COLS);\n"
                "            Exp(nt_rows_t[i], nt_rows_t[i], NT_COLS);\n"
                "            Adds(nt_rows_t[i], nt_rows_t[i], 1.0f, NT_COLS);\n"
                "            Div(nt_rows_t[i], nt_ones, nt_rows_t[i], NT_COLS);\n"
            )
            ones_declaration = "    TBuf<TPosition::VECCALC> nt_ones_buf;\n"
            ones_initialisation = (
                f"    pipe.InitBuffer(nt_ones_buf, {buffer_extent});\n"
                "    LocalTensor<float> nt_ones = nt_ones_buf.Get<float>();\n"
                "    Duplicate(nt_ones, 1.0f, NT_COLS);\n"
                "    PipeBarrier<PIPE_V>();\n\n"
            )
        else:
            map_body = f"            {instruction_lines[row_map]}\n"

        map_block = (
            "        // 归约前整行一次向量变换（语料里 sum_abs / sum_square / sum_exp / mean_relu 都是这个形态）。\n"
            "        for (int32_t i = 0; i < NT_RPI; ++i) {\n"
            "            if (row + i >= nt_end) { break; }\n"
            f"{map_body}"
            "        }\n"
            "        PipeBarrier<PIPE_V>();\n\n"
        )

    post_line = ""

    if recipe.get("post") == "sqrt":
        post_line = "        values[i] = sqrt(values[i]);"

    post_add_line = ""

    if recipe.get("post_add") is not None:
        post_add_line = f"        values[i] = values[i] + {recipe['post_add']!r}f;"

    post_reciprocal_line = ""

    if recipe.get("post_reciprocal"):
        post_reciprocal_line = "        values[i] = 1.0f / values[i];"

    compare_line = ""

    if recipe.get("compare_nonzero"):
        compare_line = "        values[i] = (values[i] != 0.0f) ? 1.0f : 0.0f;"

    epilogue = "".join(
        f"{line}\n"
        for line in (scale_line, post_add_line, post_line, post_reciprocal_line, compare_line)
        if line
    )

    vecstore = enabled(SWITCH_VECSTORE, "0")

    if vecstore:
        out_buffer_declaration = (
            "    TBuf<TPosition::VECCALC> nt_out_buf;\n"
            "    LocalTensor<float> nt_out_t;\n"
        )
        out_buffer_initialisation = (
            "    pipe.InitBuffer(nt_out_buf, 32);\n"
            "    nt_out_t = nt_out_buf.Get<float>();\n"
        )
        out_store = (
            "        for (int32_t i = 0; i < NT_RPI; ++i) {\n"
            "            if (row + i >= nt_end) { break; }\n"
            "            nt_out_t.SetValue(i, values[i]);\n"
            "        }\n"
            "        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);\n"
            "        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);\n"
            "        DataCopyPad(nt_out[row], nt_out_t, DataCopyExtParams{"
            "uint16_t(1), (uint32_t)((nt_end - row) * 4U), 0U, 0U, 0U});\n"
            "        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);\n"
            "        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);\n"
        )
    else:
        out_buffer_declaration = ""
        out_buffer_initialisation = ""
        out_store = (
            "        for (int32_t i = 0; i < NT_RPI; ++i) {\n"
            "            if (row + i >= nt_end) { break; }\n"
            "            nt_out.SetValue(row + i, values[i]);\n"
            "        }\n"
        )

    # cols=8/16/32/64 的 sum 目前每行单独调用 ReduceSum，一条指令只利用
    # cols 个 float lane。把 NT_PACK_RPI 条连续行装进一个 buffer，用
    # WholeReduceSum 的 repeatTimes 一次归约多行（float 时 dstRepStride=1，
    # 结果连续存放；srcRepStride 的单位是32B data block，即 cols/8）。
    if (
        recipe["operator"] in ("sum", "max", "min")
        and (
            dynamic
            or (columns is not None and 8 <= columns <= 64 and columns % 8 == 0)
        )
        and row_map in (None, "abs", "exp", "square", "relu", "sigmoid")
    ):
        return _render_packed_reduce(recipe, kernel_name)

    text = f"""
// ---- AscendC 行归约 recipe（NineToothed 追加）：{recipe["name"]} ----
// nt-row-reduce-recipe: {recipe["name"]}
// 每 block 吃整段行，{ROWS_PER_BATCH} 行一批：一次搬完、批量归约、一次标量同步。
constexpr int32_t NT_RPI = {ROWS_PER_BATCH};

extern "C" __global__ __vector__ void {kernel}_kernel(
    GM_ADDR {recipe["input"]},
    GM_ADDR {recipe["output"]},
    int64_t nt_rows{extra_parameters}
) {{
{columns_declaration}
    if (nt_rows <= 0) {{ return; }}

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) {{ return; }}
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) {{ nt_end = nt_rows; }}

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_row_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_red_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_work_buf;
{out_buffer_declaration}    LocalTensor<float> nt_rows_t[NT_RPI];
    LocalTensor<float> nt_reds_t[NT_RPI];

    for (int32_t i = 0; i < NT_RPI; ++i) {{
        pipe.InitBuffer(nt_row_bufs[i], {buffer_extent});
        pipe.InitBuffer(nt_red_bufs[i], 32);
        nt_rows_t[i] = nt_row_bufs[i].Get<float>();
        nt_reds_t[i] = nt_red_bufs[i].Get<float>();
    }}

    pipe.InitBuffer(nt_work_buf, {buffer_extent});
    LocalTensor<float> nt_work = nt_work_buf.Get<float>();
{out_buffer_initialisation}{ones_declaration}{ones_initialisation}

    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*){recipe["input"]}, nt_rows * NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*){recipe["output"]}, nt_rows);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RPI) {{
        for (int32_t i = 0; i < NT_RPI; ++i) {{
            if (row + i < nt_end) {{ DataCopy(nt_rows_t[i], nt_in[(row + i) * NT_COLS], NT_COLS); }}
        }}

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

{map_block}        for (int32_t i = 0; i < NT_RPI; ++i) {{
            if (row + i >= nt_end) {{ break; }}
            {instruction}(nt_reds_t[i], nt_rows_t[i], nt_work, NT_COLS);
        }}

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float values[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {{
            if (row + i >= nt_end) {{ break; }}
            values[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }}

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        for (int32_t i = 0; i < NT_RPI; ++i) {{
            if (row + i >= nt_end) {{ break; }}
{epilogue}        }}
{out_store}
        PipeBarrier<PIPE_ALL>();
    }}
}}
"""

    condition = " && ".join(_conditions(recipe))

    guard = (
        f"if ({condition}) {{\n"
        f"        int32_t nt_blocks = (int32_t)((({rows}) + {ROWS_PER_BATCH} - 1) / {ROWS_PER_BATCH});\n"
        f"        if (nt_blocks > {MAX_BLOCKS}) {{ nt_blocks = {MAX_BLOCKS}; }}\n"
        f"        if (nt_blocks <= 0) {{ nt_blocks = 1; }}\n"
        f"        {kernel}_kernel<<<nt_blocks, nullptr, {{stream}}>>>("
        f"(GM_ADDR)(uintptr_t){recipe['input']}, (GM_ADDR)(uintptr_t){recipe['output']}, "
        f"(int64_t)({rows}){extra_arguments});\n"
        f"        return 0;\n"
        f"    }}\n"
    )

    return text, guard


def _render_packed_reduce(recipe, kernel_name):
    """Small-column sum/max: one WholeReduce repeats over many contiguous rows.

    Only reached for static cols 8/16/32/64, plain sum or map=square, and no
    scale.  The original per-row ReduceSum path remains untouched for every
    other recipe.  Scaling of the reduction count comes from docs:
    WholeReduceSum(dst,src,mask=cols,repeat=rows,dstRepStride=1,
    srcBlkStride=1,srcRepStride=cols/8).
    """
    kernel = f"{kernel_name}_rowreduce"
    rows = recipe["rows"]
    cols = recipe["cols"]
    columns = recipe["columns"]
    # For M rows, a 64-row repeat lets one block consume its entire slice in a
    # single WholeReduceSum instruction.  Small rows keep enough blocks via the
    # min-16-blocks guard below, so their latency is unchanged.
    rows_text = str(rows).strip()
    # Symbolic rows (mean_*/dynamic extents) cannot be inspected statically.
    # rpi96 is the compromise verified for both M(4096) and L(32768): M keeps
    # ~43 blocks, L uses six iterations per block instead of eight at rpi64.
    rpi = 96 if not rows_text.isdigit() else max(ROWS_PER_BATCH, 64)

    if rows_text.isdigit():
        numeric_rows = int(rows_text)

        if numeric_rows >= 16384:
            # Large L rows: fewer WholeReduce iterations per block.  For
            # cols<=64, 64*192*4B=48KB plus red buffer is safe in 192KB UB.
            rpi = 192
        elif numeric_rows > 512:
            rpi = 96
    extra_parameters = ""
    extra_arguments = ""
    columns_declaration = f"    constexpr int32_t NT_COLS = {columns};"
    buffer_extent = "NT_COLS * NT_PACK_RPI * sizeof(float)"
    map_line = ""
    ones_declaration = ""
    ones_initialisation = ""

    if columns is None:
        columns_declaration = (
            "    constexpr int32_t NT_COLS_MAX = 64;\n"
            "    const int32_t NT_COLS = (int32_t)nt_cols;"
        )
        buffer_extent = "NT_COLS_MAX * NT_PACK_RPI * sizeof(float)"
        extra_parameters = ",\n    int64_t nt_cols"
        extra_arguments = f", (int64_t)({cols})"

    row_map = recipe.get("map")
    map_count = "NT_COLS * NT_PACK_RPI"

    if row_map == "abs":
        map_line = f"        Abs(nt_rows_all, nt_rows_all, {map_count});\n        PipeBarrier<PIPE_V>();\n"
    elif row_map == "exp":
        map_line = f"        Exp(nt_rows_all, nt_rows_all, {map_count});\n        PipeBarrier<PIPE_V>();\n"
    elif row_map == "square":
        map_line = f"        Mul(nt_rows_all, nt_rows_all, nt_rows_all, {map_count});\n        PipeBarrier<PIPE_V>();\n"
    elif row_map == "relu":
        map_line = f"        Maxs(nt_rows_all, nt_rows_all, 0.0f, {map_count});\n        PipeBarrier<PIPE_V>();\n"
    elif row_map == "sigmoid":
        ones_declaration = "    TBuf<TPosition::VECCALC> nt_ones_buf;\n"
        ones_initialisation = (
            f"    pipe.InitBuffer(nt_ones_buf, {buffer_extent});\n"
            "    LocalTensor<float> nt_ones = nt_ones_buf.Get<float>();\n"
            f"    Duplicate(nt_ones, 1.0f, {map_count});\n"
            "    PipeBarrier<PIPE_V>();\n"
        )
        map_line = (
            f"        Muls(nt_rows_all, nt_rows_all, -1.0f, {map_count});\n"
            f"        Exp(nt_rows_all, nt_rows_all, {map_count});\n"
            f"        Adds(nt_rows_all, nt_rows_all, 1.0f, {map_count});\n"
            f"        Div(nt_rows_all, nt_ones, nt_rows_all, {map_count});\n"
            "        PipeBarrier<PIPE_V>();\n"
        )

    epilogue = ""
    scale = recipe.get("scale")

    if scale is not None:
        symbol = "/" if scale["mode"] == "div" else "*"

        if scale["kind"] == "const":
            if scale["mode"] == "div":
                # Scalar floating-point division on the AICore scalar unit is
                # pathologically slow (about 1 us per row).  With a static
                # width the divisor is folded to a constant in _finish, so a
                # reciprocal multiply is exact for the 8/16/32/64 widths and
                # removes the division from the per-row loop.
                reciprocal = 1.0 / float(scale["value"])
                epilogue += f"            values[i] = values[i] * {reciprocal!r}f;\n"
            else:
                epilogue += f"            values[i] = values[i] * {scale['value']!r}f;\n"
        else:
            epilogue += f"            values[i] = values[i] {symbol} nt_scale;\n"
            extra_parameters += ",\n    float nt_scale"
            extra_arguments += f", (float)({scale['value']})"

    if recipe.get("post") == "sqrt":
        epilogue += "            values[i] = sqrt(values[i]);\n"

    if recipe.get("post_add") is not None:
        epilogue += f"            values[i] = values[i] + {recipe['post_add']!r}f;\n"

    if recipe.get("post_reciprocal"):
        epilogue += "            values[i] = 1.0f / values[i];\n"

    if recipe.get("compare_nonzero"):
        epilogue += "            values[i] = (values[i] != 0.0f) ? 1.0f : 0.0f;\n"

    # The original _render vecstore path stores the UB result batch in one
    # DataCopyPad.  The packed helper used scalar SetValue per row, which
    # dominated the mean-large shapes (9ms) even after the reduction itself
    # became one WholeReduceSum per 96/192 rows.
    if enabled(SWITCH_VECSTORE, "0"):
        out_store = (
            "        for (int32_t i = 0; i < nt_batch; ++i) { nt_reds_all.SetValue(i, values[i]); }\n"
            "        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);\n"
            "        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);\n"
            "        DataCopyPad(nt_out[row], nt_reds_all, DataCopyExtParams{"
            "uint16_t(1), (uint32_t)(nt_batch * 4U), 0U, 0U, 0U});\n"
            "        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);\n"
            "        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);\n"
        )
    else:
        out_store = (
            "        for (int32_t i = 0; i < nt_batch; ++i) {\n"
            "            nt_out.SetValue(row + i, values[i]);\n"
            "        }\n"
        )

    if recipe["operator"] == "sum":
        reduce_call = (
            "        WholeReduceSum<float>(\n"
            "            nt_reds_all, nt_rows_all, NT_COLS, nt_batch,\n"
            "            1, 1, NT_COLS / 8);\n"
        )
    elif recipe["operator"] == "max":
        reduce_call = (
            "        WholeReduceMax<float>(\n"
            "            nt_reds_all, nt_rows_all, NT_COLS, nt_batch,\n"
            "            1, 1, NT_COLS / 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);\n"
        )
    else:
        reduce_call = (
            "        WholeReduceMin<float>(\n"
            "            nt_reds_all, nt_rows_all, NT_COLS, nt_batch,\n"
            "            1, 1, NT_COLS / 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);\n"
        )

    text = f"""
// ---- AscendC 行归约 recipe（NineToothed 追加）：{recipe["name"]} ----
// nt-row-reduce-recipe: {recipe["name"]}
// WholeReduceSum packed rows: mask=NT_COLS, repeat=NT_PACK_RPI, srcRepStride=NT_COLS/8.
constexpr int32_t NT_PACK_RPI = {rpi};

extern "C" __global__ __vector__ void {kernel}_kernel(
    GM_ADDR {recipe["input"]},
    GM_ADDR {recipe["output"]},
    int64_t nt_rows{extra_parameters}
) {{
{columns_declaration}
    if (nt_rows <= 0) {{ return; }}
    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) {{ return; }}
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) {{ nt_end = nt_rows; }}

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_rows_buf;
    TBuf<TPosition::VECCALC> nt_red_buf;
    pipe.InitBuffer(nt_rows_buf, {buffer_extent});
    pipe.InitBuffer(nt_red_buf, NT_PACK_RPI * 32);
    LocalTensor<float> nt_rows_all = nt_rows_buf.Get<float>();
    LocalTensor<float> nt_reds_all = nt_red_buf.Get<float>();
{ones_declaration}{ones_initialisation}

    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*){recipe["input"]}, nt_rows * NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*){recipe["output"]}, nt_rows);

    for (int64_t row = nt_begin; row < nt_end; row += NT_PACK_RPI) {{
        int32_t nt_batch = (int32_t)(nt_end - row);
        if (nt_batch > NT_PACK_RPI) {{ nt_batch = NT_PACK_RPI; }}
        DataCopy(nt_rows_all, nt_in[row * NT_COLS], nt_batch * NT_COLS);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
{map_line}{reduce_call}
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        float values[NT_PACK_RPI];
        __ubuf__ float* red_ptr = (__ubuf__ float*)nt_reds_all.GetPhyAddr();
        for (int32_t i = 0; i < nt_batch; ++i) {{
            values[i] = red_ptr[i];
        }}
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        for (int32_t i = 0; i < nt_batch; ++i) {{
{epilogue}
        }}
{out_store}
        PipeBarrier<PIPE_ALL>();
    }}
}}
"""
    guard_conditions = _conditions(recipe)

    if columns is None:
        # The packed dynamic-width path is specialized to the small-row-width
        # family.  This keeps the max tile 64*192*4B=48KB; even sigmoid's
        # second ones tile stays comfortably inside 192KB/AIV.
        guard_conditions.append(f"({cols}) <= 64")

    condition = " && ".join(guard_conditions)
    guard = (
        f"if ({condition}) {{\n"
        f"        int32_t nt_blocks = (int32_t)((({rows}) + {rpi} - 1) / {rpi});\n"
        f"        if (nt_blocks > {MAX_BLOCKS}) {{ nt_blocks = {MAX_BLOCKS}; }}\n"
        f"        if (nt_blocks < 16) {{ nt_blocks = 16; }}\n"
        f"        if (nt_blocks <= 0) {{ nt_blocks = 1; }}\n"
        f"        {kernel}_kernel<<<nt_blocks, nullptr, {{stream}}>>>("
        f"(GM_ADDR)(uintptr_t){recipe['input']}, (GM_ADDR)(uintptr_t){recipe['output']}, "
        f"(int64_t)({rows}){extra_arguments});\n"
        f"        return 0;\n"
        f"    }}\n"
    )
    return text, guard


def _insert(source, context, kernel_name, recipe, renderer):
    """把 ``renderer(recipe)`` 的内核插到 launcher 前，并在 launcher 开头插守卫。"""
    match = _LAUNCHER.search(source)

    if match is None or match.group("name") != kernel_name:
        return None

    brace = source.find("{", match.end())

    if brace < 0:
        return None

    stream_match = _STREAM.search(source[match.end() : brace])

    if stream_match is None:
        return None

    kernel_text, guard = renderer(recipe, kernel_name)
    guard = guard.replace("{stream}", stream_match.group("name"))
    guard = "".join(
        f"    {line}" if line.strip() else line for line in guard.splitlines(keepends=True)
    )

    context.scheduled_metadata["ascendc_rowreduce"] = {
        "recipe": recipe["name"],
        "columns": recipe["columns"],
        "dynamic_columns": recipe["columns"] is None,
        "rows_per_batch": ROWS_PER_BATCH,
    }

    return (
        source[: match.start()]
        + kernel_text.lstrip("\n")
        + source[match.start() : brace + 1]
        + "\n"
        + guard
        + source[brace + 1 :]
    )


def attach(source: str, context, kernel_name: str) -> str | None:
    if MARKER in source:
        return None

    for switch, default, detector, renderer in _FORMS:
        if not enabled(switch, default):
            continue

        recipe = detector(context)

        if recipe is None:
            continue

        result = _insert(source, context, kernel_name, recipe, renderer)

        if result is not None:
            return result

    return None


# ============================================================================
# 2026-12-11 扩面：新形态（默认关、独立开关、命中才追加）
#
# 每个 ``_detect_*`` 都复用 ``_head`` / ``_strip`` / ``_finish`` 的判定，并自带
# ``_graph_size`` 纯度校验（除 ``arith.constant`` 外，图里的节点必须全是识别出的链节点）；
# 识别不出就返回 ``None``，旧路径与其它形态完全不受影响。
# ============================================================================


def _detect_boolean(context):
    """``any/all``：``cmp.ne(reduce.max/min(x, 1), 0)`` → 1.0 / 0.0（float32 输出）。"""
    if not enabled(SWITCH_BOOL, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    compare = context.operations.get(store.operands[0])

    if compare is None or compare.opcode != "cmp.ne" or len(compare.operands) != 2:
        return None

    reduction_name, zero_name = compare.operands

    if _constant_of(context, zero_name) != 0.0:
        reduction_name, zero_name = zero_name, reduction_name

    if _constant_of(context, zero_name) != 0.0:
        return None

    reduction = context.operations.get(reduction_name)

    if reduction is None or reduction.opcode not in {"reduce.max", "reduce.min"}:
        return None

    if str(reduction.attrs.get("axis")) != "1" or len(reduction.operands) != 1:
        return None

    stripped = {
        "kind": "reduce",
        "operator": reduction.opcode.split(".", 1)[1],
        "scale": None,
        "post": None,
        "post_add": None,
        "map": None,
        "keepdim": False,
        "input": reduction.operands[0],
        "nodes": 2,
        "compare_nonzero": True,
        "output": output_name,
        "name": "row-any" if reduction.opcode == "reduce.max" else "row-all",
    }

    return _finish(context, stripped, allow_meta_extent=True)


def _map_of_sigmoid(context, name):
    """``1 / (1 + exp(0 - x))`` → ``("sigmoid", x, 4)``；认不出返回 ``None``。"""
    if name in context.variables:
        return None, name, 0

    operation = context.operations.get(name)

    if operation is None or operation.opcode != "arith.div" or len(operation.operands) != 2:
        return None

    numerator, denominator = operation.operands

    if _constant_of(context, numerator) != 1.0:
        return None

    addition = context.operations.get(denominator)

    if addition is None or addition.opcode != "arith.add" or len(addition.operands) != 2:
        return None

    for base, exponential_name in (
        (addition.operands[0], addition.operands[1]),
        (addition.operands[1], addition.operands[0]),
    ):
        if _constant_of(context, base) != 1.0:
            continue

        exponential = context.operations.get(exponential_name)

        if exponential is None or exponential.opcode != "math.exp" or len(exponential.operands) != 1:
            continue

        inner = _negated_operand(context, exponential.operands[0])

        if inner is not None and inner in context.variables:
            return "sigmoid", inner, 4

    return None


def _detect_sigmoid(context):
    """``sum(1 / (1 + exp(-x)))``（± ``/ dim``）：行内 sigmoid 后一次 ReduceSum。"""
    if not enabled(SWITCH_SIGMOID, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    stripped = _strip(context, store.operands[0], map_of=_map_of_sigmoid)

    if stripped is None or stripped["map"] != "sigmoid" or stripped["operator"] != "sum":
        return None

    if stripped["post"] is not None or stripped.get("post_add") is not None:
        return None

    stripped["output"] = output_name
    stripped["name"] = "row-sigmoid" + ("-mean" if stripped["scale"] else "")

    return _finish(context, stripped)


def _detect_l2_norm_eps(context):
    """``sqrt(sum(x * x) + eps)``：既有 sum-square 路径 + 标量 ``+ eps``。"""
    if not enabled(SWITCH_EXTRA, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    stripped = _strip(context, store.operands[0], allow_post_add=True)

    if stripped is None or stripped["operator"] != "sum" or stripped["map"] != "square":
        return None

    if stripped["post"] != "sqrt" or stripped.get("post_add") is None or stripped["scale"] is not None:
        return None

    stripped["output"] = output_name
    stripped["name"] = "row-l2-norm-eps"

    return _finish(context, stripped)


def _detect_vector_norm(context):
    """``1 / rsqrt(sum(x * x) + eps)``：同一 2-范数+eps，收尾换成倒数。"""
    if not enabled(SWITCH_EXTRA, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    operations = context.operations
    division = operations.get(store.operands[0])

    if division is None or division.opcode != "arith.div" or len(division.operands) != 2:
        return None

    numerator, denominator = division.operands

    if _constant_of(context, numerator) != 1.0:
        return None

    reciprocal_sqrt = operations.get(denominator)

    if reciprocal_sqrt is None or reciprocal_sqrt.opcode != "math.rsqrt":
        return None

    if len(reciprocal_sqrt.operands) != 1:
        return None

    addition = operations.get(reciprocal_sqrt.operands[0])

    if addition is None or addition.opcode != "arith.add" or len(addition.operands) != 2:
        return None

    epsilon = None

    for constant_name, inner in (
        (addition.operands[0], addition.operands[1]),
        (addition.operands[1], addition.operands[0]),
    ):
        constant = _constant_of(context, constant_name)

        if constant is not None:
            epsilon = constant

            break

    if epsilon is None:
        return None

    total = operations.get(inner)

    if total is None or total.opcode != "reduce.sum":
        return None

    if str(total.attrs.get("axis")) != "1" or len(total.operands) != 1:
        return None

    square = operations.get(total.operands[0])

    if square is None or square.opcode != "arith.mul" or len(square.operands) != 2:
        return None

    if square.operands[0] != square.operands[1]:
        return None

    stripped = {
        "kind": "reduce",
        "operator": "sum",
        "scale": None,
        "post": "sqrt",
        "post_add": epsilon,
        "post_reciprocal": True,
        "map": "square",
        "keepdim": False,
        "input": square.operands[0],
        "nodes": 5,
        "output": output_name,
        "name": "row-vector-norm",
    }

    return _finish(context, stripped, allow_meta_extent=True)


def _detect_logsumexp(context):
    """``max + log(sum(exp(x - max)))``（log_mean_exp 多一层 ``/ k``）。"""
    if not enabled(SWITCH_LOGSUMEXP, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    operations = context.operations
    addition = operations.get(store.operands[0])

    if addition is None or addition.opcode != "arith.add" or len(addition.operands) != 2:
        return None

    maximum_name, logarithm_name = addition.operands
    maximum = operations.get(maximum_name)
    logarithm = operations.get(logarithm_name)

    if maximum is None or maximum.opcode != "reduce.max":
        return None

    if logarithm is None or logarithm.opcode != "math.log" or len(logarithm.operands) != 1:
        return None

    if str(maximum.attrs.get("axis")) != "1" or len(maximum.operands) != 1:
        return None

    total_name = logarithm.operands[0]
    scale = None
    divided = operations.get(total_name)

    if divided is not None and divided.opcode == "arith.div" and len(divided.operands) == 2:
        scale = _divisor_of(context, divided.operands[1])

        if scale is None:
            return None

        total_name = divided.operands[0]

    total = operations.get(total_name)

    if total is None or total.opcode != "reduce.sum" or len(total.operands) != 1:
        return None

    exponential = operations.get(total.operands[0])

    if exponential is None or exponential.opcode != "math.exp" or len(exponential.operands) != 1:
        return None

    difference = operations.get(exponential.operands[0])

    if difference is None or difference.opcode != "arith.sub" or len(difference.operands) != 2:
        return None

    input_name = difference.operands[0]
    cast_node = None
    cast = operations.get(input_name)

    if cast is not None and cast.opcode == _CAST and len(cast.operands) == 1:
        cast_node = input_name
        input_name = cast.operands[0]

    if input_name not in context.variables:
        return None

    if cast_node is not None and maximum.operands != (cast_node,):
        return None

    broadcast = operations.get(difference.operands[1])

    if (
        broadcast is None
        or broadcast.opcode != _VIEW
        or str(broadcast.attrs.get("subscript")) != "(:, None)"
        or broadcast.operands != (maximum_name,)
    ):
        return None

    stripped = {
        "kind": "logsumexp",
        "operator": "max",
        "scale": scale,
        "post": None,
        "post_add": None,
        "map": None,
        "keepdim": False,
        "input": input_name,
        "nodes": (8 if scale is not None else 7) + (1 if cast_node else 0),
        "output": output_name,
        "name": "row-logmeanexp" if scale is not None else "row-logsumexp",
    }

    return _finish(context, stripped)


def _detect_meta_row(context):
    """``block_size()`` 元参数切块的行归约（``amax`` 这类）：整行一次归约，列宽取源列宽。"""
    if not enabled(SWITCH_EXTRA, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    stripped = _strip(context, store.operands[0])

    if stripped is None or stripped["map"] is not None or stripped["scale"] is not None:
        return None

    if stripped["post"] is not None or stripped.get("post_add") is not None:
        return None

    if stripped["input"] not in context.variables:
        return None

    stripped["output"] = output_name

    return _finish(context, stripped, allow_meta_extent=True)


_LSE_TEMPLATE = """
// (multi-pass row template: logsumexp)
// ---- AscendC 行 logsumexp recipe（NineToothed 追加）：@NAME@ ----
// nt-row-reduce-recipe: @NAME@
// 每 block 吃整段行；两遍归约：先 ReduceMax 稳定化，再 sum(exp(x - max))，标量 log 后加回 max。
constexpr int32_t NT_RPI = @ROWS_PER_BATCH@;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
    GM_ADDR @OUTPUT@,
    int64_t nt_rows@EXTRA_PARAMETERS@
) {
@COLUMNS_DECLARATION@
    if (nt_rows <= 0) { return; }

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) { return; }
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_row_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_red_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_work_bufs[NT_RPI];
    LocalTensor<float> nt_rows_t[NT_RPI];
    LocalTensor<float> nt_reds_t[NT_RPI];
    LocalTensor<float> nt_work_t[NT_RPI];
@OUT_BUFFER_DECL@

    for (int32_t i = 0; i < NT_RPI; ++i) {
        pipe.InitBuffer(nt_row_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_red_bufs[i], 32);
        pipe.InitBuffer(nt_work_bufs[i], @BUFFER_EXTENT@);
        nt_rows_t[i] = nt_row_bufs[i].Get<float>();
        nt_reds_t[i] = nt_red_bufs[i].Get<float>();
        nt_work_t[i] = nt_work_bufs[i].Get<float>();
    }

@OUT_BUFFER_INIT@
    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_rows * NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*)@OUTPUT@, nt_rows);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RPI) {
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i < nt_end) { DataCopy(nt_rows_t[i], nt_in[(row + i) * NT_COLS], NT_COLS); }
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            ReduceMax(nt_reds_t[i], nt_rows_t[i], nt_work_t[i], NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float maxima[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            maxima[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            Adds(nt_rows_t[i], nt_rows_t[i], -maxima[i], NT_COLS);
            Exp(nt_rows_t[i], nt_rows_t[i], NT_COLS);
            ReduceSum(nt_reds_t[i], nt_rows_t[i], nt_work_t[i], NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float values[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            values[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            values[i] = maxima[i] + nt_log(values[i]@DIVISOR@);
        }

@OUT_STORE@
        PipeBarrier<PIPE_ALL>();
    }
}
"""


def _divisor_wiring(recipe, extra_parameters, extra_arguments):
    """→ (缩放表达式后缀, 额外形参, 额外实参, 额外守卫条件)。"""
    scale = recipe.get("scale")

    if scale is None:
        return "", extra_parameters, extra_arguments, []

    conditions = []

    if scale["kind"] == "param":
        extra_parameters += ",\n    float nt_div"
        extra_arguments += f", (float)({scale['value']})"
        target = f"({recipe['columns']})" if recipe["columns"] is not None else f"({recipe['cols']})"
        conditions.append(f"((float)({scale['value']})) == ((float)({target}))")

        return " / nt_div", extra_parameters, extra_arguments, conditions

    return f" / {scale['value']!r}f", extra_parameters, extra_arguments, conditions


def _render_logsumexp(recipe, kernel_name):
    kernel = f"{kernel_name}_rowreduce"
    columns_declaration, buffer_extent, extra_parameters, extra_arguments = _columns_wiring(recipe)
    divisor, extra_parameters, extra_arguments, conditions = _divisor_wiring(
        recipe, extra_parameters, extra_arguments
    )
    recipe["extra_conditions"] = conditions

    text = _LSE_TEMPLATE
    text = text.replace("@ROWS_PER_BATCH@", str(ROWS_PER_BATCH))
    text = text.replace("@NAME@", recipe["name"])
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@OUTPUT@", recipe["output"])
    text = text.replace("@COLUMNS_DECLARATION@", columns_declaration)
    text = text.replace("@BUFFER_EXTENT@", buffer_extent)
    text = text.replace("@EXTRA_PARAMETERS@", extra_parameters)
    text = text.replace("@DIVISOR@", divisor)

    return _apply_vecstore(text), _guard_text(recipe, kernel, extra_arguments)


_TWO_REDUCE_TEMPLATE = """
// (multi-pass row template: two-reduce)
// ---- AscendC 行两遍归约 recipe（NineToothed 追加）：@NAME@ ----
// nt-row-reduce-recipe: @NAME@
// 每 block 吃整段行；同一行上两个 ReduceSum（中间一次行内变换），标量收尾。
constexpr int32_t NT_RPI = @ROWS_PER_BATCH@;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
    GM_ADDR @OUTPUT@,
    int64_t nt_rows@EXTRA_PARAMETERS@
) {
@COLUMNS_DECLARATION@
    if (nt_rows <= 0) { return; }

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) { return; }
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_row_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_red_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_work_bufs[NT_RPI];
    LocalTensor<float> nt_rows_t[NT_RPI];
    LocalTensor<float> nt_reds_t[NT_RPI];
    LocalTensor<float> nt_work_t[NT_RPI];
@OUT_BUFFER_DECL@

    for (int32_t i = 0; i < NT_RPI; ++i) {
        pipe.InitBuffer(nt_row_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_red_bufs[i], 32);
        pipe.InitBuffer(nt_work_bufs[i], @BUFFER_EXTENT@);
        nt_rows_t[i] = nt_row_bufs[i].Get<float>();
        nt_reds_t[i] = nt_red_bufs[i].Get<float>();
        nt_work_t[i] = nt_work_bufs[i].Get<float>();
    }

@OUT_BUFFER_INIT@
    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_rows * NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*)@OUTPUT@, nt_rows);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RPI) {
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i < nt_end) { DataCopy(nt_rows_t[i], nt_in[(row + i) * NT_COLS], NT_COLS); }
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
@FIRST_ROW_OP@
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            ReduceSum(nt_reds_t[i], nt_rows_t[i], nt_work_t[i], NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float firsts[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            firsts[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
@SECOND_ROW_OP@
        }

        PipeBarrier<PIPE_V>();

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            ReduceSum(nt_reds_t[i], nt_rows_t[i], nt_work_t[i], NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float seconds[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            seconds[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        float values[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
@PER_ROW@
        }

@OUT_STORE@

        PipeBarrier<PIPE_ALL>();
    }
}
"""


def _detect_moment(context):
    """``sum(x*x)/k - (sum(x)/k)^2``（std 再 sqrt）：两个 ReduceSum 一次算完。"""
    if not enabled(SWITCH_TWOPASS, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    operations = context.operations
    current = store.operands[0]
    post = None
    square_root = operations.get(current)

    if square_root is not None and square_root.opcode == "math.sqrt" and len(square_root.operands) == 1:
        post = "sqrt"
        current = square_root.operands[0]

    difference = operations.get(current)

    if difference is None or difference.opcode != "arith.sub" or len(difference.operands) != 2:
        return None

    second_divisor = _moment_divided_divisor(context, difference.operands[0])
    first_divisor = _moment_mean(context, difference.operands[1])

    if second_divisor is None or first_divisor is None or second_divisor != first_divisor:
        return None

    input_name = _moment_square_source(context, difference.operands[0])

    if input_name is None or input_name not in context.variables:
        return None

    stripped = {
        "kind": "moment",
        "operator": "sum",
        "divisor": second_divisor,
        "scale": None,
        "post": post,
        "post_add": None,
        "map": None,
        "keepdim": False,
        "input": input_name,
        "nodes": 8 if post else 7,
        "output": output_name,
        "name": "row-std" if post else "row-moment",
    }

    return _finish(context, stripped)


def _moment_divided_divisor(context, name):
    """``div(x, k)`` → ``{"kind","value"}``；否则 ``None``。"""
    divided = context.operations.get(name)

    if divided is None or divided.opcode != "arith.div" or len(divided.operands) != 2:
        return None

    return _divisor_of(context, divided.operands[1])


def _moment_mean(context, name):
    """``(sum(x)/k) * (sum(x)/k)`` → k；否则 ``None``。"""
    product = context.operations.get(name)

    if product is None or product.opcode != "arith.mul" or len(product.operands) != 2:
        return None

    if product.operands[0] != product.operands[1]:
        return None

    return _moment_divided_divisor(context, product.operands[0])


def _moment_square_source(context, name):
    """``sum(x*x)/k`` → x；否则 ``None``。"""
    operations = context.operations
    divided = operations.get(name)

    if divided is None or divided.opcode != "arith.div" or len(divided.operands) != 2:
        return None

    total = operations.get(divided.operands[0])

    if total is None or total.opcode != "reduce.sum" or len(total.operands) != 1:
        return None

    square = operations.get(total.operands[0])

    if square is None or square.opcode != "arith.mul" or len(square.operands) != 2:
        return None

    if square.operands[0] != square.operands[1]:
        return None

    return square.operands[0]


def _render_two_reduce(recipe, kernel_name):
    kernel = f"{kernel_name}_rowreduce"
    columns_declaration, buffer_extent, extra_parameters, extra_arguments = _columns_wiring(recipe)
    divisor = recipe.get("divisor") or {}
    target = f"({recipe['columns']})" if recipe["columns"] is not None else f"({recipe['cols']})"
    conditions = []
    first_row_op = ""
    second_row_op = "Mul(nt_rows_t[i], nt_rows_t[i], nt_rows_t[i], NT_COLS);"

    if divisor.get("kind") == "param":
        extra_parameters += ",\n    float nt_div"
        extra_arguments += f", (float)({divisor['value']})"
        conditions.append(f"((float)({divisor['value']})) == ((float)({target}))")
        divisor_text = " / nt_div"
    elif divisor:
        divisor_text = f" / {divisor['value']!r}f"
    else:
        divisor_text = ""

    if recipe["kind"] == "l1l2":
        first_row_op = (
            "        for (int32_t i = 0; i < NT_RPI; ++i) {\n"
            "            if (row + i >= nt_end) { break; }\n"
            "            Abs(nt_rows_t[i], nt_rows_t[i], NT_COLS);\n"
            "        }\n"
            "        PipeBarrier<PIPE_V>();\n"
        )
        per_row = (
            f"            values[i] = firsts[i] / sqrt(seconds[i] + {recipe['epsilon']!r}f);"
        )
    elif recipe.get("post") == "sqrt":
        per_row = (
            f"            values[i] = sqrt(seconds[i]{divisor_text}"
            f" - (firsts[i]{divisor_text}) * (firsts[i]{divisor_text}));"
        )
    else:
        per_row = (
            f"            values[i] = seconds[i]{divisor_text}"
            f" - (firsts[i]{divisor_text}) * (firsts[i]{divisor_text});"
        )

    recipe["extra_conditions"] = conditions

    text = _TWO_REDUCE_TEMPLATE
    text = text.replace("@ROWS_PER_BATCH@", str(ROWS_PER_BATCH))
    text = text.replace("@NAME@", recipe["name"])
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@OUTPUT@", recipe["output"])
    text = text.replace("@COLUMNS_DECLARATION@", columns_declaration)
    text = text.replace("@BUFFER_EXTENT@", buffer_extent)
    text = text.replace("@EXTRA_PARAMETERS@", extra_parameters)
    text = text.replace("@FIRST_ROW_OP@", first_row_op)
    text = text.replace("@SECOND_ROW_OP@", second_row_op)
    text = text.replace("@PER_ROW@", per_row)

    return _apply_vecstore(text), _guard_text(recipe, kernel, extra_arguments)


def _detect_l1_l2(context):
    """``sum(|x|) / sqrt(sum(x*x) + eps)``：先 Abs 再两遍 ReduceSum。"""
    if not enabled(SWITCH_TWOPASS, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    operations = context.operations
    division = operations.get(store.operands[0])

    if division is None or division.opcode != "arith.div" or len(division.operands) != 2:
        return None

    absolute = operations.get(division.operands[0])

    if absolute is None or absolute.opcode != "reduce.sum" or len(absolute.operands) != 1:
        return None

    absolute_row = operations.get(absolute.operands[0])
    input_name = None
    absolute_nodes = 0

    if absolute_row is not None and absolute_row.opcode == "math.abs" and len(absolute_row.operands) == 1:
        input_name = absolute_row.operands[0]
        absolute_nodes = 1
    elif absolute_row is not None and absolute_row.opcode == "select.where" and len(absolute_row.operands) == 3:
        condition, negative, positive = absolute_row.operands
        compare = operations.get(condition)
        subtract = operations.get(negative)

        if (
            positive in context.variables
            and compare is not None
            and compare.opcode == "cmp.lt"
            and compare.operands[0] == positive
            and _constant_of(context, compare.operands[1]) == 0.0
            and subtract is not None
            and subtract.opcode == "arith.sub"
            and _constant_of(context, subtract.operands[0]) == 0.0
            and subtract.operands[1] == positive
        ):
            input_name = positive
            absolute_nodes = 3

    if input_name is None:
        return None

    square_root = operations.get(division.operands[1])

    if square_root is None or square_root.opcode != "math.sqrt" or len(square_root.operands) != 1:
        return None

    addition = operations.get(square_root.operands[0])

    if addition is None or addition.opcode != "arith.add" or len(addition.operands) != 2:
        return None

    epsilon = None

    for constant_name, inner in (
        (addition.operands[0], addition.operands[1]),
        (addition.operands[1], addition.operands[0]),
    ):
        constant = _constant_of(context, constant_name)

        if constant is not None:
            epsilon = constant

            break

    if epsilon is None:
        return None

    total = operations.get(inner)

    if total is None or total.opcode != "reduce.sum" or total.operands[0] == absolute.operands[0]:
        return None

    square = operations.get(total.operands[0])

    if square is None or square.opcode != "arith.mul" or len(square.operands) != 2:
        return None

    if square.operands[0] != square.operands[1] or square.operands[0] != input_name:
        return None

    stripped = {
        "kind": "l1l2",
        "operator": "sum",
        "epsilon": epsilon,
        "divisor": None,
        "scale": None,
        "post": None,
        "post_add": None,
        "map": None,
        "keepdim": False,
        "input": input_name,
        "nodes": 6 + absolute_nodes,
        "output": output_name,
        "name": "row-l1l2",
    }

    return _finish(context, stripped)


def _lookup_literal(operations, name):
    operation = operations.get(name)

    if operation is None or operation.opcode != "arith.constant":
        return None

    try:
        return float(str(operation.attrs.get("value")))
    except (TypeError, ValueError):
        return None


_OUTROW_TEMPLATE = """
// ---- AscendC 行变换 recipe（NineToothed 追加）：@NAME@ ----
// nt-row-reduce-recipe: @NAME@
// 每 block 吃整段行；一次 ReduceSum 算出行标量，整行变换后 DataCopy 写回（2D 输出）。
constexpr int32_t NT_RPI = @ROWS_PER_BATCH@;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
    GM_ADDR @OUTPUT@,
    int64_t nt_rows@EXTRA_PARAMETERS@
) {
@COLUMNS_DECLARATION@
    if (nt_rows <= 0) { return; }

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) { return; }
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_row_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_red_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_work_buf;
    TBuf<TPosition::VECCALC> nt_scalar_buf;
    LocalTensor<float> nt_rows_t[NT_RPI];
    LocalTensor<float> nt_reds_t[NT_RPI];

    for (int32_t i = 0; i < NT_RPI; ++i) {
        pipe.InitBuffer(nt_row_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_red_bufs[i], 32);
        nt_rows_t[i] = nt_row_bufs[i].Get<float>();
        nt_reds_t[i] = nt_red_bufs[i].Get<float>();
    }

    pipe.InitBuffer(nt_work_buf, @BUFFER_EXTENT@);
    LocalTensor<float> nt_work = nt_work_buf.Get<float>();
    pipe.InitBuffer(nt_scalar_buf, @BUFFER_EXTENT@);
    LocalTensor<float> nt_scalar = nt_scalar_buf.Get<float>();

    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_rows * NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*)@OUTPUT@, nt_rows * NT_COLS);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RPI) {
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i < nt_end) { DataCopy(nt_rows_t[i], nt_in[(row + i) * NT_COLS], NT_COLS); }
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
@MAP_ROW@
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            ReduceSum(nt_reds_t[i], nt_rows_t[i], nt_work, NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float scalars[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            scalars[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
@ROW_TRANSFORM@
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(nt_out[(row + i) * NT_COLS], nt_rows_t[i], NT_COLS);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
"""


def _outrow_square_of(context, name, input_name):
    """``sum(mul(x, x))`` → True；否则 False。"""
    operations = context.operations
    total = operations.get(name)

    if total is None or total.opcode != "reduce.sum" or len(total.operands) != 1:
        return False

    square = operations.get(total.operands[0])

    return (
        square is not None
        and square.opcode == "arith.mul"
        and square.operands == (input_name, input_name)
    )


def _outrow_epsilon(context, addition):
    """``add(x, eps)`` / ``maximum(x, eps)`` → eps；认不出返回 ``None``。"""
    if addition is None or addition.opcode not in {"arith.add", "arith.maximum"}:
        return None

    if len(addition.operands) != 2:
        return None

    for constant_name, inner in (
        (addition.operands[0], addition.operands[1]),
        (addition.operands[1], addition.operands[0]),
    ):
        constant = _constant_of(context, constant_name)

        if constant is not None:
            return constant, inner

    return None


def _detect_outrow(context):
    """2D 整行输出：``center`` / ``normalize`` / ``normalize_l2`` / ``normalize_rms``。"""
    if not enabled(SWITCH_OUTROW, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    operations = context.operations
    top = operations.get(store.operands[0])

    if top is None or len(top.operands) != 2:
        return None

    input_name, broadcast_name = top.operands

    if input_name not in context.variables:
        return None

    broadcast = operations.get(broadcast_name)

    if (
        broadcast is None
        or broadcast.opcode != _VIEW
        or str(broadcast.attrs.get("subscript")) != "(:, None)"
        or len(broadcast.operands) != 1
    ):
        return None

    inner = operations.get(broadcast.operands[0])
    variant = None
    divisor = None
    epsilon = None
    nodes = 0

    if top.opcode == "arith.sub":
        # center：x - (sum(x) / k)
        if inner is not None and inner.opcode == "arith.div" and len(inner.operands) == 2:
            total = operations.get(inner.operands[0])

            if total is not None and total.opcode == "reduce.sum" and total.operands == (input_name,):
                divisor = _divisor_of(context, inner.operands[1])

                if divisor is not None:
                    variant = "center"
                    nodes = 4

    elif top.opcode == "arith.div":
        if inner is None:
            return None

        if inner.opcode == "arith.maximum":
            # normalize：max(sqrt(sum(x*x)), eps)
            found = _outrow_epsilon(context, inner)

            if found is None:
                return None

            epsilon, square_root_name = found
            square_root = operations.get(square_root_name)

            if square_root is None or square_root.opcode != "math.sqrt":
                return None

            if _outrow_square_of(context, square_root.operands[0], input_name):
                variant = "normalize"
                nodes = 6

        elif inner.opcode == "math.sqrt":
            addition = operations.get(inner.operands[0])
            found = _outrow_epsilon(context, addition)

            if found is None:
                return None

            epsilon, total_name = found
            divided = operations.get(total_name)

            if divided is not None and divided.opcode == "arith.div" and len(divided.operands) == 2:
                # normalize_rms：sqrt(sum(x*x) / k + eps)
                divisor = _divisor_of(context, divided.operands[1])

                if divisor is None:
                    return None

                if _outrow_square_of(context, divided.operands[0], input_name):
                    variant = "normalize_rms"
                    nodes = 7
            elif _outrow_square_of(context, total_name, input_name):
                # normalize_l2：sqrt(sum(x*x) + eps)
                variant = "normalize_l2"
                nodes = 6

    if variant is None:
        return None

    stripped = {
        "kind": "outrow",
        "operator": "sum",
        "variant": variant,
        "divisor": divisor,
        "epsilon": epsilon,
        "scale": None,
        "post": None,
        "post_add": None,
        "map": "square" if variant != "center" else None,
        "keepdim": False,
        "input": input_name,
        "nodes": nodes,
        "output": output_name,
        "name": f"row-out-{variant}",
    }

    return _finish(context, stripped, allow_full_row=True)


def _render_outrow(recipe, kernel_name):
    kernel = f"{kernel_name}_rowreduce"
    columns_declaration, buffer_extent, extra_parameters, extra_arguments = _columns_wiring(recipe)
    variant = recipe["variant"]
    divisor = recipe.get("divisor") or {}
    target = f"({recipe['columns']})" if recipe["columns"] is not None else f"({recipe['cols']})"
    conditions = []

    if divisor.get("kind") == "param":
        extra_parameters += ",\n    float nt_div"
        extra_arguments += f", (float)({divisor['value']})"
        conditions.append(f"((float)({divisor['value']})) == ((float)({target}))")
        divisor_text = "nt_div"
    elif divisor:
        divisor_text = f"{divisor['value']!r}f"
    else:
        divisor_text = "1.0f"

    epsilon_text = f"{recipe['epsilon']!r}f" if recipe.get("epsilon") is not None else "0.0f"

    map_row = ""

    if variant != "center":
        map_row = (
            "        for (int32_t i = 0; i < NT_RPI; ++i) {\n"
            "            if (row + i >= nt_end) { break; }\n"
            "            Mul(nt_rows_t[i], nt_rows_t[i], nt_rows_t[i], NT_COLS);\n"
            "        }\n"
            "        PipeBarrier<PIPE_V>();\n"
        )

    if variant == "center":
        row_transform = (
            f"            scalars[i] = scalars[i] / ({divisor_text});\n"
            "            Adds(nt_rows_t[i], nt_rows_t[i], -scalars[i], NT_COLS);"
        )
    elif variant == "normalize":
        row_transform = (
            "            scalars[i] = sqrt(scalars[i]);\n"
            f"            scalars[i] = scalars[i] > {epsilon_text} ? scalars[i] : {epsilon_text};\n"
            "            Duplicate(nt_scalar, scalars[i], NT_COLS);\n"
            "            PipeBarrier<PIPE_V>();\n"
            "            Div(nt_rows_t[i], nt_rows_t[i], nt_scalar, NT_COLS);"
        )
    elif variant == "normalize_rms":
        row_transform = (
            f"            scalars[i] = sqrt(scalars[i] / ({divisor_text}) + {epsilon_text});\n"
            "            Duplicate(nt_scalar, scalars[i], NT_COLS);\n"
            "            PipeBarrier<PIPE_V>();\n"
            "            Div(nt_rows_t[i], nt_rows_t[i], nt_scalar, NT_COLS);"
        )
    else:
        row_transform = (
            f"            scalars[i] = sqrt(scalars[i] + {epsilon_text});\n"
            "            Duplicate(nt_scalar, scalars[i], NT_COLS);\n"
            "            PipeBarrier<PIPE_V>();\n"
            "            Div(nt_rows_t[i], nt_rows_t[i], nt_scalar, NT_COLS);"
        )

    recipe["extra_conditions"] = conditions

    text = _OUTROW_TEMPLATE
    text = text.replace("@ROWS_PER_BATCH@", str(ROWS_PER_BATCH))
    text = text.replace("@NAME@", recipe["name"])
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@OUTPUT@", recipe["output"])
    text = text.replace("@COLUMNS_DECLARATION@", columns_declaration)
    text = text.replace("@BUFFER_EXTENT@", buffer_extent)
    text = text.replace("@EXTRA_PARAMETERS@", extra_parameters)
    text = text.replace("@MAP_ROW@", map_row)
    text = text.replace("@ROW_TRANSFORM@", row_transform)

    return text, _guard_text(recipe, kernel, extra_arguments)


_OUTROW_MAX_TEMPLATE = """
// ---- AscendC 行 softmax 族 recipe（NineToothed 追加）：@NAME@ ----
// nt-row-reduce-recipe: @NAME@
// 每 block 吃整段行；先 ReduceMax 稳定化，再 sum(exp(...))，整行写回（2D 输出）。
constexpr int32_t NT_RPI = @ROWS_PER_BATCH@;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
    GM_ADDR @OUTPUT@,
    int64_t nt_rows@EXTRA_PARAMETERS@
) {
@COLUMNS_DECLARATION@
    if (nt_rows <= 0) { return; }

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) { return; }
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_row_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_tmp_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_red_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_work_buf;
    TBuf<TPosition::VECCALC> nt_scalar_buf;
    LocalTensor<float> nt_rows_t[NT_RPI];
    LocalTensor<float> nt_tmps_t[NT_RPI];
    LocalTensor<float> nt_reds_t[NT_RPI];

    for (int32_t i = 0; i < NT_RPI; ++i) {
        pipe.InitBuffer(nt_row_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_tmp_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_red_bufs[i], 32);
        nt_rows_t[i] = nt_row_bufs[i].Get<float>();
        nt_tmps_t[i] = nt_tmp_bufs[i].Get<float>();
        nt_reds_t[i] = nt_red_bufs[i].Get<float>();
    }

    pipe.InitBuffer(nt_work_buf, @BUFFER_EXTENT@);
    LocalTensor<float> nt_work = nt_work_buf.Get<float>();
    pipe.InitBuffer(nt_scalar_buf, @BUFFER_EXTENT@);
    LocalTensor<float> nt_scalar = nt_scalar_buf.Get<float>();

    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_rows * NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*)@OUTPUT@, nt_rows * NT_COLS);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RPI) {
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i < nt_end) { DataCopy(nt_rows_t[i], nt_in[(row + i) * NT_COLS], NT_COLS); }
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
@PRE_ROW@
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            ReduceMax(nt_reds_t[i], nt_rows_t[i], nt_work, NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float maxima[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            maxima[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
@MID_ROW@
        }

        PipeBarrier<PIPE_V>();

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            ReduceSum(nt_reds_t[i], @SUM_SOURCE@, nt_work, NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float sums[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            sums[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
@FINAL_ROW@
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(nt_out[(row + i) * NT_COLS], nt_rows_t[i], NT_COLS);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
"""


def _detect_outrow_max(context):
    """2D 整行输出 softmax 族：``log_softmax`` / ``softmin`` / ``_safe_softmax``。"""
    if not enabled(SWITCH_OUTROW, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    operations = context.operations
    top = operations.get(store.operands[0])

    if top is None or len(top.operands) != 2:
        return None

    variant = None
    input_name = None
    nodes = 0

    if top.opcode == "arith.sub":
        # log_softmax 有两种等价写法（都能归一成 ``c - log(sum(exp(c)))``，``c = x - max``）：
        #  (a) inline：x - view(max + log(sum(exp(x - view(max)))))
        #  (b) shared：c - view(log(sum(exp(c))))，``c`` 被 CSE 提出来共享（语料里非 width 变体）
        # 非 width 变体先对 x 做一次无损 ``tensor.cast``，这里剥一层并计入节点数。
        left_name = top.operands[0]
        cast_nodes = 0
        shared_centered = False

        if left_name not in context.variables:
            node = operations.get(left_name)

            if node is not None and node.opcode == _CAST and len(node.operands) == 1:
                cast_nodes = 1
                left_name = node.operands[0]
            elif node is not None and node.opcode == "arith.sub" and len(node.operands) == 2:
                # shared 形态：centered 子图被提出来复用
                centered_row, centered_view_name = node.operands
                centered_view = operations.get(centered_view_name)
                centered_max = (
                    operations.get(centered_view.operands[0])
                    if centered_view is not None and centered_view.operands
                    else None
                )

                if centered_row not in context.variables:
                    cast = operations.get(centered_row)

                    if cast is not None and cast.opcode == _CAST and len(cast.operands) == 1:
                        cast_nodes = 1
                        centered_row = cast.operands[0]

                if (
                    centered_row in context.variables
                    and centered_view is not None
                    and centered_view.opcode == _VIEW
                    and centered_max is not None
                    and centered_max.opcode == "reduce.max"
                    and centered_max.operands == (node.operands[0],)
                ):
                    shared_centered = True
                    input_name = centered_row
                    left_name = ""

        if left_name:
            input_name = left_name

        outer_view = operations.get(top.operands[1])
        added = operations.get(outer_view.operands[0]) if outer_view is not None and outer_view.operands else None

        if shared_centered:
            logarithm = added
            total = operations.get(logarithm.operands[0]) if logarithm is not None and logarithm.operands else None
            exponential = operations.get(total.operands[0]) if total is not None and total.operands else None

            if (
                outer_view is not None
                and outer_view.opcode == _VIEW
                and logarithm is not None
                and logarithm.opcode == "math.log"
                and total is not None
                and total.opcode == "reduce.sum"
                and exponential is not None
                and exponential.opcode == "math.exp"
                and exponential.operands == (top.operands[0],)
            ):
                variant = "log_softmax"
                nodes = 8 + cast_nodes

        maximum = operations.get(added.operands[0]) if added is not None and len(added.operands) == 2 else None
        logarithm = operations.get(added.operands[1]) if added is not None and len(added.operands) == 2 else None

        if (
            outer_view is not None
            and outer_view.opcode == _VIEW
            and added is not None
            and added.opcode == "arith.add"
            and maximum is not None
            and maximum.opcode == "reduce.max"
            and maximum.operands == (top.operands[0],)
            and logarithm is not None
            and logarithm.opcode == "math.log"
        ):
            total = operations.get(logarithm.operands[0])
            exponential = operations.get(total.operands[0]) if total is not None and total.operands else None
            difference = operations.get(exponential.operands[0]) if exponential is not None and exponential.operands else None
            broadcast = operations.get(difference.operands[1]) if difference is not None and len(difference.operands) == 2 else None

            if (
                total is not None
                and total.opcode == "reduce.sum"
                and exponential is not None
                and exponential.opcode == "math.exp"
                and difference is not None
                and difference.opcode == "arith.sub"
                and difference.operands[0] == top.operands[0]
                and broadcast is not None
                and broadcast.opcode == _VIEW
                and broadcast.operands == (added.operands[0],)
            ):
                variant = "log_softmax"
                nodes = 9 + cast_nodes

    elif top.opcode == "arith.div" and len(top.operands) == 2:
        exponential_name, sums_name = top.operands
        exponential = operations.get(exponential_name)
        sums_view = operations.get(sums_name)
        sums = operations.get(sums_view.operands[0]) if sums_view is not None and sums_view.operands else None

        if (
            exponential is not None
            and exponential.opcode == "math.exp"
            and sums_view is not None
            and sums_view.opcode == _VIEW
            and sums is not None
            and sums.opcode == "reduce.sum"
            and sums.operands == (exponential_name,)
        ):
            difference = operations.get(exponential.operands[0])

            if difference is not None and difference.opcode == "arith.sub" and len(difference.operands) == 2:
                negative, broadcast_name = difference.operands
                broadcast = operations.get(broadcast_name)
                inner_max = operations.get(broadcast.operands[0]) if broadcast is not None and broadcast.operands else None
                negated = _negated_operand(context, negative)

                if (
                    broadcast is not None
                    and broadcast.opcode == _VIEW
                    and inner_max is not None
                    and inner_max.opcode == "reduce.max"
                    and inner_max.operands == (negative,)
                    and negated is not None
                    and negated in context.variables
                ):
                    # softmin：softmax(-x)
                    variant = "softmin"
                    input_name = negated
                    nodes = 8

    if variant is None or input_name not in context.variables:
        return None

    stripped = {
        "kind": "outrow-max",
        "operator": "max",
        "variant": variant,
        "divisor": None,
        "epsilon": None,
        "scale": None,
        "post": None,
        "post_add": None,
        "map": None,
        "keepdim": False,
        "input": input_name,
        "nodes": nodes,
        "output": output_name,
        "name": f"row-out-{variant.strip('_')}",
    }

    return _finish(context, stripped, allow_full_row=True)


def _detect_safe_softmax(context):
    """``_safe_softmax``：分母 ``where(sum==0, 1, sum)`` + 分子 ``exp(where(max==-inf, -inf, x-max))``。"""
    if not enabled(SWITCH_OUTROW, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    operations = context.operations
    division = operations.get(store.operands[0])

    if division is None or division.opcode != "arith.div" or len(division.operands) != 2:
        return None

    numerator = operations.get(division.operands[0])
    denominator = operations.get(division.operands[1])

    if numerator is None or numerator.opcode != "math.exp" or len(numerator.operands) != 1:
        return None

    if denominator is None or denominator.opcode != "select.where" or len(denominator.operands) != 3:
        return None

    condition, one_name, fallback = denominator.operands
    guarded = operations.get(fallback)

    if _constant_of(context, one_name) != 1.0 or guarded is None or guarded.opcode != _VIEW:
        return None

    if len(guarded.operands) != 1:
        return None

    denominator_compare = operations.get(condition)

    if denominator_compare is None or denominator_compare.opcode != "cmp.eq":
        return None

    if denominator_compare.operands != (fallback, denominator_compare.operands[1]):
        return None

    if _constant_of(context, denominator_compare.operands[1]) != 0.0:
        return None

    total = operations.get(guarded.operands[0])

    if total is None or total.opcode != "reduce.sum" or total.operands != (division.operands[0],):
        return None

    masked = operations.get(numerator.operands[0])

    if masked is None or masked.opcode != "select.where" or len(masked.operands) != 3:
        return None

    mask_condition, negative_infinity, difference_name = masked.operands
    difference = operations.get(difference_name)

    if difference is None or difference.opcode != "arith.sub" or len(difference.operands) != 2:
        return None

    input_name, broadcast_name = difference.operands

    if input_name not in context.variables:
        return None

    broadcast = operations.get(broadcast_name)

    if (
        broadcast is None
        or broadcast.opcode != _VIEW
        or len(broadcast.operands) != 1
        or broadcast.operands == (difference_name,)
    ):
        return None

    maximum_name = broadcast.operands[0]
    maximum = operations.get(maximum_name)

    if maximum is None or maximum.opcode != "reduce.max" or maximum.operands != (input_name,):
        return None

    mask = operations.get(mask_condition)

    if mask is None or mask.opcode != "cmp.eq" or mask.operands != (broadcast_name, negative_infinity):
        return None

    if _constant_of(context, negative_infinity) != float("-inf"):
        return None

    stripped = {
        "kind": "outrow-max",
        "operator": "max",
        "variant": "_safe_softmax",
        "divisor": None,
        "epsilon": None,
        "scale": None,
        "post": None,
        "post_add": None,
        "map": None,
        "keepdim": False,
        "input": input_name,
        "nodes": 11,
        "output": output_name,
        "name": "row-out-safe-softmax",
    }

    return _finish(context, stripped, allow_full_row=True)


def _render_outrow_max(recipe, kernel_name):
    kernel = f"{kernel_name}_rowreduce"
    columns_declaration, buffer_extent, extra_parameters, extra_arguments = _columns_wiring(recipe)
    variant = recipe["variant"]
    pre_row = ""
    sum_source = "nt_rows_t[i]"

    if variant == "log_softmax":
        mid_row = (
            "            Adds(nt_rows_t[i], nt_rows_t[i], -maxima[i], NT_COLS);\n"
            "            Exp(nt_tmps_t[i], nt_rows_t[i], NT_COLS);"
        )
        sum_source = "nt_tmps_t[i]"
        # log_softmax = c - log(sum(exp(c)))，c = x - max。行缓冲里已经是 c：
        # 这里只能再减 log(sum)，**不能**把 max 加回来（上一版在这里多减了一个 max）。
        # 注意：复用已声明的 ``sums`` 数组，不要写 ``scalars``（本模板没有声明它）。
        final_row = (
            "            sums[i] = nt_log(sums[i]);\n"
            "            Adds(nt_rows_t[i], nt_rows_t[i], -sums[i], NT_COLS);"
        )
    elif variant == "softmin":
        pre_row = (
            "        for (int32_t i = 0; i < NT_RPI; ++i) {\n"
            "            if (row + i >= nt_end) { break; }\n"
            "            Muls(nt_rows_t[i], nt_rows_t[i], -1.0f, NT_COLS);\n"
            "        }\n"
            "        PipeBarrier<PIPE_V>();\n"
        )
        mid_row = (
            "            Adds(nt_rows_t[i], nt_rows_t[i], -maxima[i], NT_COLS);\n"
            "            Exp(nt_rows_t[i], nt_rows_t[i], NT_COLS);"
        )
        final_row = (
            "            Duplicate(nt_scalar, sums[i], NT_COLS);\n"
            "            PipeBarrier<PIPE_V>();\n"
            "            Div(nt_rows_t[i], nt_rows_t[i], nt_scalar, NT_COLS);"
        )
    else:
        # -inf 判定用位模式（0xFF800000）而不是 ``std::numeric_limits<float>::infinity()``：
        # 后者在 bisheng 的 __global__ [aicore] 里会解析成 host 函数，编不过。
        mid_row = (
            "            union { float f; uint32_t u; } nt_max_word;\n"
            "            nt_max_word.f = maxima[i];\n"
            "            if (nt_max_word.u == 0xFF800000u) {\n"
            "                Duplicate(nt_rows_t[i], 0.0f, NT_COLS);\n"
            "            } else {\n"
            "                Adds(nt_rows_t[i], nt_rows_t[i], -maxima[i], NT_COLS);\n"
            "                Exp(nt_rows_t[i], nt_rows_t[i], NT_COLS);\n"
            "            }"
        )
        final_row = (
            "            sums[i] = sums[i] == 0.0f ? 1.0f : sums[i];\n"
            "            Duplicate(nt_scalar, sums[i], NT_COLS);\n"
            "            PipeBarrier<PIPE_V>();\n"
            "            Div(nt_rows_t[i], nt_rows_t[i], nt_scalar, NT_COLS);"
        )

    recipe["extra_conditions"] = []

    text = _OUTROW_MAX_TEMPLATE
    text = text.replace("@ROWS_PER_BATCH@", str(ROWS_PER_BATCH))
    text = text.replace("@NAME@", recipe["name"])
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@OUTPUT@", recipe["output"])
    text = text.replace("@COLUMNS_DECLARATION@", columns_declaration)
    text = text.replace("@BUFFER_EXTENT@", buffer_extent)
    text = text.replace("@EXTRA_PARAMETERS@", extra_parameters)
    text = text.replace("@PRE_ROW@", pre_row)
    text = text.replace("@MID_ROW@", mid_row)
    text = text.replace("@SUM_SOURCE@", sum_source)
    text = text.replace("@FINAL_ROW@", final_row)

    return text, _guard_text(recipe, kernel, extra_arguments)


def _detect_softmax_entropy(context):
    """``softmax_entropy``：``-sum(p * log(p + eps))``，``p = exp(x - max) / sum``（1D 输出）。"""
    if not enabled(SWITCH_OUTROW, "0"):
        return None

    head = _head(context)

    if head is None:
        return None

    store, output_name, _output = head
    operations = context.operations
    total_name = _negated_operand(context, store.operands[0])

    if total_name is None:
        return None

    total = operations.get(total_name)

    if total is None or total.opcode != "reduce.sum" or len(total.operands) != 1:
        return None

    product = operations.get(total.operands[0])

    if product is None or product.opcode != "arith.mul" or len(product.operands) != 2:
        return None

    probability_name, logarithm_name = product.operands
    logarithm = operations.get(logarithm_name)
    probability = operations.get(probability_name)

    if logarithm is None or logarithm.opcode != "math.log" or len(logarithm.operands) != 1:
        return None

    shifted = operations.get(logarithm.operands[0])

    if shifted is None or shifted.opcode != "arith.add" or len(shifted.operands) != 2:
        return None

    epsilon = None

    for constant_name, inner in (
        (shifted.operands[0], shifted.operands[1]),
        (shifted.operands[1], shifted.operands[0]),
    ):
        constant = _constant_of(context, constant_name)

        if constant is not None:
            epsilon = constant

            break

    if epsilon is None or inner != probability_name:
        return None

    if probability is None or probability.opcode != "arith.div" or len(probability.operands) != 2:
        return None

    exponential_name, sums_name = probability.operands
    exponential = operations.get(exponential_name)
    sums_view = operations.get(sums_name)

    if exponential is None or exponential.opcode != "math.exp":
        return None

    if sums_view is None or sums_view.opcode != _VIEW or len(sums_view.operands) != 1:
        return None

    sums = operations.get(sums_view.operands[0])

    if sums is None or sums.opcode != "reduce.sum" or sums.operands != (exponential_name,):
        return None

    centered = operations.get(exponential.operands[0])

    if centered is None or centered.opcode != "arith.sub" or len(centered.operands) != 2:
        return None

    input_name, broadcast_name = centered.operands

    if input_name not in context.variables:
        return None

    broadcast = operations.get(broadcast_name)

    if broadcast is None or broadcast.opcode != _VIEW or len(broadcast.operands) != 1:
        return None

    maximum = operations.get(broadcast.operands[0])

    if maximum is None or maximum.opcode != "reduce.max" or maximum.operands != (input_name,):
        return None

    stripped = {
        "kind": "entropy",
        "operator": "sum",
        "epsilon": epsilon,
        "divisor": None,
        "scale": None,
        "post": None,
        "post_add": None,
        "map": None,
        "keepdim": False,
        "input": input_name,
        "nodes": 12,
        "output": output_name,
        "name": "row-softmax-entropy",
    }

    return _finish(context, stripped)


_ENTROPY_TEMPLATE = """
// ---- AscendC 行 softmax 熵 recipe（NineToothed 追加）：@NAME@ ----
// nt-row-reduce-recipe: @NAME@
// 每 block 吃整段行：max 稳定化 → p = exp(x-max)/sum → -sum(p*log(p+eps))，三遍归约。
constexpr int32_t NT_RPI = @ROWS_PER_BATCH@;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
    GM_ADDR @OUTPUT@,
    int64_t nt_rows@EXTRA_PARAMETERS@
) {
@COLUMNS_DECLARATION@
    if (nt_rows <= 0) { return; }

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) { return; }
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_row_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_tmp_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_red_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_work_buf;
    TBuf<TPosition::VECCALC> nt_scalar_buf;
    LocalTensor<float> nt_rows_t[NT_RPI];
    LocalTensor<float> nt_tmps_t[NT_RPI];
    LocalTensor<float> nt_reds_t[NT_RPI];

    for (int32_t i = 0; i < NT_RPI; ++i) {
        pipe.InitBuffer(nt_row_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_tmp_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_red_bufs[i], 32);
        nt_rows_t[i] = nt_row_bufs[i].Get<float>();
        nt_tmps_t[i] = nt_tmp_bufs[i].Get<float>();
        nt_reds_t[i] = nt_red_bufs[i].Get<float>();
    }

    pipe.InitBuffer(nt_work_buf, @BUFFER_EXTENT@);
    LocalTensor<float> nt_work = nt_work_buf.Get<float>();
    pipe.InitBuffer(nt_scalar_buf, @BUFFER_EXTENT@);
    LocalTensor<float> nt_scalar = nt_scalar_buf.Get<float>();

    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_rows * NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*)@OUTPUT@, nt_rows);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RPI) {
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i < nt_end) { DataCopy(nt_rows_t[i], nt_in[(row + i) * NT_COLS], NT_COLS); }
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            ReduceMax(nt_reds_t[i], nt_rows_t[i], nt_work, NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float maxima[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            maxima[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            Adds(nt_rows_t[i], nt_rows_t[i], -maxima[i], NT_COLS);
            Exp(nt_rows_t[i], nt_rows_t[i], NT_COLS);
            ReduceSum(nt_reds_t[i], nt_rows_t[i], nt_work, NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float sums[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            sums[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            Duplicate(nt_scalar, sums[i], NT_COLS);
            PipeBarrier<PIPE_V>();
            Div(nt_tmps_t[i], nt_rows_t[i], nt_scalar, NT_COLS);
            Adds(nt_rows_t[i], nt_tmps_t[i], @EPSILON@f, NT_COLS);
            Ln(nt_rows_t[i], nt_rows_t[i], NT_COLS);
            Mul(nt_tmps_t[i], nt_tmps_t[i], nt_rows_t[i], NT_COLS);
            ReduceSum(nt_reds_t[i], nt_tmps_t[i], nt_work, NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float totals[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            totals[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            nt_out.SetValue(row + i, -totals[i]);
        }

        PipeBarrier<PIPE_ALL>();
    }
}
"""


def _render_softmax_entropy(recipe, kernel_name):
    kernel = f"{kernel_name}_rowreduce"
    columns_declaration, buffer_extent, extra_parameters, extra_arguments = _columns_wiring(recipe)
    recipe["extra_conditions"] = []

    text = _ENTROPY_TEMPLATE
    text = text.replace("@ROWS_PER_BATCH@", str(ROWS_PER_BATCH))
    text = text.replace("@NAME@", recipe["name"])
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@OUTPUT@", recipe["output"])
    text = text.replace("@COLUMNS_DECLARATION@", columns_declaration)
    text = text.replace("@BUFFER_EXTENT@", buffer_extent)
    text = text.replace("@EXTRA_PARAMETERS@", extra_parameters)
    text = text.replace("@EPSILON@", repr(recipe.get("epsilon")))

    return text, _guard_text(recipe, kernel, extra_arguments)


def _detect_pairwise(context):
    """``sqrt(sum(((x - y) + eps)^2))``（``pairwise_distance`` / ``pdist``）：两个 2D 输入。"""
    if not enabled(SWITCH_MULTI, "0"):
        return None

    if len(context.variables) != 2 or len(context.outputs) != 1 or len(context.stores) != 1:
        return None

    x_name, y_name = context.variables
    output_name = context.outputs[0]
    x_info = context.tensors.get(x_name)
    y_info = context.tensors.get(y_name)
    output = context.tensors.get(output_name)

    if x_info is None or y_info is None or output is None:
        return None

    if output.ndim != 1 or _normalize_dtype(output.dtype) != "float32":
        return None

    for info in (x_info, y_info):
        if info.ndim != 2 or _normalize_dtype(info.dtype) != "float32":
            return None

    store = context.stores[0]

    if len(store.operands) != 2 or store.operands[1] != output_name:
        return None

    operations = context.operations
    square_root = operations.get(store.operands[0])

    if square_root is None or square_root.opcode != "math.sqrt" or len(square_root.operands) != 1:
        return None

    total = operations.get(square_root.operands[0])

    if total is None or total.opcode != "reduce.sum" or str(total.attrs.get("axis")) != "1":
        return None

    if len(total.operands) != 1:
        return None

    product = operations.get(total.operands[0])

    if product is None or product.opcode != "arith.mul" or len(product.operands) != 2:
        return None

    if product.operands[0] != product.operands[1]:
        return None

    addition = operations.get(product.operands[0])

    if addition is None or addition.opcode != "arith.add" or len(addition.operands) != 2:
        return None

    epsilon = None
    inner = None

    for constant_name, candidate in (
        (addition.operands[0], addition.operands[1]),
        (addition.operands[1], addition.operands[0]),
    ):
        constant = _constant_of(context, constant_name)

        if constant is not None:
            epsilon = constant
            inner = candidate

            break

    if epsilon is None or inner is None:
        return None

    difference = operations.get(inner)

    if difference is None or difference.opcode != "arith.sub" or difference.operands != (x_name, y_name):
        return None

    if _graph_size(context) != 5:
        return None

    x_shape = _shape(x_info)
    y_shape = _shape(y_info)
    x_tile = _tile(context, x_name)
    y_tile = _tile(context, y_name)

    if x_tile is None or y_tile is None or len(x_tile) != 2 or len(y_tile) != 2:
        return None

    columns = _static(x_tile[1])

    if columns is not None:
        if columns <= 0 or columns > MAX_COLS or columns % 8 != 0:
            return None

        if y_tile[1] != x_tile[1]:
            if _static(y_tile[1]) != columns:
                return None
    elif x_tile[1] != x_shape[1] or y_tile[1] != y_shape[1]:
        return None

    output_shape = _shape(output)

    if not output_shape or len(output_shape) != 1:
        return None

    conditions = [f"({x_shape[0]}) > 0", f"({y_shape[0]}) == ({x_shape[0]})"]

    if output_shape[0] != x_shape[0]:
        conditions.append(f"({output_shape[0]}) == ({x_shape[0]})")

    target = f"({columns})" if columns is not None else f"({x_shape[1]})"

    if columns is not None:
        conditions += [f"({x_shape[1]}) == ({columns})", f"({y_shape[1]}) == ({columns})"]
    else:
        conditions.append(f"({x_shape[1]}) <= {MAX_COLS}")

    for info, label in ((x_info, "x"), (y_info, "y")):
        strides = _strides(info)

        if len(strides) != 2 or _literal_not_one(strides[-1]):
            return None

        if _static(strides[0]) is not None and columns is not None and _static(strides[0]) != columns:
            return None

        if _static(strides[-1]) is None:
            conditions.append(f"({strides[-1]}) == 1")

        if _static(strides[0]) is None:
            conditions.append(f"({strides[0]}) == {target}")

    output_strides = _strides(output)

    if not output_strides or _literal_not_one(output_strides[0]):
        return None

    if _static(output_strides[0]) is None:
        conditions.append(f"({output_strides[0]}) == 1")

    return {
        "name": "row-pairwise-distance",
        "kind": "pairwise",
        "operator": "sum",
        "epsilon": epsilon,
        "divisor": None,
        "scale": None,
        "post": None,
        "post_add": None,
        "map": None,
        "input": x_name,
        "other": y_name,
        "output": output_name,
        "rows": x_shape[0],
        "out_rows": output_shape[0],
        "cols": x_shape[1],
        "columns": columns,
        "input_strides": _strides(x_info),
        "output_strides": output_strides,
        "full_row": False,
        "extra_conditions": conditions[2:],
        "condition_prefix": conditions[:2],
    }


_PAIRWISE_TEMPLATE = """
// (multi-pass row template: pairwise)
// ---- AscendC 行距离 recipe（NineToothed 追加）：@NAME@ ----
// nt-row-reduce-recipe: @NAME@
// 每 block 吃整段行：两次 DataCopy 搬 x/y，整行 Sub/Adds/Mul 后一次 ReduceSum，标量 sqrt。
constexpr int32_t NT_RPI = @ROWS_PER_BATCH@;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
    GM_ADDR @OTHER@,
    GM_ADDR @OUTPUT@,
    int64_t nt_rows@EXTRA_PARAMETERS@
) {
@COLUMNS_DECLARATION@
    if (nt_rows <= 0) { return; }

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) { return; }
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_row_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_other_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_red_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_work_bufs[NT_RPI];
    LocalTensor<float> nt_rows_t[NT_RPI];
    LocalTensor<float> nt_other_t[NT_RPI];
    LocalTensor<float> nt_reds_t[NT_RPI];
    LocalTensor<float> nt_work_t[NT_RPI];
@OUT_BUFFER_DECL@

    for (int32_t i = 0; i < NT_RPI; ++i) {
        pipe.InitBuffer(nt_row_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_other_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_red_bufs[i], 32);
        pipe.InitBuffer(nt_work_bufs[i], @BUFFER_EXTENT@);
        nt_rows_t[i] = nt_row_bufs[i].Get<float>();
        nt_other_t[i] = nt_other_bufs[i].Get<float>();
        nt_reds_t[i] = nt_red_bufs[i].Get<float>();
        nt_work_t[i] = nt_work_bufs[i].Get<float>();
    }

@OUT_BUFFER_INIT@
    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_other_gm;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_rows * NT_COLS);
    nt_other_gm.SetGlobalBuffer((__gm__ float*)@OTHER@, nt_rows * NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*)@OUTPUT@, nt_rows);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RPI) {
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i < nt_end) {
                DataCopy(nt_rows_t[i], nt_in[(row + i) * NT_COLS], NT_COLS);
                DataCopy(nt_other_t[i], nt_other_gm[(row + i) * NT_COLS], NT_COLS);
            }
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            Sub(nt_rows_t[i], nt_rows_t[i], nt_other_t[i], NT_COLS);
            Adds(nt_rows_t[i], nt_rows_t[i], @EPSILON@f, NT_COLS);
            Mul(nt_rows_t[i], nt_rows_t[i], nt_rows_t[i], NT_COLS);
            ReduceSum(nt_reds_t[i], nt_rows_t[i], nt_work_t[i], NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float values[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            values[i] = sqrt(*(__ubuf__ float*)nt_reds_t[i].GetPhyAddr());
        }

@OUT_STORE@

        PipeBarrier<PIPE_ALL>();
    }
}
"""


def _render_pairwise(recipe, kernel_name):
    kernel = f"{kernel_name}_rowreduce"
    columns_declaration, buffer_extent, extra_parameters, extra_arguments = _columns_wiring(recipe)

    text = _PAIRWISE_TEMPLATE
    text = text.replace("@ROWS_PER_BATCH@", str(ROWS_PER_BATCH))
    text = text.replace("@NAME@", recipe["name"])
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@OTHER@", recipe["other"])
    text = text.replace("@OUTPUT@", recipe["output"])
    text = text.replace("@COLUMNS_DECLARATION@", columns_declaration)
    text = text.replace("@BUFFER_EXTENT@", buffer_extent)
    text = text.replace("@EXTRA_PARAMETERS@", extra_parameters)
    text = text.replace("@EPSILON@", repr(recipe.get("epsilon")))

    conditions = list(recipe["condition_prefix"]) + list(recipe["extra_conditions"])
    recipe["extra_conditions"] = conditions

    return _apply_vecstore(text), _guard_pairwise(recipe, kernel, extra_arguments)


def _guard_pairwise(recipe, kernel, extra_arguments):
    condition = " && ".join(recipe["extra_conditions"])

    return (
        f"if ({condition}) {{\n"
        f"        int32_t nt_blocks = (int32_t)((({recipe['rows']}) + {ROWS_PER_BATCH} - 1) / {ROWS_PER_BATCH});\n"
        f"        if (nt_blocks > {MAX_BLOCKS}) {{ nt_blocks = {MAX_BLOCKS}; }}\n"
        f"        if (nt_blocks <= 0) {{ nt_blocks = 1; }}\n"
        f"        {kernel}_kernel<<<nt_blocks, nullptr, {{stream}}>>>("
        f"(GM_ADDR)(uintptr_t){recipe['input']}, (GM_ADDR)(uintptr_t){recipe['other']}, "
        f"(GM_ADDR)(uintptr_t){recipe['output']}, "
        f"(int64_t)({recipe['rows']}){extra_arguments});\n"
        f"        return 0;\n"
        f"    }}\n"
    )


def _multi_input_reduction(context, name, axis="1"):
    """``reduce.sum(op, axis=1)`` → op 名；否则 ``None``。"""
    total = context.operations.get(name)

    if total is None or total.opcode != "reduce.sum":
        return None

    if str(total.attrs.get("axis")) != axis or len(total.operands) != 1:
        return None

    return total.operands[0]


def _detect_cosine(context):
    """``cos(x, y) = sum(x*y) / max(sqrt(sum(x*x)) * sqrt(sum(y*y)), eps)``（两输入 1D 输出）。"""
    if not enabled(SWITCH_MULTI, "0"):
        return None

    if len(context.variables) != 2 or len(context.outputs) != 1 or len(context.stores) != 1:
        return None

    x_name, y_name = context.variables
    output_name = context.outputs[0]
    x_info = context.tensors.get(x_name)
    y_info = context.tensors.get(y_name)
    output = context.tensors.get(output_name)

    if x_info is None or y_info is None or output is None:
        return None

    if output.ndim != 1 or _normalize_dtype(output.dtype) != "float32":
        return None

    for info in (x_info, y_info):
        if info.ndim != 2 or _normalize_dtype(info.dtype) != "float32":
            return None

    store = context.stores[0]

    if len(store.operands) != 2 or store.operands[1] != output_name:
        return None

    operations = context.operations
    division = operations.get(store.operands[0])

    if division is None or division.opcode != "arith.div" or len(division.operands) != 2:
        return None

    numerator = _multi_input_reduction(context, division.operands[0])

    if numerator is None:
        return None

    product = operations.get(numerator)

    if product is None or product.opcode != "arith.mul" or product.operands != (x_name, y_name):
        return None

    denominator = operations.get(division.operands[1])

    if denominator is None or denominator.opcode != "arith.maximum" or len(denominator.operands) != 2:
        return None

    epsilon = None
    product_of_norms = None

    for constant_name, candidate in (
        (denominator.operands[0], denominator.operands[1]),
        (denominator.operands[1], denominator.operands[0]),
    ):
        constant = _constant_of(context, constant_name)

        if constant is not None:
            epsilon = constant
            product_of_norms = candidate

            break

    if epsilon is None or product_of_norms is None:
        return None

    norms = operations.get(product_of_norms)

    if norms is None or norms.opcode != "arith.mul" or len(norms.operands) != 2:
        return None

    squares = []

    for norm_name in norms.operands:
        square_root = operations.get(norm_name)

        if square_root is None or square_root.opcode != "math.sqrt" or len(square_root.operands) != 1:
            return None

        total = _multi_input_reduction(context, square_root.operands[0])

        if total is None:
            return None

        square = operations.get(total)

        if square is None or square.opcode != "arith.mul" or square.operands[0] != square.operands[1]:
            return None

        squares.append(square.operands[0])

    if sorted(squares) != sorted((x_name, y_name)) or _graph_size(context) != 11:
        return None

    x_shape = _shape(x_info)
    y_shape = _shape(y_info)
    x_tile = _tile(context, x_name)
    y_tile = _tile(context, y_name)

    if x_tile is None or y_tile is None or len(x_tile) != 2 or len(y_tile) != 2:
        return None

    columns = _static(x_tile[1])

    if columns is not None and (columns <= 0 or columns > MAX_COLS or columns % 8 != 0):
        return None

    output_shape = _shape(output)

    if not output_shape or len(output_shape) != 1:
        return None

    conditions = [f"({x_shape[0]}) > 0", f"({y_shape[0]}) == ({x_shape[0]})"]

    if output_shape[0] != x_shape[0]:
        conditions.append(f"({output_shape[0]}) == ({x_shape[0]})")

    if columns is not None:
        conditions += [f"({x_shape[1]}) == ({columns})", f"({y_shape[1]}) == ({columns})"]
    else:
        conditions += [f"({x_shape[1]}) > 0", f"({x_shape[1]}) % 8 == 0", f"({x_shape[1]}) <= {MAX_COLS}"]

    target = f"({columns})" if columns is not None else f"({x_shape[1]})"

    for info in (x_info, y_info):
        strides = _strides(info)

        if len(strides) != 2 or _literal_not_one(strides[-1]):
            return None

        if _static(strides[-1]) is None:
            conditions.append(f"({strides[-1]}) == 1")

        if _static(strides[0]) is None:
            conditions.append(f"({strides[0]}) == {target}")

    output_strides = _strides(output)

    if not output_strides or _literal_not_one(output_strides[0]):
        return None

    if _static(output_strides[0]) is None:
        conditions.append(f"({output_strides[0]}) == 1")

    return {
        "name": "row-cosine-similarity",
        "kind": "cosine",
        "operator": "sum",
        "epsilon": epsilon,
        "divisor": None,
        "scale": None,
        "post": None,
        "post_add": None,
        "map": None,
        "input": x_name,
        "other": y_name,
        "output": output_name,
        "rows": x_shape[0],
        "out_rows": output_shape[0],
        "cols": x_shape[1],
        "columns": columns,
        "input_strides": _strides(x_info),
        "output_strides": output_strides,
        "full_row": False,
        "extra_conditions": conditions[2:],
        "condition_prefix": conditions[:2],
    }


_COSINE_TEMPLATE = """
// ---- AscendC 行余弦相似度 recipe（NineToothed 追加）：@NAME@ ----
// nt-row-reduce-recipe: @NAME@
// 每 block 吃整段行：三遍 ReduceSum（x*x、y*y、x*y）后标量收尾。
constexpr int32_t NT_RPI = @ROWS_PER_BATCH@;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
    GM_ADDR @OTHER@,
    GM_ADDR @OUTPUT@,
    int64_t nt_rows@EXTRA_PARAMETERS@
) {
@COLUMNS_DECLARATION@
    if (nt_rows <= 0) { return; }

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) { return; }
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_row_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_other_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_tmp_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_red_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_work_buf;
    LocalTensor<float> nt_rows_t[NT_RPI];
    LocalTensor<float> nt_other_t[NT_RPI];
    LocalTensor<float> nt_tmps_t[NT_RPI];
    LocalTensor<float> nt_reds_t[NT_RPI];

    for (int32_t i = 0; i < NT_RPI; ++i) {
        pipe.InitBuffer(nt_row_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_other_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_tmp_bufs[i], @BUFFER_EXTENT@);
        pipe.InitBuffer(nt_red_bufs[i], 32);
        nt_rows_t[i] = nt_row_bufs[i].Get<float>();
        nt_other_t[i] = nt_other_bufs[i].Get<float>();
        nt_tmps_t[i] = nt_tmp_bufs[i].Get<float>();
        nt_reds_t[i] = nt_red_bufs[i].Get<float>();
    }

    pipe.InitBuffer(nt_work_buf, @BUFFER_EXTENT@);
    LocalTensor<float> nt_work = nt_work_buf.Get<float>();

    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_other_gm;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_rows * NT_COLS);
    nt_other_gm.SetGlobalBuffer((__gm__ float*)@OTHER@, nt_rows * NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*)@OUTPUT@, nt_rows);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RPI) {
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i < nt_end) {
                DataCopy(nt_rows_t[i], nt_in[(row + i) * NT_COLS], NT_COLS);
                DataCopy(nt_other_t[i], nt_other_gm[(row + i) * NT_COLS], NT_COLS);
            }
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            Mul(nt_tmps_t[i], nt_rows_t[i], nt_rows_t[i], NT_COLS);
            ReduceSum(nt_reds_t[i], nt_tmps_t[i], nt_work, NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float xx[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            xx[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            Mul(nt_tmps_t[i], nt_other_t[i], nt_other_t[i], NT_COLS);
            ReduceSum(nt_reds_t[i], nt_tmps_t[i], nt_work, NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float yy[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            yy[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            Mul(nt_tmps_t[i], nt_rows_t[i], nt_other_t[i], NT_COLS);
            ReduceSum(nt_reds_t[i], nt_tmps_t[i], nt_work, NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float xy[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            xy[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            float nt_norm = sqrt(xx[i]) * sqrt(yy[i]);
            nt_norm = nt_norm > @EPSILON@f ? nt_norm : @EPSILON@f;
            nt_out.SetValue(row + i, xy[i] / nt_norm);
        }

        PipeBarrier<PIPE_ALL>();
    }
}
"""


def _render_cosine(recipe, kernel_name):
    kernel = f"{kernel_name}_rowreduce"
    columns_declaration, buffer_extent, extra_parameters, extra_arguments = _columns_wiring(recipe)

    text = _COSINE_TEMPLATE
    text = text.replace("@ROWS_PER_BATCH@", str(ROWS_PER_BATCH))
    text = text.replace("@NAME@", recipe["name"])
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@OTHER@", recipe["other"])
    text = text.replace("@OUTPUT@", recipe["output"])
    text = text.replace("@COLUMNS_DECLARATION@", columns_declaration)
    text = text.replace("@BUFFER_EXTENT@", buffer_extent)
    text = text.replace("@EXTRA_PARAMETERS@", extra_parameters)
    text = text.replace("@EPSILON@", repr(recipe.get("epsilon")))

    recipe["extra_conditions"] = list(recipe["condition_prefix"]) + list(recipe["extra_conditions"])

    return text, _guard_pairwise(recipe, kernel, extra_arguments)


def _dot_operands(context):
    """``mul(a_2d, x_1d)[, add(bias)] → reduce.sum(axis=1)`` → (a, x, bias) 或 ``None``。"""
    if len(context.stores) != 1 or len(context.outputs) != 1:
        return None

    head_name = context.stores[0].operands[0]
    operations = context.operations
    bias_name = None
    total_name = head_name
    addition = operations.get(head_name)

    if addition is not None and addition.opcode == "arith.add" and len(addition.operands) == 2:
        for candidate, inner in (
            (addition.operands[0], addition.operands[1]),
            (addition.operands[1], addition.operands[0]),
        ):
            info = context.tensors.get(candidate)

            if candidate in context.variables and info is not None and info.ndim == 1:
                bias_name = candidate
                total_name = inner

                break

        if bias_name is None:
            return None

    total = operations.get(total_name)

    if total is None or total.opcode != "reduce.sum":
        return None

    if str(total.attrs.get("axis")) != "1" or len(total.operands) != 1:
        return None

    product = operations.get(total.operands[0])

    if product is None or product.opcode != "arith.mul" or len(product.operands) != 2:
        return None

    for matrix, vector in (
        (product.operands[0], product.operands[1]),
        (product.operands[1], product.operands[0]),
    ):
        matrix_info = context.tensors.get(matrix)
        vector_info = context.tensors.get(vector)

        if (
            matrix in context.variables
            and vector in context.variables
            and matrix_info is not None
            and vector_info is not None
            and matrix_info.ndim == 2
            and len(_shape(vector_info)) == 1
        ):
            return matrix, vector, bias_name

    return None


def _detect_dot_row(context):
    """``mv`` / ``addmv``：``sum_j a[i, j] * x[j] (+ bias[i])``，行归约。"""
    if not enabled(SWITCH_DOT, "0"):
        return None

    if len(context.outputs) != 1 or len(context.stores) != 1:
        return None

    operands = _dot_operands(context)

    if operands is None:
        return None

    matrix_name, vector_name, bias_name = operands
    output_name = context.outputs[0]
    matrix = context.tensors.get(matrix_name)
    vector = context.tensors.get(vector_name)
    output = context.tensors.get(output_name)

    if matrix is None or vector is None or output is None:
        return None

    if output.ndim != 1 or _normalize_dtype(output.dtype) != "float32":
        return None

    for info in (matrix, vector):
        if _normalize_dtype(info.dtype) != "float32":
            return None

    if len(vector.source_shape) != 1 or len(matrix.source_shape) != 2:
        return None

    if context.stores[0].operands[1] != output_name:
        return None

    if _graph_size(context) != (3 if bias_name else 2):
        return None

    matrix_tile = _tile(context, matrix_name)

    if matrix_tile is None or len(matrix_tile) != 2:
        return None

    rows, cols = _shape(matrix)
    columns = _static(matrix_tile[1])
    dynamic = columns is None

    if columns is not None:
        if columns <= 0 or columns > MAX_COLS or columns % 8 != 0:
            return None
    elif str(matrix_tile[1]) != cols and len(getattr(context, "outer_axes", ()) or ()) != 1:
        return None

    vector_shape = _shape(vector)
    output_shape = _shape(output)

    if not output_shape or output_shape[0] != rows and _static(output_shape[0]) is not None:
        return None

    conditions = [f"({rows}) > 0"]

    if output_shape[0] != rows:
        conditions.append(f"({output_shape[0]}) == ({rows})")

    if dynamic:
        conditions += [f"({cols}) > 0", f"({cols}) % 8 == 0", f"({cols}) <= {MAX_COLS}"]
        target = f"({cols})"
    else:
        conditions += [
            f"({cols}) == ({columns})",
            f"({columns}) % 8 == 0",
            f"({columns}) <= {MAX_COLS}",
        ]
        target = f"({columns})"

    conditions.append(f"({vector_shape[0]}) == {target}")

    matrix_strides = _strides(matrix)
    vector_strides = _strides(vector)
    output_strides = _strides(output)

    if len(matrix_strides) != 2 or _literal_not_one(matrix_strides[-1]):
        return None

    if _static(matrix_strides[0]) is not None and columns is not None and _static(matrix_strides[0]) != columns:
        return None

    if _static(matrix_strides[-1]) is None:
        conditions.append(f"({matrix_strides[-1]}) == 1")

    if _static(matrix_strides[0]) is None:
        conditions.append(f"({matrix_strides[0]}) == {target}")

    if len(vector_strides) != 1 or _literal_not_one(vector_strides[0]):
        return None

    if _static(vector_strides[0]) is None:
        conditions.append(f"({vector_strides[0]}) == 1")

    if not output_strides or _literal_not_one(output_strides[0]):
        return None

    if _static(output_strides[0]) is None:
        conditions.append(f"({output_strides[0]}) == 1")

    if bias_name is not None:
        bias = context.tensors.get(bias_name)

        if bias is None or bias.ndim != 1 or _normalize_dtype(bias.dtype) != "float32":
            return None

        bias_strides = _strides(bias)
        bias_shape = _shape(bias)

        if len(bias_shape) != 1 or len(bias_strides) != 1 or _literal_not_one(bias_strides[0]):
            return None

        conditions.append(f"({bias_shape[0]}) == ({rows})")

        if _static(bias_strides[0]) is None:
            conditions.append(f"({bias_strides[0]}) == 1")

    return {
        "name": "row-addmv" if bias_name else "row-mv",
        "kind": "dot-row",
        "operator": "sum",
        "scale": None,
        "post": None,
        "post_add": None,
        "map": None,
        "input": matrix_name,
        "vector": vector_name,
        "bias": bias_name,
        "output": output_name,
        "rows": rows,
        "out_rows": output_shape[0],
        "cols": cols,
        "columns": columns,
        "input_strides": matrix_strides,
        "output_strides": output_strides,
        "full_row": False,
        "extra_conditions": conditions,
    }


def _detect_dot_segment(context):
    """``dot`` / ``vdot``：整段向量 ``sum(x * y)``，一段一个 block、一次 ReduceSum。"""
    if not enabled(SWITCH_DOT, "0"):
        return None

    if len(context.outputs) != 1 or len(context.stores) != 1 or len(context.variables) != 2:
        return None

    x_name, y_name = context.variables
    output_name = context.outputs[0]
    x_info = context.tensors.get(x_name)
    y_info = context.tensors.get(y_name)
    output = context.tensors.get(output_name)

    if x_info is None or y_info is None or output is None:
        return None

    if output.ndim != 1 or _normalize_dtype(output.dtype) != "float32":
        return None

    # dot/vdot 的 x/y 在排布里是 (1, N) 视图，但源形状是 1 维 —— 按源形状取整段长度。
    for info in (x_info, y_info):
        if len(_shape(info)) != 1 or _normalize_dtype(info.dtype) != "float32":
            return None

        tile = _tile(context, info.name)

        if tile is None or not tile or str(tile[-1]) not in {_shape(info)[0], f"({_shape(info)[0]})"}:
            return None

    if context.stores[0].operands[1] != output_name:
        return None

    operations = context.operations
    total = operations.get(context.stores[0].operands[0])

    if total is None or total.opcode != "reduce.sum" or str(total.attrs.get("axis")) != "1":
        return None

    if len(total.operands) != 1:
        return None

    product = operations.get(total.operands[0])

    if product is None or product.opcode != "arith.mul" or product.operands != (x_name, y_name):
        return None

    if _graph_size(context) != 2:
        return None

    total_length = _shape(x_info)[0]
    output_shape = _shape(output)

    if not output_shape or len(output_shape) != 1:
        return None

    conditions = [
        f"({total_length}) > 0",
        f"({total_length}) % 8 == 0",
        f"({total_length}) <= {MAX_COLS}",
        f"({_shape(y_info)[0]}) == ({total_length})",
    ]

    if output_shape[0] != "1":
        conditions.append(f"({output_shape[0]}) == 1")

    for info in (x_info, y_info):
        strides = _strides(info)

        if len(strides) != 1 or _literal_not_one(strides[0]):
            return None

        if _static(strides[0]) is None:
            conditions.append(f"({strides[0]}) == 1")

    output_strides = _strides(output)

    if not output_strides or _literal_not_one(output_strides[0]):
        return None

    if _static(output_strides[0]) is None:
        conditions.append(f"({output_strides[0]}) == 1")

    return {
        "name": "row-dot",
        "kind": "dot-segment",
        "operator": "sum",
        "scale": None,
        "post": None,
        "post_add": None,
        "map": None,
        "input": x_name,
        "other": y_name,
        "output": output_name,
        "rows": total_length,
        "out_rows": output_shape[0],
        "cols": total_length,
        "columns": None,
        "input_strides": _strides(x_info),
        "output_strides": output_strides,
        "full_row": False,
        "extra_conditions": conditions,
    }


_DOT_ROW_TEMPLATE = """
// ---- AscendC 行 matvec recipe（NineToothed 追加）：@NAME@ ----
// nt-row-reduce-recipe: @NAME@
// 每 block 吃整段行：向量 x 一次搬进 UB，逐行 Mul 后 ReduceSum，可选 bias[row] 线性收尾。
constexpr int32_t NT_RPI = @ROWS_PER_BATCH@;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
    GM_ADDR @VECTOR@,
@BIAS_PARAM@    GM_ADDR @OUTPUT@,
    int64_t nt_rows,
    int64_t nt_cols
) {
    constexpr int32_t NT_COLS_MAX = @MAX_COLS@;
    const int32_t NT_COLS = (int32_t)nt_cols;
    if (nt_rows <= 0) { return; }

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) { return; }
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_row_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_red_bufs[NT_RPI];
    TBuf<TPosition::VECCALC> nt_work_buf;
    TBuf<TPosition::VECCALC> nt_vec_buf;
    LocalTensor<float> nt_rows_t[NT_RPI];
    LocalTensor<float> nt_reds_t[NT_RPI];

    for (int32_t i = 0; i < NT_RPI; ++i) {
        pipe.InitBuffer(nt_row_bufs[i], NT_COLS_MAX * sizeof(float));
        pipe.InitBuffer(nt_red_bufs[i], 32);
        nt_rows_t[i] = nt_row_bufs[i].Get<float>();
        nt_reds_t[i] = nt_red_bufs[i].Get<float>();
    }

    pipe.InitBuffer(nt_work_buf, NT_COLS_MAX * sizeof(float));
    LocalTensor<float> nt_work = nt_work_buf.Get<float>();
    pipe.InitBuffer(nt_vec_buf, NT_COLS_MAX * sizeof(float));
    LocalTensor<float> nt_vec = nt_vec_buf.Get<float>();

    GlobalTensor<float> nt_in;
    GlobalTensor<float> nt_vec_gm;
    GlobalTensor<float> nt_out;
    nt_in.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_rows * NT_COLS);
    nt_vec_gm.SetGlobalBuffer((__gm__ float*)@VECTOR@, NT_COLS);
    nt_out.SetGlobalBuffer((__gm__ float*)@OUTPUT@, nt_rows);

    DataCopy(nt_vec, nt_vec_gm[0], NT_COLS);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RPI) {
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i < nt_end) { DataCopy(nt_rows_t[i], nt_in[(row + i) * NT_COLS], NT_COLS); }
        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            Mul(nt_rows_t[i], nt_rows_t[i], nt_vec, NT_COLS);
            ReduceSum(nt_reds_t[i], nt_rows_t[i], nt_work, NT_COLS);
        }

        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);

        float values[NT_RPI];

        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            values[i] = *(__ubuf__ float*)nt_reds_t[i].GetPhyAddr();
        }

        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
@BIAS_LINE@
        for (int32_t i = 0; i < NT_RPI; ++i) {
            if (row + i >= nt_end) { break; }
            nt_out.SetValue(row + i, values[i]);
        }

        PipeBarrier<PIPE_ALL>();
    }
}
"""


def _render_dot_row(recipe, kernel_name):
    kernel = f"{kernel_name}_rowreduce"
    bias = recipe.get("bias")
    bias_param = "    GM_ADDR nt_bias,\n" if bias else ""
    bias_line = (
        "        for (int32_t i = 0; i < NT_RPI; ++i) {\n"
        "            if (row + i >= nt_end) { break; }\n"
        "            values[i] = values[i] + nt_scalar_load((__gm__ float*)nt_bias, row + i);\n"
        "        }\n"
        "        PipeBarrier<PIPE_ALL>();\n"
    ) if bias else ""

    text = _DOT_ROW_TEMPLATE
    text = text.replace("@ROWS_PER_BATCH@", str(ROWS_PER_BATCH))
    text = text.replace("@MAX_COLS@", str(MAX_COLS))
    text = text.replace("@NAME@", recipe["name"])
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@VECTOR@", recipe["vector"])
    text = text.replace("@BIAS_PARAM@", bias_param)
    text = text.replace("@OUTPUT@", recipe["output"])
    text = text.replace("@BIAS_LINE@", bias_line)

    condition = " && ".join(recipe["extra_conditions"])
    arguments = (
        f"(GM_ADDR)(uintptr_t){recipe['input']}, (GM_ADDR)(uintptr_t){recipe['vector']}, "
        + (f"(GM_ADDR)(uintptr_t){bias}, " if bias else "")
        + f"(GM_ADDR)(uintptr_t){recipe['output']}, "
        f"(int64_t)({recipe['rows']}), (int64_t)({recipe['cols']})"
    )
    guard = (
        f"if ({condition}) {{\n"
        f"        int32_t nt_blocks = (int32_t)((({recipe['rows']}) + {ROWS_PER_BATCH} - 1) / {ROWS_PER_BATCH});\n"
        f"        if (nt_blocks > {MAX_BLOCKS}) {{ nt_blocks = {MAX_BLOCKS}; }}\n"
        f"        if (nt_blocks <= 0) {{ nt_blocks = 1; }}\n"
        f"        {kernel}_kernel<<<nt_blocks, nullptr, {{stream}}>>>({arguments});\n"
        f"        return 0;\n"
        f"    }}\n"
    )

    return text, guard


_DOT_SEGMENT_TEMPLATE = """
// ---- AscendC 整段点积 recipe（NineToothed 追加）：@NAME@ ----
// nt-row-reduce-recipe: @NAME@
// 一段一个 block：x/y 整段搬进 UB，一次 Mul + ReduceSum，标量写回 out[0]。
constexpr int32_t NT_RPI = 1;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
    GM_ADDR @OTHER@,
    GM_ADDR @OUTPUT@,
    int64_t nt_total
) {
    constexpr int32_t NT_COLS_MAX = @MAX_COLS@;
    const int32_t NT_COLS = (int32_t)nt_total;
    if (nt_total <= 0) { return; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_x_buf;
    TBuf<TPosition::VECCALC> nt_y_buf;
    TBuf<TPosition::VECCALC> nt_red_buf;
    TBuf<TPosition::VECCALC> nt_work_buf;
    LocalTensor<float> nt_x;
    LocalTensor<float> nt_y;
    LocalTensor<float> nt_red;

    pipe.InitBuffer(nt_x_buf, NT_COLS_MAX * sizeof(float));
    pipe.InitBuffer(nt_y_buf, NT_COLS_MAX * sizeof(float));
    pipe.InitBuffer(nt_red_buf, 32);
    pipe.InitBuffer(nt_work_buf, NT_COLS_MAX * sizeof(float));
    nt_x = nt_x_buf.Get<float>();
    nt_y = nt_y_buf.Get<float>();
    nt_red = nt_red_buf.Get<float>();
    LocalTensor<float> nt_work = nt_work_buf.Get<float>();

    GlobalTensor<float> nt_x_gm;
    GlobalTensor<float> nt_y_gm;
    GlobalTensor<float> nt_out;
    nt_x_gm.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_total);
    nt_y_gm.SetGlobalBuffer((__gm__ float*)@OTHER@, nt_total);
    nt_out.SetGlobalBuffer((__gm__ float*)@OUTPUT@, 1);

    DataCopy(nt_x, nt_x_gm[0], NT_COLS);
    DataCopy(nt_y, nt_y_gm[0], NT_COLS);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    Mul(nt_x, nt_x, nt_y, NT_COLS);
    ReduceSum(nt_red, nt_x, nt_work, NT_COLS);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    float value = *(__ubuf__ float*)nt_red.GetPhyAddr();
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    nt_out.SetValue(0, value);
    PipeBarrier<PIPE_ALL>();
}
"""


def _render_dot_segment(recipe, kernel_name):
    kernel = f"{kernel_name}_rowreduce"
    text = _DOT_SEGMENT_TEMPLATE
    text = text.replace("@MAX_COLS@", str(MAX_COLS))
    text = text.replace("@NAME@", recipe["name"])
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@OTHER@", recipe["other"])
    text = text.replace("@OUTPUT@", recipe["output"])

    condition = " && ".join(recipe["extra_conditions"])
    guard = (
        f"if ({condition}) {{\n"
        f"        {kernel}_kernel<<<1, nullptr, {{stream}}>>>("
        f"(GM_ADDR)(uintptr_t){recipe['input']}, (GM_ADDR)(uintptr_t){recipe['other']}, "
        f"(GM_ADDR)(uintptr_t){recipe['output']}, (int64_t)({recipe['rows']}));\n"
        f"        return 0;\n"
        f"    }}\n"
    )

    return text, guard


#: 形态表：``(开关, 默认值, detect, render)``。旧形态（默认开）排第一，新形态默认关；
#: 任一形态命中即插入并返回，未命中继续尝试下一个。
_FORMS = (
    (SWITCH, "1", detect, _render),
    (SWITCH_BOOL, "0", _detect_boolean, _render),
    (SWITCH_SIGMOID, "0", _detect_sigmoid, _render),
    (SWITCH_LOGSUMEXP, "0", _detect_logsumexp, _render_logsumexp),
    (SWITCH_EXTRA, "0", _detect_l2_norm_eps, _render),
    (SWITCH_EXTRA, "0", _detect_vector_norm, _render),
    (SWITCH_EXTRA, "0", _detect_meta_row, _render),
    (SWITCH_TWOPASS, "0", _detect_moment, _render_two_reduce),
    (SWITCH_TWOPASS, "0", _detect_l1_l2, _render_two_reduce),
    (SWITCH_OUTROW, "0", _detect_outrow, _render_outrow),
    (SWITCH_OUTROW, "0", _detect_outrow_max, _render_outrow_max),
    (SWITCH_OUTROW, "0", _detect_safe_softmax, _render_outrow_max),
    (SWITCH_OUTROW, "0", _detect_softmax_entropy, _render_softmax_entropy),
    (SWITCH_MULTI, "0", _detect_pairwise, _render_pairwise),
    (SWITCH_MULTI, "0", _detect_cosine, _render_cosine),
    (SWITCH_DOT, "0", _detect_dot_row, _render_dot_row),
    (SWITCH_DOT, "0", _detect_dot_segment, _render_dot_segment),
)
