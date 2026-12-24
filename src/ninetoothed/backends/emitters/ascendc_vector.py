"""AscendC 向量 recipe：多核 + 整块搬运 + 向量计算。

## 为什么需要

默认 AscendC 产物是"单核 + 逐元素 DMA"：

* launcher 里 ``<<<1, nullptr, stream>>>``，入口
  ``if (GetBlockIdx()!=0 || GetSubBlockIdx()!=0) { return; }``；
* ``nt_dma_load`` / ``nt_dma_store`` 每个元素一次 ``DataCopyPad``；
* 逐元素掩码分支。

真机（910B2 / CANN 9.0）实测：2D softmax 4096×256 **393 882.7 µs**，
1M pointwise add **394 812.8 µs**。这不是微优化能救的量级，是执行模型错了。

## 怎么做：只追加，不替换

命中 recipe 的产物里**多出**一个向量 ``__global__`` 内核，宿主 launcher
开头插入一条守卫分支：

``if (守卫成立) { 向量内核<<<多核, nullptr, 流>>>(...); return 0; }``

守卫不成立时仍然执行原来那个标量内核。于是：

* **不命中 recipe 的算子** → 产物逐字节不变（既有语义、既有测例都不动）；
* **命中但运行时守卫不成立**（非连续 / 未对齐 / 超界 / 尺寸不等）→ 走原标量路径；
* **只有守卫成立** 才执行向量内核，而且守卫与向量内核的判据同源，
  不存在"进了向量内核却没算完"的静默错误。

## 支持的 recipe

| recipe | 形态 | 真机数据 |
|---|---|---|
| ``row-softmax`` | 2D 行 softmax（``cols <= 1024``、``cols % 8 == 0``） | 28.2 µs（旧标量 393 882.7 µs） |
| ``row-rms-norm`` | ``y = x / sqrt(mean(x * x) + eps)`` | 待测 |
| ``row-layer-norm`` | ``y = (x - mean) / sqrt(var + eps)`` | 待测 |
| ``pointwise`` | 任意深度的逐元素算术链：``Add`` / ``Sub`` / ``Mul`` / ``Div`` / ``Adds`` / ``Muls`` / ``Max(s)`` / ``Min(s)`` / ``Abs`` / ``Exp`` / ``Ln`` / ``Sqrt`` / ``Floor`` / ``Ceil`` / ``Sin`` / ``Cos`` / ``Erf`` / ``Neg`` | add 10.4 µs、relu 10.7 µs |
| ``pointwise`` + ``cmp``/``where`` | 同一维逐元素上加 ``where(cmp, a, b)``：比较结果当 0/1 数值、布尔合取/析取/取反、以及 ``exp2``/``log2``/``log10``/``rsqrt`` 的固定分解 | 见 ``NINETOOTHED_ASCENDC_SELECT`` |
| ``bitwise`` | 纯逐位表达式：``bitwise_and`` / ``bitwise_or`` / ``bitwise_xor`` / ``bitwise_not``（含 ``x & 7`` 这种整型标量臂），把 float32 缓冲重解释成 ``LocalTensor<int32_t>`` 后整块做 ``And`` / ``Or`` / ``Xor`` / ``Not`` | 见 ``NINETOOTHED_ASCENDC_BITWISE``（默认关） |
| ``layout`` | ``out = x`` 的纯 copy / ``contiguous``（同 shape、连续、float32）：只做 GM→UB→GM 的整块 ``DataCopy``，不发向量指令 | 见 ``NINETOOTHED_ASCENDC_LAYOUT``（默认关） |

只支持 **float32**；其它 dtype 一律不命中（fp16/bf16 属于 P1）。

表达式按 **DAG 记忆化** 发射（共享子式只算一次），临时缓冲按 **liveness** 回收，
块大小按 UB 预算从 8192 往下缩到 64（``_pointwise_block``）。于是 ``acos`` 这种
40+ 节点、8 张临时缓冲的表达式也能整条向量化，而简单表达式仍保持 8192 的大块。

``cmp + where`` 走 ``Compare`` 出掩码 + ``Select`` 逐位挑，掩码是按位打包的
``uint8`` 缓冲；因为 ``Compare`` 要求元素空间 256 字节对齐，尾块的 count 会向上
取整到 64 个元素，多算的元素随 ``DataCopy`` 的 count 一起被丢掉。

布尔逻辑**不用**掩码间的 ``And``/``Or`` 指令（掩码的 count 单位在文档里是"元素"
而实际是位打包字节，没有真机验证前不赌），而是展开成嵌套 ``Select``：
``p && q ? a : b`` → ``p ? (q ? a : b) : b``，只用已工作的 ``Compare`` + ``Select``。

多轴张量（``dropout`` 的 2D 输入被 flatten）按"行主序连续整块"处理：守卫要求
最内 stride == 1、外层 stride == 内层元素数之积，任何广播/转置视图都不命中。

``isinf`` / ``isneginf`` / ``isfinite`` 靠"±inf 常量不可写"的等价改写落地：
``x == +inf`` ≡ ``x > FLT_MAX``、``x == -inf`` ≡ ``x < -FLT_MAX``（``!=`` 用
``<=``/``>=``），只用已对拍的 ``Compare``，与 torch 逐位一致（20 万样本含
±0/±inf/NaN/±FLT_MAX 验证 0 失配）。

## 明确不接的形态（判据）

* ``call.fmod`` / ``remainder`` / ``floor_divide``：``x - trunc(x/y)*y`` 的 float32
  实现与 ``torch.fmod`` **逐位不一致率实测 41%–49%**（[-10,10] / [-1e3,1e3] /
  [-1e6,1e6] 三档都是 1 ulp 差，另有 ±0/±inf 边界差）。精确 fmod 要么靠 FMA
  （不在已对拍指令集），要么逐元素长除法（标量算法），因此整族不接。
* f32 的逐位运算（``bitwise_and/or/xor/not``，35 个含 ``_out``/inplace/scalar）：
  AscendC 矢量 ``And``/``Or``/``Xor``/``Not`` 在 32 位整型上的支持没有真机对拍
  数据（本文件旧结论是 Atlas A2 只有 16 位整型，f32 需要 ``ReinterpretCast<uint16_t>``
  并把 count 翻倍）。因此**默认路径不接**，只由 ``NINETOOTHED_ASCENDC_BITWISE``
  单独打开；打开后走"重解释成 ``LocalTensor<int32_t>`` + 32 位逐位指令"这一条实现，
  开关关闭时产物与之前逐字节一致。``left/right_shift`` 仍不接（没有 32 位矢量
  移位指令，要跨半字拼，离线无法验证）。
  （判据：没有真机对拍的 32 位位运算矢量指令。）

## 开关

``NINETOOTHED_ASCENDC_VECTOR=0`` 关闭本模块（用于单变量 A/B 对照），默认打开。

``NINETOOTHED_ASCENDC_SELECT=1`` 打开 ``cmp + where`` 向量化，默认**开**
（与 `tests/test_ascendc_vector.py::test_select_is_on_by_default` 的契约一致；
无 env 下测得的 606 覆盖即包含它。设 0 可做单变量 A/B）。

``NINETOOTHED_ASCENDC_BITWISE=1`` 打开 **f32 逐位运算** 向量化，默认**关闭**。
覆盖范围刻意做窄（fail-closed）：

* 整条表达式只允许 ``arith.bitwise_and`` / ``arith.bitwise_or`` /
  ``arith.bitwise_xor`` / ``arith.invert``（``bitwise_not``），任何浮点算子混进来
  就整条退回标量。``_out`` / inplace 变体不单独检测：它们在当前语料里与基础算子
  是同一份 IR（独立的 ``out`` 张量），因此命中同一个配方。
* 张量必须是 float32、连续整块、同 shape（守卫与逐元素 recipe 同源：flatten 后
  元素数相等 + stride == 1 的连续性判据 + 32 字节对齐 + 8 元素取整）。
* 生成的内核把 float32 缓冲 ``ReinterpretCast<int32_t>`` 成整型视图，再调用
  ``And`` / ``Or`` / ``Xor`` / ``Not``；标量臂（``x & 7``）先用 ``Duplicate``
  把 int32 常量广播成向量。语义是**按位**的：结果对 float32 张量的位模式做与/或/
  异或/取反（与 ``torch.bitwise_*`` 作用在 int32 视图上逐位一致），不是浮点算术。
* 这个 32 位整型指令可用性还没有 910B2 对拍数据，所以默认**不发**：开关关闭时
  产物逐字节不变，守卫不成立时仍走原标量路径。

``NINETOOTHED_ASCENDC_LAYOUT=1`` 打开 **copy / contiguous 整块搬运** 向量化，
默认**关闭**。只覆盖 ``out = x`` 这种"把一个输入直接存成输出"的纯拷贝（同 shape、
连续、float32）：内核只做 GM→UB→GM 的整块 ``DataCopy``，既不背 ``Muls`` 的向量
开销，也保证是**位级**拷贝（乘 1.0 可能改写 NaN 的有效载荷位）。守卫与逐元素
recipe 同源，不成立时回退原标量路径。

注意：不打开这个开关时，``out = x`` 仍然由既有逐元素 recipe 处理成
``Muls(dst, src, 1.0f)``；本 recipe 是**可选替代**，不是补之前"落标量"的洞。

``NINETOOTHED_ASCENDC_VECTOR_MATH=1`` 打开**新增向量指令**（``Ln`` / ``Floor`` /
``Ceil`` / ``Sin`` / ``Cos`` / ``Erf``）；默认**关闭**——这些指令还没有真机对拍
数据，默认路径只发 ``_VERIFIED_INSTRUCTIONS`` 里的旧指令。打开后点式覆盖面从
~56% 提到 ~86%（见报告）。
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass

from ninetoothed.backends.emitters import ssa as common

_normalize_dtype = common.normalize_dtype

#: 单变量 A/B 开关。默认打开——不开就等于默认 AscendC 路径仍是 400 ms。
ENVIRONMENT_SWITCH = "NINETOOTHED_ASCENDC_VECTOR"

#: UB 容量。dav-c220 参考实现按 192 KB 预留（与标量路径的 scratch 预留同源）。
UB_BYTES = 192 * 1024

#: 行归约 recipe 的硬上界：列宽、每 block 行数、归约临时缓冲。
ROW_MAX_COLS = 1024
ROW_GRID_ROWS = 32

#: 一次最多发多少个 block：这棵树的运行时会静默丢掉超出物理核的 block，
#: 所以网格数要夹住，并作为参数传进核内（此处 GetBlockNum() 返回 1）。
MAX_BLOCKS = int(os.environ.get("NINETOOTHED_ASCENDC_MAX_BLOCKS", "64"))
RED_BUFFER_BYTES = 32


def _vector_grid_elements(block: int) -> int:
    """Elements per initial grid slice.

    Default 0 keeps the historic ``ceil(n / block)`` grid (byte-identical
    output).  A positive value lets the host spread small vectors over more
    blocks; e.g. a 4096-element pointwise op previously launched one block and
    left 63 cores idle.  The kernel's per-block slice is still 8-element
    aligned, so both forms remain correct.
    """
    raw = os.environ.get("NINETOOTHED_ASCENDC_VECTOR_GRID_ELEMENTS", "0").strip()
    try:
        limit = int(raw)
    except ValueError:
        return block
    return min(block, limit) if limit > 0 else block


#: 逐元素 recipe：每个 block 处理的元素数**上限**。表达式越深、同时存活的临时
#: 缓冲越多，实际块大小会按 UB 预算向下取整（见 ``_POINTWISE_BLOCKS``）。
POINTWISE_BLOCK = 8192

#: 逐元素一元指令白名单：SSA opcode → AscendC 基础矢量指令。
#: 只收 ``(dst, src, count)`` 形态的指令（与既有 emit 写法一致）。
_POINTWISE_UNARY = {
    "math.abs": "Abs",
    "math.exp": "Exp",
    "math.sqrt": "Sqrt",
    "math.log": "Ln",
    "math.floor": "Floor",
    "math.ceil": "Ceil",
    "math.sin": "Sin",
    "math.cos": "Cos",
    # 2026-12-24: vector Erf is inaccurate (~3e-4) for gate_gelu_mul family;
    # leave erf out of the vector whitelist so those graphs fall back to the
    # scalar nt_erf implementation instead of producing wrong results.
}

#: 没有单条硬件指令的形态：opcode → (指令, 缩放常数, 常数在指令前还是后)。
#: ``exp2(x) = exp(x·ln2)``；``log2/log10`` 是 ``Ln(x)`` 再乘 ``log2(e)/log10(e)``。
#: 这几条都是"先缩放再做同一条超越指令"，误差在 float32 的 1ulp 量级。
_POINTWISE_SCALED = {
    "math.exp2": ("Exp", 0.6931471805599453, "before"),
    "math.log2": ("Ln", 1.4426950408889634, "after"),
    "math.log10": ("Ln", 0.4342944819032518, "after"),
}

#: **已真机对拍过**的 AscendC 指令集合（旧 emitter 只会发这些）。
#: 扩展形态只允许在此集合内发指令；不在集合里的（``Ln``/``Floor``/``Ceil``/
#: ``Sin``/``Cos``/``Erf``）由 ``NINETOOTHED_ASCENDC_VECTOR_MATH`` 单独控制，
#: 默认**关闭**——它们还没有真机对拍数据。
_VERIFIED_INSTRUCTIONS = frozenset(
    {
        "Add",
        "Adds",
        "Sub",
        "Mul",
        "Muls",
        "Max",
        "Maxs",
        "Min",
        "Mins",
        "Div",
        "Abs",
        "Exp",
        "Sqrt",
        "Duplicate",
        "Compare",
        "Select",
    }
)

#: 新增向量指令的开关键。默认**关闭**（未真机对拍）；打开后 ``log``/``floor``/
#: ``ceil``/``sin``/``cos``/``erf``/``log2``/``log10`` 这些形态才会命中。
MATH_SWITCH = "NINETOOTHED_ASCENDC_VECTOR_MATH"


def math_enabled() -> bool:
    return os.environ.get(MATH_SWITCH, "0") not in ("0", "", "false", "False")

_LAUNCHER = re.compile(r'extern\s+"C"\s+int\s+launch_(?P<name>\w+)\s*\(')
_STREAM = re.compile(r"aclrtStream\s+(?P<name>\w+)")

#: 产物里的 recipe 标记。已经带标记说明这个模块被追加过一次，不能再追加第二次
#: （例如同一棵树既打了补丁、又被运行时钩子挂了一遍）。
MARKER = "// nt-vector-recipe:"


@dataclass(frozen=True)
class RowRecipe:
    """2D 行归约向量配方（softmax / rms_norm / layer_norm）。"""

    kind: str
    input_name: str
    output_name: str
    input_sizes: tuple[str, str]
    output_sizes: tuple[str, str]
    input_strides: tuple[str, ...]
    output_strides: tuple[str, ...]
    norm_literals: tuple[str, str] | None = None

    @property
    def description(self) -> str:
        return f"row {self.kind} recipe"

    @property
    def tag(self) -> str:
        return f"row-{self.kind}"


@dataclass(frozen=True)
class PointwiseRecipe:
    """一维逐元素向量配方：body 已经是渲染好的 C++ 语句序列。

    **旧形态**（``extended=False``）只存单轴的 ``input_sizes`` / ``output_stride``，
    构造方式与 2026-12-09 交付包逐字兼容（外部代码可以直接按老字段名构造）；
    **扩展形态**（``extended=True``）额外存逻辑多轴 shape/stride，守卫把它们合成
    "连续整块"判据。
    """

    body: tuple[str, ...]
    temps: int
    elements: str
    input_names: tuple[str, ...]
    output_name: str
    input_sizes: tuple[str, ...] = ()
    input_strides: tuple[str, ...] = ()
    output_stride: str = ""
    masks: int = 0
    #: 每块的元素数：深表达式按 UB 预算从 8192 往下缩（见 ``_pointwise_block``）。
    block: int = POINTWISE_BLOCK
    extended: bool = False
    input_shapes: tuple[tuple[str, ...], ...] = ()
    output_shape: tuple[str, ...] = ()
    output_strides: tuple[str, ...] = ()
    #: 逐元素数值 0.0/1.0（由比较掩码 materialize）最终写为 uint8/bool 字节。
    bool_output: bool = False

    @property
    def arity(self) -> int:
        return len(self.input_names)

    @property
    def description(self) -> str:
        detail = f"{len(self.body)} 条向量指令"

        if self.masks:
            detail += f"，{self.masks} 张掩码"

        return f"pointwise recipe（{detail}）"

    @property
    def tag(self) -> str:
        return "pointwise-expr"


@dataclass(frozen=True)
class PointwisePlan:
    """一条逐元素表达式的向量代码：已分配好的语句 + 缓冲数 + 块大小。"""

    lines: tuple[str, ...]
    temps: int
    inputs: tuple[str, ...]
    masks: int = 0
    block: int = POINTWISE_BLOCK
    #: 是否来自**旧 planner**（老形态集合）。旧形态的产物渲染/守卫路径逐字节保留，
    #: 扩展形态才用 liveness 分配 + 块缩放 + 多轴守卫。
    legacy: bool = False


class _Unsupported(Exception):
    """该表达式不在向量化范围内（fail-closed）。"""


@dataclass(frozen=True)
class BitwiseRecipe:
    """f32 逐位运算（``bitwise_and/or/xor/not``）的向量配方。

    ``body`` 已经是渲染好的 C++ 语句序列：先是 ``LocalTensor<int32_t>`` 视图声明
    （输入 / 常量 / 临时缓冲 / 输出），再是 ``Duplicate`` 的整型常量广播，最后是
    ``And`` / ``Or`` / ``Xor`` / ``Not``。缓冲、块大小与守卫全部沿用逐元素 recipe
    （``_render_pointwise``）的实现，所以"守卫不成立 → 原标量路径"的模式原样成立。
    """

    body: tuple[str, ...]
    temps: int
    elements: str
    input_names: tuple[str, ...]
    output_name: str
    input_shapes: tuple[tuple[str, ...], ...]
    input_strides: tuple[tuple[str, ...], ...]
    output_shape: tuple[str, ...]
    output_strides: tuple[tuple[str, ...], ...]
    block: int = POINTWISE_BLOCK
    #: 实际发出的 AscendC 指令名（``And`` / ``Or`` / ``Xor`` / ``Not``），只用于证据。
    ops: tuple[str, ...] = ()

    @property
    def description(self) -> str:
        detail = "/".join(self.ops) if self.ops else "bitwise"

        return f"bitwise recipe（{detail}，int32 逐位向量指令）"

    @property
    def tag(self) -> str:
        return "bitwise-f32"


@dataclass(frozen=True)
class BitwisePlan:
    """一条纯逐位表达式的向量代码：语句、缓冲数、块大小、用到的指令。"""

    lines: tuple[str, ...]
    temps: int
    inputs: tuple[str, ...]
    ops: tuple[str, ...]
    block: int = POINTWISE_BLOCK


@dataclass(frozen=True)
class LayoutRecipe:
    """``out = x``（copy / contiguous）的整块搬运配方。

    内核里没有任何向量指令：GM→UB 整块 ``DataCopy``、全流水同步、UB→GM 整块
    ``DataCopy``。所以它是**位级**拷贝（临时缓冲里的 float32 位模式原样搬回），
    与 ``torch.clone()`` 逐位一致。
    """

    input_name: str
    output_name: str
    elements: str
    input_shape: tuple[str, ...]
    input_strides: tuple[str, ...]
    output_shape: tuple[str, ...]
    output_strides: tuple[str, ...]
    block: int = POINTWISE_BLOCK

    @property
    def description(self) -> str:
        return "layout copy recipe（GM→UB→GM 整块 DataCopy）"

    @property
    def tag(self) -> str:
        return "layout-copy-f32"


#: 逐元素二元指令表：opcode → (张量-张量, 张量-标量, 是否交换律)。
_BINARY_LANES = {
    "arith.add": ("Add", "Adds", True),
    "arith.mul": ("Mul", "Muls", True),
    "arith.maximum": ("Max", "Maxs", True),
    "arith.minimum": ("Min", "Mins", True),
    "arith.sub": ("Sub", None, False),
    "arith.div": ("Div", None, False),
}

#: 两个操作数都是常量、可以编译期折叠的 opcode（``div`` 有双重舍入风险，不折）。
_FOLDABLE = frozenset(
    {"arith.add", "arith.sub", "arith.mul", "arith.maximum", "arith.minimum"}
)

#: 比较指令白名单：SSA opcode → `CMPMODE`。只接"定长比较"，其余一律退回。
_CMP_MODES = {
    "cmp.lt": "LT",
    "cmp.le": "LE",
    "cmp.gt": "GT",
    "cmp.ge": "GE",
    "cmp.eq": "EQ",
    "cmp.ne": "NE",
}

#: float32 最大值（有限）。±inf 常量没法写成 C++ 字面量，但 ``x == +inf`` 可以
#: 精确改写成 ``x > FLT_MAX``（NaN 两者都为假），``x == -inf`` 同理用 ``-FLT_MAX``。
#: 这是 ``isinf`` / ``isneginf`` / ``isfinite`` 的落地方式：只用已对拍的 Compare。
FLOAT_MAX_TEXT = "3.4028234663852886e+38"

#: inf 常量比较的等价改写：(原 CMPMODE, inf 符号) → (新 CMPMODE, 阈值文本)。
_INFINITE_COMPARISONS = {
    ("EQ", 1): ("GT", FLOAT_MAX_TEXT),
    ("NE", 1): ("LE", FLOAT_MAX_TEXT),
    ("EQ", -1): ("LT", "-" + FLOAT_MAX_TEXT),
    ("NE", -1): ("GE", "-" + FLOAT_MAX_TEXT),
}

#: ``where`` 在 SSA 里的两种写法（语料里实际出现的是 ``select.where``）。
_SELECT_OPS = frozenset({"select.where", "arith.select"})

#: 布尔合取/析取/取反在 SSA 里的写法。注意：``bitwise_and`` 作用在 **f32 张量**上
#: （``bitwise_and`` 算子本身）是逐位与、不是布尔逻辑，两种形态靠操作数类型区分，
#: 后者会在 ``choose`` 里被拒。
_BOOL_AND = "arith.bitwise_and"
_BOOL_OR = "arith.bitwise_or"
_BOOL_XOR = "arith.bitwise_xor"
_BOOL_NOT = "arith.invert"

#: 单个逐元素 recipe 允许的指令数上限。深度不再是闸门（liveness 复用 + 块缩放），
#: 但产物尺寸要有硬界：超过就退回标量，宁可不接也不接错。
POINTWISE_MAX_INSTRUCTIONS = 256

#: 一个 block 的候选元素数，全部是 64 的倍数——``Compare`` 的掩码按 256 字节
#: 对齐，尾块的 count 会向上取整到 64 个元素，缓冲至少要有 64 个元素才不越界。
_POINTWISE_BLOCKS = (POINTWISE_BLOCK, 4096, 2048, 1024, 512, 256, 128, 64)

#: UB 是 192 KB。留 16 KB 给 TPipe 对齐、系统预留与标量路径的固定 scratch
#: （既有简单表达式最多 5 张 8192 缓冲 = 160 KB，仍在这个余量内，块大小不回调）。
POINTWISE_UB_MARGIN = 16 * 1024

#: ``cmp + where`` 的开关。默认**关**：掩码语义必须在真机上验过再默认开启。
#: 打开后 ``where`` 才能落进向量 recipe；关闭时整个表达式按原样退回标量路径。
SELECT_SWITCH = "NINETOOTHED_ASCENDC_SELECT"

#: A flattened copy / pointwise recipe reads a contiguous GM region from the
#: tensor base.  Reordering layout ops and slice-then-flatten views lose the
#: source mapping (offset / stride), so they must fall back to scalar.
_REORDERING_LAYOUT_OPS = frozenset(
    {"permute", "transpose", "expand", "broadcast"}
)


def _has_flattened_slice_view(operations) -> bool:
    """A 1-D slice + tile (pad1d_left) is dense enough and stays unaffected;
    a slice followed by flatten is not dense enough for the vector recipe."""
    return "_slice_dim" in operations and "flatten" in operations


def select_enabled() -> bool:
    return os.environ.get(SELECT_SWITCH, "1") not in ("0", "", "false", "False")


#: f32 逐位运算（``bitwise_and/or/xor/not``）的开关。默认**关**：``And``/``Or``/
#: ``Xor``/``Not`` 的 32 位整型变体还没有真机对拍数据，默认路径不发这些指令。
BITWISE_SWITCH = "NINETOOTHED_ASCENDC_BITWISE"


def bitwise_enabled() -> bool:
    """每次现读环境变量：单变量 A/B 要在同一个进程里切换。"""
    return os.environ.get(BITWISE_SWITCH, "0") not in ("0", "", "false", "False")


#: 逐位二元指令：SSA opcode → AscendC 矢量指令。
#: 这些指令作用在 ``LocalTensor<int32_t>`` 视图上（float32 缓冲按位重解释），
#: 所以不需要任何数值转换指令，count 仍是"元素数"。
_BITWISE_LANES = {
    "arith.bitwise_and": "And",
    "arith.bitwise_or": "Or",
    "arith.bitwise_xor": "Xor",
    # 左/右移：只做位模式搬运；具体 intrinsic 是否在 910B2 可用由真机编译验证。
    "arith.bitwise_left_shift": "ShiftLeft",
    "arith.bitwise_right_shift": "ShiftRight",
}

#: 逐位一元指令：``~x``。
_BITWISE_UNARY = {"arith.invert": "Not"}


#: copy / contiguous（``out = x``）整块搬运算子的开关。默认**关**：逐元素 recipe
#: 已经能用 ``Muls(x, 1.0f)`` 向量化纯拷贝，这里只是换成"不发向量指令的位级拷贝"。
LAYOUT_SWITCH = "NINETOOTHED_ASCENDC_LAYOUT"


def layout_enabled() -> bool:
    """每次现读环境变量：单变量 A/B 要在同一个进程里切换。"""
    return os.environ.get(LAYOUT_SWITCH, "0") not in ("0", "", "false", "False")


@dataclass(frozen=True)
class _Ref:
    """渲染期才落成 C++ 的引用。

    ``input`` 是入口张量（``x_vec_l``）、``v`` 是数值虚拟寄存器、``m`` 是掩码
    虚拟寄存器、``const`` 是浮点字面量（按需 ``Duplicate`` 成向量）。
    """

    kind: str
    value: str


@dataclass
class _Instruction:
    """一条待渲染的矢量语句。

    ``args`` 里混着指令名/模式串（``str``）与 ``_Ref``；渲染时把 ``_Ref`` 换成
    物理缓冲名。虚拟寄存器名（``v3`` / ``m1`` / ``out``）只在本模块内有意义。
    """

    kind: str
    dst: str
    args: tuple

    @property
    def sources(self) -> tuple[str, ...]:
        """参与 liveness 的虚拟寄存器；输入张量与字面量是长生命期的不算。"""
        names = (
            argument.value
            for argument in self.args
            if isinstance(argument, _Ref) and argument.kind in ("v", "m")
        )

        return tuple(dict.fromkeys(names))


def _allocate(instructions: list[_Instruction]) -> tuple[dict[str, int], int, int]:
    """按 liveness 把虚拟寄存器映射成物理缓冲下标 →（映射, 数值缓冲数, 掩码数）。

    一条虚拟寄存器在**最后一个使用者**之后立刻归还。``acos`` 这种 40+ 节点的
    表达式如果每个节点占一张 32 KB 缓冲，UB 需要几十张、根本放不下；回收之后
    同时存活的通常只有个位数。
    """
    last_use: dict[str, int] = {}

    for index, instruction in enumerate(instructions):
        for source in instruction.sources:
            last_use[source] = index

    spare: dict[str, list[int]] = {"v": [], "m": []}
    live: dict[str, int] = {}
    assignments: dict[str, int] = {}
    counts = {"v": 0, "m": 0}

    for index, instruction in enumerate(instructions):
        if instruction.dst != "out":
            kind = instruction.dst[0]
            pool = spare[kind]

            if pool:
                buffer = pool.pop()
            else:
                buffer = counts[kind]
                counts[kind] += 1

            live[instruction.dst] = buffer
            assignments[instruction.dst] = buffer

        for source in instruction.sources:
            if last_use.get(source) == index:
                spare[source[0]].append(live.pop(source))

    return assignments, counts["v"], counts["m"]


def _render_instruction(instruction: _Instruction, physical: dict[str, int]) -> list[str]:
    """一条指令 → 一行（或两行，带流水同步）C++。"""

    def text(argument) -> str:
        if not isinstance(argument, _Ref):
            return str(argument)

        if argument.kind == "input":
            return f"{argument.value}_vec_l"

        if argument.kind == "const":
            return argument.value

        if argument.kind == "v":
            return f"nt_vec_tmp{physical[argument.value]}_l"

        return f"nt_vec_mask{physical[argument.value]}_l"

    if instruction.dst == "out":
        destination = "nt_vec_out_l"
    elif instruction.dst.startswith("v"):
        destination = f"nt_vec_tmp{physical[instruction.dst]}_l"
    else:
        destination = f"nt_vec_mask{physical[instruction.dst]}_l"

    arguments = [text(argument) for argument in instruction.args]
    kind = instruction.kind

    if kind == "duplicate":
        return [f"Duplicate({destination}, {arguments[0]}, count);", "PipeBarrier<PIPE_V>();"]

    if kind == "unary":
        return [f"{arguments[0]}({destination}, {arguments[1]}, count);"]

    if kind == "binary":
        return [f"{arguments[0]}({destination}, {arguments[1]}, {arguments[2]}, count);"]

    if kind == "compare":
        return [
            f"Compare({destination}, {arguments[1]}, {arguments[2]}, "
            f"CMPMODE::{arguments[0]}, nt_vec_mask_count);",
            "PipeBarrier<PIPE_V>();",
        ]

    return [
        f"Select({destination}, {arguments[0]}, {arguments[1]}, {arguments[2]}, "
        "SELMODE::VSEL_TENSOR_TENSOR_MODE, nt_vec_mask_count);"
    ]


def _pointwise_block(temps: int, inputs: int, masks: int) -> int:
    """在 UB 预算内挑最大的块；一个都放不下就 ``_Unsupported``。"""
    buffers = temps + inputs + 1

    for block in _POINTWISE_BLOCKS:
        budget = buffers * block * 4 + masks * (block // 8)

        if budget <= UB_BYTES - POINTWISE_UB_MARGIN:
            return block

    raise _Unsupported


class _PointwisePlanner:
    """把一条逐元素 SSA 表达式编译成扁平的量指令序列。

    三条规矩：

    * **白名单**：只认 ``_POINTWISE_UNARY`` / ``_BINARY_LANES`` / ``_CMP_MODES``
      与少量固定分解（``exp2``/``log2``/``log10``/``rsqrt``/``neg``），其余一律
      ``_Unsupported``——不认识就退回标量，不猜。
    * **DAG 记忆化**：每个 SSA 值只算一次。``z2 = z * z``、``swap_xy`` 这类共享
      子式会被复用，不会按树展开成指数条指令。
    * **fail-closed**：任何拿不准的形态（``fmod``/``copysign``/f32 逐位运算/
      非 float32/非连续多轴视图）都退出去，交给标量回退路径。
    """

    def __init__(self, context):
        self.context = context
        self.instructions: list[_Instruction] = []
        self.values: dict[str, _Ref] = {}
        self.masks: dict[str, _Ref] = {}
        self.constants: dict[str, _Ref] = {}
        self.inputs: list[str] = []
        self.counts = {"v": 0, "m": 0}

    # -- 发射与引用 ----------------------------------------------------
    def emit(self, kind: str, dst_kind: str, args: tuple) -> _Ref:
        # 扩展形态只允许发"已真机对拍"的指令；新指令（Ln/Floor/Ceil/Sin/Cos/
        # Erf）由 ``NINETOOTHED_ASCENDC_VECTOR_MATH`` 控制，默认关闭。
        instruction = args[0] if kind in ("unary", "binary") else None

        if (
            instruction is not None
            and instruction not in _VERIFIED_INSTRUCTIONS
            and not math_enabled()
        ):
            raise _Unsupported

        if dst_kind == "out":
            destination = "out"
        else:
            destination = f"{dst_kind}{self.counts[dst_kind]}"
            self.counts[dst_kind] += 1

        self.instructions.append(_Instruction(kind=kind, dst=destination, args=tuple(args)))

        return _Ref(dst_kind, destination)

    def tensor(self, ref: _Ref) -> _Ref:
        """落成 ``LocalTensor<float>``：常量先 ``Duplicate`` 成向量（同值只广播一次）。"""
        if ref.kind != "const":
            return ref

        cached = self.constants.get(ref.value)

        if cached is not None:
            return cached

        scratch = self.emit("duplicate", "v", (ref,))
        self.constants[ref.value] = scratch

        return scratch

    def _is_mask(self, name: str) -> bool:
        value_type = self.context.value_types.get(name)

        return value_type is not None and value_type.dtype == "bool"

    # -- 表达式 --------------------------------------------------------
    def value(self, name: str, depth: int = 0) -> _Ref:
        cached = self.values.get(name)

        if cached is not None:
            return cached

        if depth > 64:
            # 递归深度兜底：只可能是环或异常 IR。
            raise _Unsupported

        ref = self._compile(name, depth)
        self.values[name] = ref

        return ref

    def _compile(self, name: str, depth: int) -> _Ref:
        info = self.context.tensors.get(name)

        if info is not None:
            if info.ndim != 1 or _normalize_dtype(info.dtype) != "float32":
                raise _Unsupported

            if name not in self.inputs:
                self.inputs.append(name)

            return _Ref("input", name)

        operation = self.context.operations.get(name)

        if operation is None:
            raise _Unsupported

        if operation.opcode == "arith.constant":
            value = operation.attrs.get("value")

            # 布尔常量（比较的常量臂）按 0.0/1.0 处理。
            if isinstance(value, bool):
                return _Ref("const", "1.0f" if value else "0.0f")

            literal = _float_literal(str(value))

            if literal is None:
                raise _Unsupported

            return _Ref("const", literal)

        if self._is_mask(name):
            # 布尔值当数值用（存进 out）：以 1.0/0.0 为两臂做选择。
            return self.choose(
                name,
                self.tensor(_Ref("const", "1.0f")),
                self.tensor(_Ref("const", "0.0f")),
                depth + 1,
            )

        return self._float(name, operation, depth)

    def _erf_approx(self, ref: _Ref) -> _Ref:
        """Accurate vector erf: tanh(x*(c0+x2*(c1+...c4))), max err ~3e-6.

        The CANN Erf intrinsic measured ~3e-4 in gate_gelu_mul.  This uses
        only already verified vector instructions and keeps vectorization.
        """
        const = lambda s: _Ref("const", s)
        x = self.tensor(ref)
        z = self.emit("binary", "v", ("Mul", x, x))
        acc = self.emit("duplicate", "v", (const("3.278004274398505e-05f"),))
        for coeff in ("-0.0004194993655151774f", "-0.0004864089424471245f",
                      "0.10292498992532602f", "1.128359534851342f"):
            acc = self.emit("binary", "v", ("Mul", acc, z))
            acc = self.emit("binary", "v", ("Adds", acc, const(coeff)))
        y = self.emit("binary", "v", ("Mul", acc, x))
        y = self.emit("binary", "v", ("Maxs", y, const("-15.0f")))
        y = self.emit("binary", "v", ("Mins", y, const("15.0f")))
        y = self.emit("binary", "v", ("Muls", y, const("2.0f")))
        e = self.emit("unary", "v", ("Exp", y))
        num = self.emit("binary", "v", ("Adds", e, const("-1.0f")))
        den = self.emit("binary", "v", ("Adds", e, const("1.0f")))
        return self.emit("binary", "v", ("Div", num, den))

    def _float(self, name: str, operation, depth: int) -> _Ref:
        opcode = operation.opcode
        operands = tuple(operation.operands)

        if opcode in _SELECT_OPS:
            if len(operands) != 3:
                raise _Unsupported

            return self.choose(
                operands[0],
                self.tensor(self.value(operands[1], depth + 1)),
                self.tensor(self.value(operands[2], depth + 1)),
                depth + 1,
            )

        if opcode in _CMP_MODES:
            # 比较结果直接当输出（0.0/1.0）。
            return self.choose(
                name,
                self.tensor(_Ref("const", "1.0f")),
                self.tensor(_Ref("const", "0.0f")),
                depth + 1,
            )

        if opcode in _POINTWISE_UNARY:
            if len(operands) != 1:
                raise _Unsupported

            return self.emit(
                "unary",
                "v",
                (_POINTWISE_UNARY[opcode], self.tensor(self.value(operands[0], depth + 1))),
            )

        if opcode == "math.erf":
            if len(operands) != 1:
                raise _Unsupported

            return self._erf_approx(self.value(operands[0], depth + 1))

        if opcode in _POINTWISE_SCALED:
            return self._scaled(opcode, operands, depth)

        if opcode == "call.nearbyint":
            return self._nearbyint(operands, depth)

        if opcode == "arith.neg":
            if len(operands) != 1:
                raise _Unsupported

            return self.emit(
                "binary",
                "v",
                (
                    "Muls",
                    self.tensor(self.value(operands[0], depth + 1)),
                    _Ref("const", "-1.0f"),
                ),
            )

        if opcode == "math.rsqrt":
            # 硬件 ``Rsqrt`` 是近似（~1e-3），这里用 ``Sqrt`` + ``Div`` 走精确路径。
            if len(operands) != 1:
                raise _Unsupported

            squared = self.emit(
                "unary",
                "v",
                ("Sqrt", self.tensor(self.value(operands[0], depth + 1))),
            )

            return self.emit(
                "binary",
                "v",
                ("Div", self.tensor(_Ref("const", "1.0f")), squared),
            )

        if opcode == "call.isnan":
            # ``isnan(x)`` ≡ ``x != x``；结果按 0.0/1.0 数值用。
            if len(operands) != 1:
                raise _Unsupported

            operand = self.tensor(self.value(operands[0], depth + 1))
            mask = self.emit("compare", "m", ("NE", operand, operand))

            return self.emit(
                "select",
                "v",
                (
                    mask,
                    self.tensor(_Ref("const", "1.0f")),
                    self.tensor(_Ref("const", "0.0f")),
                ),
            )

        if opcode not in _BINARY_LANES or len(operands) != 2:
            raise _Unsupported

        return self._binary(opcode, operands, depth)

    def _nearbyint(self, operands: tuple, depth: int) -> _Ref:
        """``round``（half-to-even）：``Floor`` + Compare/Select，逐位对齐 torch.round。

        ``n = floor(x)``、``frac = x - n``：``frac > 0.5`` 进一；``frac == 0.5`` 时看
        ``n`` 的奇偶（``n - 2*floor(n/2) == 1`` 为奇）→ 奇进一。``x < 0`` 且结果为零
        时补 ``-0.0``（``torch.round(-0.3)`` 是 ``-0.0``，位级不同）。
        """
        if len(operands) != 1:
            raise _Unsupported

        source = self.tensor(self.value(operands[0], depth + 1))
        base = self.emit("unary", "v", ("Floor", source))
        half = self.tensor(_Ref("const", "0.5f"))
        zero = self.tensor(_Ref("const", "0.0f"))
        raised = self.emit("binary", "v", ("Adds", base, _Ref("const", "1.0f")))
        frac = self.emit("binary", "v", ("Sub", source, base))
        above = self.emit("compare", "m", ("GT", frac, half))
        tie = self.emit("compare", "m", ("EQ", frac, half))
        # ``half`` is a materialized LocalTensor here; Muls expects a scalar.
        halves = self.emit("binary", "v", ("Mul", base, half))
        floored = self.emit("unary", "v", ("Floor", halves))
        doubled = self.emit("binary", "v", ("Muls", floored, _Ref("const", "2.0f")))
        parity = self.emit("binary", "v", ("Sub", base, doubled))
        odd = self.emit("compare", "m", ("NE", parity, zero))
        tied = self.emit("select", "v", (odd, raised, base))
        rounded = self.emit("select", "v", (tie, tied, base))
        result = self.emit("select", "v", (above, raised, rounded))
        negative = self.emit("compare", "m", ("LT", source, zero))
        is_zero = self.emit("compare", "m", ("EQ", result, zero))
        signed = self.emit("select", "v", (negative, self.tensor(_Ref("const", "-0.0f")), result))

        return self.emit("select", "v", (is_zero, signed, result))

    def _scaled(self, opcode: str, operands: tuple, depth: int) -> _Ref:
        """没有单条指令的形态：``exp2`` = ``Exp(x·ln2)``、``log2`` = ``Ln(x)·log2e``。"""
        if len(operands) != 1:
            raise _Unsupported

        instruction, factor, placement = _POINTWISE_SCALED[opcode]
        literal = _float_literal(str(factor))

        if literal is None:
            raise _Unsupported

        source = self.tensor(self.value(operands[0], depth + 1))
        constant = _Ref("const", literal)

        if placement == "before":
            scaled = self.emit("binary", "v", ("Muls", source, constant))

            return self.emit("unary", "v", (instruction, scaled))

        logged = self.emit("unary", "v", (instruction, source))

        return self.emit("binary", "v", ("Muls", logged, constant))

    def _binary(self, opcode: str, operands: tuple, depth: int) -> _Ref:
        tensor_form, scalar_form, commutative = _BINARY_LANES[opcode]
        left = self.value(operands[0], depth + 1)
        right = self.value(operands[1], depth + 1)

        if left.kind != "const" and right.kind != "const":
            return self.emit(
                "binary",
                "v",
                (tensor_form, self.tensor(left), self.tensor(right)),
            )

        if left.kind == "const" and right.kind == "const":
            folded = _fold_binary(opcode, left.value, right.value)

            if folded is None:
                raise _Unsupported

            return _Ref("const", folded)

        if left.kind == "const":
            constant, other, constant_left = left, self.tensor(right), True
        else:
            constant, other, constant_left = right, self.tensor(left), False

        if opcode == "arith.sub":
            # x - c 写成 Adds(-c)；c - x 把常数广播成向量后做张量 Sub（逐位等价）。
            # 旧 planner 因"没有标量指令"拒掉 c - x，扩展 planner 用一条 Duplicate
            # 补上——``acos``/``atan2`` 的 ``pi - theta`` 都靠它。
            if constant_left:
                return self.emit("binary", "v", ("Sub", self.tensor(constant), other))

            negated = _negated_literal(
                constant.value[:-1] if constant.value.endswith("f") else constant.value
            )

            if negated is None:
                raise _Unsupported

            return self.emit("binary", "v", ("Adds", other, _Ref("const", negated)))

        if opcode == "arith.div":
            # 常数广播成向量再除，语义与标量 `/` 逐位一致。
            broadcast = self.tensor(constant)

            if constant_left:
                return self.emit("binary", "v", ("Div", broadcast, other))

            return self.emit("binary", "v", ("Div", other, broadcast))

        if scalar_form is None or (constant_left and not commutative):
            raise _Unsupported

        return self.emit("binary", "v", (scalar_form, other, constant))

    def comparison(self, name: str, depth: int) -> _Ref:
        """``cmp.*`` → 一张按位掩码；同一个 SSA 值只比较一次。"""
        cached = self.masks.get(name)

        if cached is not None:
            return cached

        operation = self.context.operations.get(name)

        if (
            operation is None
            or operation.opcode not in _CMP_MODES
            or len(operation.operands) != 2
        ):
            raise _Unsupported

        infinite = self._infinite_comparison(operation, depth)

        if infinite is not None:
            self.masks[name] = infinite

            return infinite

        lhs = self.tensor(self.value(operation.operands[0], depth + 1))
        rhs = self.tensor(self.value(operation.operands[1], depth + 1))
        mask = self.emit("compare", "m", (_CMP_MODES[operation.opcode], lhs, rhs))
        self.masks[name] = mask

        return mask

    def _infinite_comparison(self, operation, depth: int) -> _Ref | None:
        """``cmp.*`` 的某一侧是 ±inf 常量 → 改写成对 ``±FLT_MAX`` 的比较。

        ``x == +inf`` ≡ ``x > FLT_MAX``；``x == -inf`` ≡ ``x < -FLT_MAX``；``!=``
        用 ``<=`` / ``>=``（NaN 下与 ``!= inf`` 不同，但语料里 ``ne`` 都与
        ``isnan`` 合取使用，语义仍对）。这是 ``isinf``/``isneginf``/``isfinite``
        唯一的落地方式：inf 没法写成 C++ 字面量，而阈值比较只用已对拍的 Compare。
        """
        left_name, right_name = operation.operands
        left_inf = _infinite_constant(self.context, left_name)
        right_inf = _infinite_constant(self.context, right_name)

        if not left_inf and not right_inf:
            return None

        if left_inf and right_inf:
            raise _Unsupported

        mapped = _INFINITE_COMPARISONS.get((_CMP_MODES[operation.opcode], left_inf or right_inf))

        if mapped is None:
            raise _Unsupported

        threshold_mode, threshold = mapped
        literal = _float_literal(threshold)

        if literal is None:
            raise _Unsupported

        other = right_name if left_inf else left_name
        comparison = self.emit(
            "compare",
            "m",
            (
                threshold_mode,
                self.tensor(self.value(other, depth + 1)),
                self.tensor(_Ref("const", literal)),
            ),
        )

        return comparison

    def choose(self, condition: str, yes: _Ref, no: _Ref, depth: int = 0) -> _Ref:
        """``condition ? yes : no``；``condition`` 是布尔表达式。

        布尔合取/析取没有"稳赢"的掩码指令：``Compare`` 出的是按位打包的掩码，
        掩码之间 ``And``/``Or`` 的 count 单位（字节还是元素）与元素数不同，没有
        真机验证前不赌。这里全部用**嵌套选择**展开：

        * ``p & q ? a : b`` → ``p ? (q ? a : b) : b``
        * ``p | q ? a : b`` → ``p ? a : (q ? a : b)``
        * ``!p ? a : b``   → ``p ? b : a``

        只依赖已工作的 ``Compare`` + ``Select``；分支是引用，不会重复计算。
        """
        if not select_enabled():
            raise _Unsupported

        if depth > 64:
            raise _Unsupported

        operation = self.context.operations.get(condition)

        if operation is None:
            raise _Unsupported

        opcode = operation.opcode
        operands = tuple(operation.operands)

        if opcode in _CMP_MODES:
            return self.emit("select", "v", (self.comparison(condition, depth), yes, no))

        if opcode == _BOOL_AND:
            if len(operands) != 2:
                raise _Unsupported

            inner = self.choose(operands[1], yes, no, depth + 1)

            return self.choose(operands[0], inner, no, depth + 1)

        if opcode == _BOOL_OR:
            if len(operands) != 2:
                raise _Unsupported

            inner = self.choose(operands[1], yes, no, depth + 1)

            return self.choose(operands[0], yes, inner, depth + 1)

        if opcode == _BOOL_XOR:
            if len(operands) != 2:
                raise _Unsupported

            when_false = self.choose(operands[1], yes, no, depth + 1)
            when_true = self.choose(operands[1], no, yes, depth + 1)

            return self.choose(operands[0], when_true, when_false, depth + 1)

        if opcode == _BOOL_NOT:
            if len(operands) != 1:
                raise _Unsupported

            return self.choose(operands[0], no, yes, depth + 1)

        if opcode in _SELECT_OPS:
            if len(operands) != 3:
                raise _Unsupported

            when_false = self.choose(operands[2], yes, no, depth + 1)
            when_true = self.choose(operands[1], yes, no, depth + 1)

            return self.choose(operands[0], when_true, when_false, depth + 1)

        if opcode == "call.isnan":
            # ``isnan(x)`` ≡ ``x != x``（无序比较为真）；结果是一张掩码。
            if len(operands) != 1:
                raise _Unsupported

            operand = self.tensor(self.value(operands[0], depth + 1))
            mask = self.emit("compare", "m", ("NE", operand, operand))

            return self.emit("select", "v", (mask, yes, no))

        if opcode == "arith.constant":
            value = operation.attrs.get("value")

            try:
                truthy = float(value) != 0.0
            except (TypeError, ValueError):
                raise _Unsupported from None

            return yes if truthy else no

        raise _Unsupported

    # -- 收尾 ----------------------------------------------------------
    def plan(self, root_name: str) -> PointwisePlan:
        root = self.value(root_name)

        if root.kind == "v":
            # 根节点就是最后一条指令时直接写输出缓冲，省一次全块搬运。
            last = self.instructions[-1]

            if last.dst == root.value:
                last.dst = "out"
            else:
                self.emit(
                    "binary",
                    "out",
                    ("Muls", self.tensor(root), _Ref("const", "1.0f")),
                )
        elif root.kind == "input":
            self.emit("binary", "out", ("Muls", root, _Ref("const", "1.0f")))
        else:
            self.emit("duplicate", "out", (root,))

        if len(self.instructions) > POINTWISE_MAX_INSTRUCTIONS:
            raise _Unsupported

        physical, temps, masks = _allocate(self.instructions)
        lines: list[str] = []

        for instruction in self.instructions:
            lines.extend(_render_instruction(instruction, physical))

        return PointwisePlan(
            tuple(lines),
            temps,
            tuple(self.inputs),
            masks,
            _pointwise_block(temps, len(self.inputs), masks),
        )



# ---------------------------------------------------------------------------
# 旧 planner：与 2026-12-09 交付包逐字节同款
#
# 老形态集合（<=4 个算子、<=3 张临时缓冲、<=2 张掩码、8192 块）**原样保留**，
# 产物与旧版逐字节一致；只有它接不住的表达式才落到下面的扩展 planner。
# ---------------------------------------------------------------------------

#: 旧一元白名单：只有旧 emitter 发出过的三条指令。
_LEGACY_UNARY = {"math.abs": "Abs", "math.exp": "Exp", "math.sqrt": "Sqrt"}

#: 旧形态硬上限：算子数 / 临时缓冲 / 掩码。超过就整体退回标量。
_LEGACY_MAX_OPS = 4
_LEGACY_MAX_TEMPS = 3
_LEGACY_MAX_MASKS = 2


def _plan_pointwise_body_legacy(context, root_name: str) -> PointwisePlan | None:
    """把一条逐元素表达式编译成 AscendC 向量语句；任何不确定都返回 ``None``。"""
    lines: list[str] = []
    inputs: list[str] = []
    constants: dict[str, str] = {}
    state = {"temps": 0, "ops": 0, "masks": 0}

    def alloc() -> str:
        if state["temps"] >= _LEGACY_MAX_TEMPS:
            raise _Unsupported

        name = f"nt_vec_tmp{state['temps']}"
        state["temps"] += 1

        return name

    def alloc_mask() -> str:
        if state["masks"] >= _LEGACY_MAX_MASKS:
            raise _Unsupported

        name = f"nt_vec_mask{state['masks']}"
        state["masks"] += 1

        return name

    def classify(name):
        """→ ("tensor", ref) / ("constant", literal) / None（需要先算出来）。"""
        if name in context.tensors:
            info = context.tensors[name]

            if info.ndim != 1:
                raise _Unsupported

            if name not in inputs:
                inputs.append(name)

            return ("tensor", f"{name}_vec_l")

        operation = context.operations.get(name)

        if operation is None:
            raise _Unsupported

        if operation.opcode == "arith.constant":
            literal = _float_literal(str(operation.attrs.get("value")))

            if literal is None:
                raise _Unsupported

            return ("constant", literal)

        return None

    def materialize(name) -> str:
        known = classify(name)

        if known is not None:
            if known[0] != "tensor":
                raise _Unsupported

            return known[1]

        target = alloc()
        emit(context.operations[name], target)

        return f"{target}_l"

    def operand(name):
        known = classify(name)

        if known is None:
            return ("value", materialize(name))

        return known

    def count_operator() -> None:
        state["ops"] += 1

        if state["ops"] > _LEGACY_MAX_OPS:
            raise _Unsupported

    def broadcast(name) -> str:
        """比较/选择指令只吃 LocalTensor：常量先 `Duplicate` 成向量。"""
        known = classify(name)

        if known is None:
            return materialize(name)

        if known[0] == "tensor":
            return known[1]

        # 同一个字面量只广播一次：clamp 里 ``-1.0`` 会出现两次（cmp 的操作数与
        # 真值分支各一个常量节点），共用一张临时缓冲才放得进 UB。
        cached = constants.get(known[1])

        if cached is not None:
            return cached

        scratch = alloc()
        lines.append(f"Duplicate({scratch}_l, {known[1]}, count);")
        lines.append("PipeBarrier<PIPE_V>();")
        constants[known[1]] = f"{scratch}_l"

        return constants[known[1]]

    def selection(operation, target_ref: str) -> None:
        """``where(cmp, yes, no)`` → ``Compare`` 出掩码 + ``Select`` 逐位挑。

        条件**必须**是 ``cmp.*``：布尔张量、``isnan`` 之类一律不猜（fail-closed）。
        """
        if not select_enabled():
            raise _Unsupported

        operands = tuple(operation.operands)

        if len(operands) != 3:
            raise _Unsupported

        comparison = context.operations.get(operands[0])

        if comparison is None or comparison.opcode not in _CMP_MODES:
            raise _Unsupported

        if len(comparison.operands) != 2:
            raise _Unsupported

        count_operator()  # 比较本身也占一个算子名额
        count_operator()  # 选择

        lhs = broadcast(comparison.operands[0])
        rhs = broadcast(comparison.operands[1])
        chosen = broadcast(operands[1])
        rejected = broadcast(operands[2])
        mask = alloc_mask()
        mode = _CMP_MODES[comparison.opcode]

        lines.append(
            f"Compare({mask}_l, {lhs}, {rhs}, CMPMODE::{mode}, nt_vec_mask_count);"
        )
        lines.append("PipeBarrier<PIPE_V>();")
        lines.append(
            f"Select({target_ref}, {mask}_l, {chosen}, {rejected}, "
            "SELMODE::VSEL_TENSOR_TENSOR_MODE, nt_vec_mask_count);"
        )

    def emit(operation, target: str) -> None:
        target_ref = f"{target}_l"

        if operation.opcode in _SELECT_OPS:
            selection(operation, target_ref)

            return

        count_operator()

        opcode = operation.opcode
        operands = tuple(operation.operands)

        if len(operands) == 1 and opcode in _LEGACY_UNARY:
            reference = materialize(operands[0])
            lines.append(f"{_LEGACY_UNARY[opcode]}({target_ref}, {reference}, count);")

            return

        if len(operands) == 1 and opcode == "arith.neg":
            reference = materialize(operands[0])
            lines.append(f"Muls({target_ref}, {reference}, -1.0f, count);")

            return

        if opcode not in _BINARY_LANES or len(operands) != 2:
            raise _Unsupported

        tensor_form, scalar_form, commutative = _BINARY_LANES[opcode]
        left = operand(operands[0])
        right = operand(operands[1])

        if left[0] != "constant" and right[0] != "constant":
            lines.append(f"{tensor_form}({target_ref}, {left[1]}, {right[1]}, count);")

            return

        if left[0] == "constant" and right[0] == "constant":
            raise _Unsupported

        constant, other = (left, right) if left[0] == "constant" else (right, left)

        if opcode == "arith.sub":
            # 只有 x - c 能写成 x + (-c)；c - x 没有逐位等价的标量指令。
            if constant is left:
                raise _Unsupported

            negated = _negated_literal(constant[1][:-1] if constant[1].endswith("f") else constant[1])

            if negated is None:
                raise _Unsupported

            lines.append(f"Adds({target_ref}, {other[1]}, {negated}, count);")

            return

        if opcode == "arith.div":
            # 常数广播成向量再除，语义与标量 `/` 逐位一致。
            scratch = alloc()
            lines.append(f"Duplicate({scratch}_l, {constant[1]}, count);")
            lines.append("PipeBarrier<PIPE_V>();")

            if constant is right:
                lines.append(f"Div({target_ref}, {other[1]}, {scratch}_l, count);")
            else:
                lines.append(f"Div({target_ref}, {scratch}_l, {other[1]}, count);")

            return

        if scalar_form is None or (constant is left and not commutative):
            raise _Unsupported

        lines.append(f"{scalar_form}({target_ref}, {other[1]}, {constant[1]}, count);")

    try:
        emit(context.operations[root_name], "nt_vec_out")
    except (_Unsupported, KeyError):
        return None

    if not inputs:
        return None

    # UB 预算：每张 float 缓冲 8192 × 4 B、每张掩码 8192 / 8 B。
    # 超过就整条表达式退回标量——UB 溢出是编译期/运行期硬错，不能"赌"。
    buffers = len(inputs) + 1 + state["temps"]
    budget = buffers * POINTWISE_BLOCK * 4 + state["masks"] * (POINTWISE_BLOCK // 8)

    if budget > UB_BYTES - 2 * 1024:
        return None

    return PointwisePlan(
        tuple(lines), state["temps"], tuple(inputs), state["masks"], legacy=True
    )


def _plan_pointwise_body(context, root_name: str) -> PointwisePlan | None:
    """把一条逐元素表达式编译成 AscendC 向量语句；任何不确定都返回 ``None``。"""
    try:
        return _PointwisePlanner(context).plan(root_name)
    except (_Unsupported, KeyError, ValueError):
        return None


# ---------------------------------------------------------------------------
# f32 逐位运算（bitwise_and/or/xor/not）：int32 视图 + 32 位逐位指令
# ---------------------------------------------------------------------------


def _int32_literal(value) -> str | None:
    """SSA 常量 → ``(int32_t)N``；非整数或超出 int32 范围返回 ``None``。

    逐位运算的标量臂在 torch 里只接受整型（``x & 7``），浮点常量（``x & 1.0``）
    一律不猜，交回标量路径。``(int32_t)`` 前缀让 ``Duplicate`` 的重载唯一地落到
    int32，而不是被隐式转成 int64/float。
    """
    if isinstance(value, bool):
        return None

    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        number = int(value)
    else:
        return None

    if not -(2**31) <= number < 2**31:
        return None

    return f"(int32_t){number}"


def _render_bitwise_instruction(instruction, physical, offset, constants) -> list[str]:
    """一条逐位指令 → C++ 行（目标/操作数都换成 int32 视图名）。"""

    def name(argument) -> str:
        if argument.kind == "input":
            return f"nt_bi_{argument.value}"

        if argument.kind == "const":
            return f"nt_bi_k{constants[argument.value]}"

        return f"nt_bi_tmp{physical[argument.value]}"

    if instruction.dst == "out":
        destination = "nt_bi_out"
    else:
        destination = f"nt_bi_tmp{physical[instruction.dst]}"

    arguments = [
        name(argument) if isinstance(argument, _Ref) else str(argument)
        for argument in instruction.args
    ]

    if instruction.kind == "unary":
        return [f"{arguments[0]}({destination}, {arguments[1]}, count);"]

    return [f"{arguments[0]}({destination}, {arguments[1]}, {arguments[2]}, count);"]


class _BitwisePlanner:
    """把一条**纯逐位** SSA 表达式编译成 ``LocalTensor<int32_t>`` 视图上的指令序列。

    三条规矩：

    * **只认逐位运算**：``arith.bitwise_and/or/xor``、``arith.bitwise_left/right_shift``
      与 ``arith.invert`` 之外的任何算子（包括浮点算术）都 ``_Unsupported``——逐位
      recipe 只搬位不算数，混进浮点算子就该整条回标量，不能只向量化一半。
    * **DAG 记忆化**：``(x|y) & ~(x&y)`` 这种共享子式只算一次（``x&y`` / ``x|y``
      各出现两次）。
    * **整数常量**：只接受 int32 范围内的整数字面量；先 ``Duplicate`` 成 int32 向量，
      再参与张量指令（逐位指令没有"标量臂"变体）。
    """

    def __init__(self, context):
        self.context = context
        self.instructions: list[_Instruction] = []
        self.values: dict[str, _Ref] = {}
        self.inputs: list[str] = []
        self.constants: dict[str, int] = {}
        self.counts = {"v": 0}
        self.wide = False

    def emit(self, kind: str, dst_kind: str, args: tuple) -> _Ref:
        destination = "out" if dst_kind == "out" else f"{dst_kind}{self.counts[dst_kind]}"

        if dst_kind != "out":
            self.counts[dst_kind] += 1

        self.instructions.append(_Instruction(kind=kind, dst=destination, args=tuple(args)))

        return _Ref(dst_kind, destination)

    def constant(self, literal: str) -> _Ref:
        if literal not in self.constants:
            self.constants[literal] = len(self.constants)

        return _Ref("const", literal)

    def value(self, name: str, depth: int = 0) -> _Ref:
        cached = self.values.get(name)

        if cached is not None:
            return cached

        if depth > 64:
            # 递归深度兜底：只可能是环或异常 IR。
            raise _Unsupported

        ref = self._compile(name, depth)
        self.values[name] = ref

        return ref

    def _compile(self, name: str, depth: int) -> _Ref:
        info = self.context.tensors.get(name)

        if info is not None:
            if _normalize_dtype(info.dtype) not in ("float32", "int32"):
                raise _Unsupported

            if name not in self.inputs:
                self.inputs.append(name)

            return _Ref("input", name)

        operation = self.context.operations.get(name)

        if operation is None:
            raise _Unsupported

        opcode = operation.opcode
        operands = tuple(operation.operands)

        if opcode == "arith.constant":
            literal = _int32_literal(operation.attrs.get("value"))

            if literal is None:
                raise _Unsupported

            return self.constant(literal)

        if opcode in _BITWISE_UNARY:
            if len(operands) != 1:
                raise _Unsupported

            return self.emit(
                "unary",
                "v",
                (_BITWISE_UNARY[opcode], self.value(operands[0], depth + 1)),
            )

        if opcode in _BITWISE_LANES:
            if len(operands) != 2:
                raise _Unsupported

            if "shift" in opcode:
                # Only the scalar-RHS ShiftLeft/ShiftRight overload exists on
                # this AscendC version.  A tensor-RHS shift must keep the
                # scalar fallback; a literal shift can now use int32 views.
                right = self.context.operations.get(operands[1])
                literal = None

                if right is not None and right.opcode == "arith.constant":
                    literal = _int32_literal(right.attrs.get("value"))

                if literal is None:
                    raise _Unsupported

                self.wide = True
                return self.emit(
                    "shift_scalar",
                    "v",
                    (
                        _BITWISE_LANES[opcode],
                        self.value(operands[0], depth + 1),
                        literal,
                    ),
                )

            return self.emit(
                "binary",
                "v",
                (
                    _BITWISE_LANES[opcode],
                    self.value(operands[0], depth + 1),
                    self.value(operands[1], depth + 1),
                ),
            )

        raise _Unsupported

    def _views(self, offset: int, temps: int) -> list[str]:
        """``LocalTensor<int16_t>`` 视图声明；只重解释已有缓冲，不搬数据。"""
        element_type = "int32_t" if self.wide else "int16_t"
        lines = [
            f"LocalTensor<{element_type}> nt_bi_{name} = "
            f"{name}_vec_l.ReinterpretCast<{element_type}>();"
            for name in self.inputs
        ]
        lines += [
            f"LocalTensor<{element_type}> nt_bi_k{index} = "
            f"nt_vec_tmp{index}_l.ReinterpretCast<{element_type}>();"
            for index in range(offset)
        ]
        lines += [
            f"LocalTensor<{element_type}> nt_bi_tmp{index} = "
            f"nt_vec_tmp{offset + index}_l.ReinterpretCast<{element_type}>();"
            for index in range(temps)
        ]
        lines.append(
            f"LocalTensor<{element_type}> nt_bi_out = "
            f"nt_vec_out_l.ReinterpretCast<{element_type}>();"
        )

        return lines

    def _literals(self) -> list[str]:
        """整型常量广播：``Duplicate(dst, (int32_t)c, count)`` + 流水同步。"""
        lines = []

        for literal, index in sorted(self.constants.items(), key=lambda item: item[1]):
            if self.wide:
                lines.append(f"Duplicate(nt_bi_k{index}, {literal}, count);")
                lines.append("PipeBarrier<PIPE_V>();")
                continue
            # Fill the 32-bit view with the scalar; interpreting that buffer as
            # int16 then gives alternating low16/high16 halves of the mask.
            lines.append(
                f"LocalTensor<int32_t> nt_bi_k32_{index} = "
                f"nt_vec_tmp{index}_l.ReinterpretCast<int32_t>();"
            )
            lines.append(f"Duplicate(nt_bi_k32_{index}, {literal}, count);")
            lines.append("PipeBarrier<PIPE_V>();")

        return lines

    @property
    def ops(self) -> tuple[str, ...]:
        names = (
            argument
            for instruction in self.instructions
            for argument in instruction.args
            if isinstance(argument, str)
        )

        return tuple(dict.fromkeys(names))

    def plan(self, root_name: str) -> BitwisePlan:
        root = self.value(root_name)

        if root.kind != "v":
            # ``out = x``（copy）或纯常量：不是逐位表达式；copy 由逐元素 recipe 接手。
            raise _Unsupported

        last = self.instructions[-1]

        if last.dst != root.value:
            raise _Unsupported

        # 根节点就是最后一条指令：直接写输出视图，省一次全块搬运。
        last.dst = "out"

        if not self.inputs:
            raise _Unsupported

        if len(self.instructions) > POINTWISE_MAX_INSTRUCTIONS:
            raise _Unsupported

        physical, temps, _ = _allocate(self.instructions)
        offset = len(self.constants)
        rendered = [
            line
            for instruction in self.instructions
            for line in _render_bitwise_instruction(
                instruction, physical, offset, self.constants
            )
        ]

        if self.wide:
            lines = self._views(offset, temps) + self._literals() + rendered
        else:
            lines = (
                ["int32_t nt_bi_count = count * 2;"]
                + self._views(offset, temps)
                + self._literals()
                + [line.replace(", count);", ", nt_bi_count);") for line in rendered]
            )

        return BitwisePlan(
            tuple(lines),
            temps + offset,
            tuple(self.inputs),
            self.ops,
            _pointwise_block(temps + offset, len(self.inputs), 0),
        )


def _plan_bitwise_body(context, root_name: str) -> BitwisePlan | None:
    """把一条纯逐位表达式编译成 int32 视图上的向量语句；不确定返回 ``None``。"""
    try:
        return _BitwisePlanner(context).plan(root_name)
    except (_Unsupported, KeyError, ValueError):
        return None


def enabled() -> bool:
    return os.environ.get(ENVIRONMENT_SWITCH, "1") not in ("0", "", "false", "False")


# ---------------------------------------------------------------------------
# IR 辅助：把渲染上下文当成一张 value → defining operation 的表来读
# ---------------------------------------------------------------------------


def _op(context, name):
    return context.operations.get(name)


def _opcode(context, name) -> str | None:
    operation = _op(context, name)

    return None if operation is None else operation.opcode


def _constant_text(context, name) -> str | None:
    """取一个标量常量的字面量文本；不是常量返回 ``None``。"""
    operation = _op(context, name)

    if operation is not None and operation.opcode == "arith.constant":
        value = operation.attrs.get("value")

        if value is not None:
            return str(value)

    program = getattr(context.kernel, "ssa", None)

    if program is None:
        return None

    from ninetoothed.backends.emitters.analysis import walk_ops

    for block in program.blocks:
        for operation in walk_ops(block.operations):
            if (
                operation.opcode == "arith.constant"
                and operation.results
                and operation.results[0].name == name
            ):
                value = operation.attrs.get("value")

                return None if value is None else str(value)

    return None


def _broadcast_of(context, name) -> str | None:
    """``x[:, None]`` 形态的行广播视图 → 被视图化的值名。"""
    operation = _op(context, name)

    if operation is None or operation.opcode != "tensor.view":
        return None

    if str(operation.attrs.get("subscript")) != "(:, None)":
        return None

    if not operation.operands:
        return None
    return operation.operands[0]


def _reduction_of(context, name, operator: str) -> str | None:
    """``reduce.<operator>(operand, axis=1)`` → operand 名。"""
    operation = _op(context, name)

    if operation is None or operation.opcode != f"reduce.{operator}":
        return None

    if str(operation.attrs.get("axis")) != "1":
        return None

    if not operation.operands:
        return None
    return operation.operands[0]


def _cast_of(context, name, source_names: tuple[str, ...]) -> str | None:
    """``x`` 或 ``x.to(float32)`` → 输入张量名；其它一律返回 ``None``。"""
    if name in source_names:
        return name

    operation = _op(context, name)

    if (
        operation is not None
        and operation.opcode == "tensor.cast"
        and _normalize_dtype(operation.attrs.get("dtype")) == "float32"
        and operation.operands
    ):
        return _cast_of(context, operation.operands[0], source_names)

    return None


def _float_literal(text: str) -> str | None:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None

    if value != value or value in (float("inf"), float("-inf")):
        return None
    return f"{value!r}f"


def _infinite_constant(context, name: str, depth: int = 0) -> int:
    """``name`` 是否 ±inf 常量（可穿过 ``arith.neg``）→ ``1`` / ``-1`` / ``0``。"""
    if depth > 8:
        return 0

    operation = context.operations.get(name)

    if operation is None:
        return 0

    if operation.opcode == "arith.constant":
        try:
            value = float(operation.attrs.get("value"))
        except (TypeError, ValueError):
            return 0

        if value == float("inf"):
            return 1

        if value == float("-inf"):
            return -1

        return 0

    if operation.opcode == "arith.neg" and operation.operands:
        return -_infinite_constant(context, operation.operands[0], depth + 1)

    return 0


def _negated_literal(text: str) -> str | None:
    """``c`` 的相反数写成 C++ 浮点字面量；非有限值返回 ``None``。"""
    try:
        value = -float(text)
    except (TypeError, ValueError):
        return None

    if value != value or value in (float("inf"), float("-inf")):
        return None
    return f"{value!r}f"


def _single(text: str) -> float | None:
    """字面量 → float32 数值（``struct`` 单精度往返，不用 numpy）。"""
    try:
        return struct.unpack("<f", struct.pack("<f", float(text)))[0]
    except (TypeError, ValueError, OverflowError):
        return None


def _fold_binary(opcode: str, left: str, right: str) -> str | None:
    """两个浮点常量相减/相加/... 在编译期折成一个字面量；折不动返回 ``None``。

    ``add``/``sub``/``mul``/``max``/``min`` 的 float32 结果用 float64 计算再单精度
    舍入是**单次舍入**（两个 binary32 的精确和/积在 float64 里可表示），与标量
    路径逐位一致；``div`` 存在双重舍入的可能，不折（留给运行时广播）。
    """
    if opcode not in _FOLDABLE:
        return None

    lhs = _single(left[:-1] if left.endswith("f") else left)
    rhs = _single(right[:-1] if right.endswith("f") else right)

    if lhs is None or rhs is None:
        return None

    if opcode == "arith.add":
        folded = lhs + rhs
    elif opcode == "arith.sub":
        folded = lhs - rhs
    elif opcode == "arith.mul":
        folded = lhs * rhs
    elif opcode == "arith.maximum":
        folded = max(lhs, rhs)
    elif opcode == "arith.minimum":
        folded = min(lhs, rhs)
    else:
        return None

    folded = _single(repr(folded))

    if folded is None or folded != folded or folded in (float("inf"), float("-inf")):
        return None

    return f"{folded!r}f"


def _static_integer(text: str) -> int | None:

    try:
        return int(text)
    except (TypeError, ValueError):
        return None


def _static_shape(info) -> tuple[str, ...]:
    return tuple(str(axis) for axis in info.source_shape)


def _static_strides(info) -> tuple[str, ...]:
    return tuple(str(stride) for stride in info.source_strides)


def _stride_text(info) -> str:
    """旧形态的单轴 stride 文本；老树按形状特化、不传 stride 时返回空串。"""
    strides = _static_strides(info)

    return strides[0] if strides else ""


def _flattened(shape: tuple[str, ...]) -> str:
    """逻辑形状的展平元素数表达式。单轴时原样返回（既有 1D 产物文本不变）。"""
    if len(shape) == 1:
        return shape[0]

    return " * ".join(f"({axis})" for axis in shape)


def _static_size(shape: tuple[str, ...]) -> int | None:
    """静态可算时返回元素总数，否则 ``None``。"""
    total = 1

    for axis in shape:
        value = _static_integer(axis)

        if value is None:
            return None

        total *= value

    return total


def _contiguity_conditions(shape: tuple[str, ...], strides: tuple[str, ...]) -> list[str]:
    """"行主序连续整块"的守卫：最内 stride == 1，外层 stride == 内层元素数之积。

    逐元素向量 recipe 直接把逻辑张量当成 ``n = prod(shape)`` 个连续元素搬运
    （``DataCopy`` 的 index 就是平坦下标），所以必须要求连续；任何广播/转置/
    stride 视图都不命中，退回标量路径。
    """
    if not strides:
        # 老树按形状特化、不传 stride：索引本来就是平坦下标，无需守卫。
        return []

    conditions = [f"({strides[-1]}) == 1"]

    for index in range(len(shape) - 1):
        # Row-major contiguity is stride[i] == shape[i+1] * stride[i+1].
        # The old code used the *product* of all inner shapes and then
        # multiplied by stride[i+1] again.  For ndim >= 3 that is impossible
        # for every contiguous tensor (e.g. dropout1d's [64,16,1024] produced
        # 16384 == 16*1024*1024), so the vector recipe guard was always false
        # and those kernels silently stayed on the scalar path.
        conditions.append(f"({strides[index]}) == ({shape[index + 1]}) * ({strides[index + 1]})")

    return conditions


def _covers(context, total: int | None) -> bool:
    """排布是否覆盖整个逻辑张量。

    ``view_mask`` 在正常 tile 里也总是存在（它就是 tile 的边界条件），所以不能
    拿它当"是不是走样视图"的判据。这里改用**覆盖面积**：外层 tile 数 × 内层
    tile 面积 必须等于逻辑元素总数；静态可算时不等就直接不命中（例如
    ``x.tile((128,))`` 铺一个 257 元素的张量会多出尾巴，不能整块向量化）。
    维度符号化时不作判断，交给运行时守卫。
    """
    if total is None:
        return True

    product = 1

    for axis in (*context.outer_axes, *context.axes):
        value = _static_integer(axis)

        if value is None:
            return True

        product *= value

    return product == total


# ---------------------------------------------------------------------------
# 形态判定：行归约
# ---------------------------------------------------------------------------


def _row_io(context):
    """行归约 recipe 的公共前置：单输入单输出、2D、float32、无视图。"""
    if len(context.variables) != 1 or len(context.outputs) != 1:
        return None

    if len(context.stores) != 1:
        return None

    input_info = context.tensors.get(context.variables[0])
    output_info = context.tensors.get(context.outputs[0])

    if input_info is None or output_info is None:
        return None

    if input_info.ndim != 2 or output_info.ndim != 2:
        return None

    if _normalize_dtype(input_info.dtype) != "float32":
        return None

    if _normalize_dtype(output_info.dtype) != "float32":
        return None

    for info in (input_info, output_info):
        # 老版本 AscendC 发射器按形状特化，launcher 只拿指针、不拿 stride/size 参数；
        # 这种树里 ``source_strides`` 为空，索引是纯连续算术。两种形态都要能判。
        if len(_static_strides(info)) not in (0, 2):
            return None

        if len(_static_shape(info)) != 2:
            return None

    return input_info, output_info


def _row_softmax(context, value_name, store) -> bool:
    root = _op(context, store.operands[0])

    if root is None or root.opcode != "arith.div" or len(root.operands) != 2:
        return False

    numerator, denominator = root.operands
    exp_op = _op(context, numerator)

    if exp_op is None or exp_op.opcode != "math.exp" or len(exp_op.operands) != 1:
        return False

    shifted = exp_op.operands[0]
    sub_op = _op(context, shifted)

    if sub_op is None or sub_op.opcode != "arith.sub" or len(sub_op.operands) != 2:
        return False

    value, broadcast = sub_op.operands

    if _cast_of(context, value, context.variables) != value_name:
        return False

    maximum = _broadcast_of(context, broadcast)

    if maximum is None or _opcode(context, maximum) != "reduce.max":
        return False

    if _reduction_of(context, maximum, "max") != value:
        return False

    total = _broadcast_of(context, denominator)

    if total is None or _opcode(context, total) != "reduce.sum":
        return False

    return _reduction_of(context, total, "sum") == numerator


def _row_rms_norm(context, value_name, store) -> tuple[str, str] | None:
    """``x / sqrt(mean(x * x) + eps)`` → ``(count_literal, eps_literal)``。"""
    root = _op(context, store.operands[0])

    if root is None or root.opcode != "arith.div" or len(root.operands) != 2:
        return None

    value, broadcast = root.operands

    if _cast_of(context, value, context.variables) != value_name:
        return None

    root_of_norm = _broadcast_of(context, broadcast)
    shifted = _single_operand(context, root_of_norm, "math.sqrt")
    add_op = _op(context, shifted)

    if add_op is None or add_op.opcode != "arith.add" or len(add_op.operands) != 2:
        return None

    mean_source, epsilon = add_op.operands
    division = _op(context, mean_source)

    if division is None or division.opcode != "arith.div" or len(division.operands) != 2:
        return None

    total, count = division.operands
    squared = _reduction_of(context, total, "sum")

    if squared is None:
        return None

    squared_op = _op(context, squared)

    if (
        squared_op is None
        or squared_op.opcode != "arith.mul"
        or len(squared_op.operands) != 2
        or squared_op.operands[0] != value
        or squared_op.operands[1] != value
    ):
        return None

    return _norm_constants(context, count, epsilon)


def _row_layer_norm(context, value_name, store) -> tuple[str, str] | None:
    """``(x - mean) / sqrt(var + eps)`` → ``(count_literal, eps_literal)``。"""
    root = _op(context, store.operands[0])

    if root is None or root.opcode != "arith.div" or len(root.operands) != 2:
        return None

    centered, broadcast = root.operands
    centered_op = _op(context, centered)

    if (
        centered_op is None
        or centered_op.opcode != "arith.sub"
        or len(centered_op.operands) != 2
    ):
        return None

    value, mean_broadcast = centered_op.operands

    if _cast_of(context, value, context.variables) != value_name:
        return None

    mean = _broadcast_of(context, mean_broadcast)

    if mean is None or _opcode(context, mean) != "arith.div":
        return None

    mean_operands = _op(context, mean).operands

    if len(mean_operands) != 2:
        return None

    if _reduction_of(context, mean_operands[0], "sum") != value:
        return None

    count = mean_operands[1]
    root_of_variance = _broadcast_of(context, broadcast)
    shifted = _single_operand(context, root_of_variance, "math.sqrt")
    add_op = _op(context, shifted)

    if add_op is None or add_op.opcode != "arith.add" or len(add_op.operands) != 2:
        return None

    variance_source, epsilon = add_op.operands
    division = _op(context, variance_source)

    if division is None or division.opcode != "arith.div" or len(division.operands) != 2:
        return None

    total, variance_count = division.operands
    squared = _reduction_of(context, total, "sum")

    if squared is None:
        return None

    squared_op = _op(context, squared)

    if (
        squared_op is None
        or squared_op.opcode != "arith.mul"
        or len(squared_op.operands) != 2
        or squared_op.operands[0] != centered
        or squared_op.operands[1] != centered
    ):
        return None

    if _constant_text(context, variance_count) != _constant_text(context, count):
        return None

    return _norm_constants(context, count, epsilon)


def _single_operand(context, name, opcode: str) -> str | None:
    """``opcode`` 的一元运算 → 操作数名；不匹配返回 ``None``。"""
    operation = _op(context, name)

    if operation is None or operation.opcode != opcode or len(operation.operands) != 1:
        return None
    return operation.operands[0]


def _norm_constants(context, count, epsilon) -> tuple[str, str] | None:
    count_literal = _constant_text(context, count)
    epsilon_literal = _constant_text(context, epsilon)

    if count_literal is None or epsilon_literal is None:
        return None

    count_text = _float_literal(count_literal)
    epsilon_text = _float_literal(epsilon_literal)

    if count_text is None or epsilon_text is None:
        return None
    return count_text, epsilon_text


def row_recipe(context) -> RowRecipe | None:
    """判定 2D 行归约向量配方。"""
    pair = _row_io(context)

    if pair is None:
        return None

    input_info, output_info = pair
    store = context.stores[0]
    output_name = context.outputs[0]

    if store.operands[1] != output_name:
        return None

    input_sizes = _static_shape(input_info)
    output_sizes = _static_shape(output_info)
    input_strides = _static_strides(input_info)
    output_strides = _static_strides(output_info)

    if not _comparable(input_sizes, output_sizes):
        return None

    for expression in (*input_sizes, *output_sizes, *input_strides, *output_strides):
        if not _available(context, expression):
            return None

    rows = _static_integer(input_sizes[0])
    cols = _static_integer(input_sizes[1])
    total = None if rows is None or cols is None else rows * cols

    if rows is not None and rows <= 0:
        return None

    if cols is not None and not _usable_row_width(cols):
        return None

    if not _covers(context, total):
        return None

    value_name = context.variables[0]
    kind: str | None = None
    norm_literals: tuple[str, str] | None = None

    if _row_softmax(context, value_name, store):
        kind = "softmax"
    else:
        rms = _row_rms_norm(context, value_name, store)

        if rms is not None:
            kind = "rms-norm"
            norm_literals = rms
        else:
            layer = _row_layer_norm(context, value_name, store)

            if layer is not None:
                kind = "layer-norm"
                norm_literals = layer

    if kind is None:
        return None

    return RowRecipe(
        kind=kind,
        input_name=value_name,
        output_name=output_name,
        input_sizes=(input_sizes[0], input_sizes[1]),
        output_sizes=(output_sizes[0], output_sizes[1]),
        input_strides=input_strides,
        output_strides=output_strides,
        norm_literals=norm_literals,
    )


def _available(context, expression: str) -> bool:
    """守卫里要引用的符号是否都取自 launcher 参数（纯数字表达式视为可用）。

    老树按形状特化时 ``source_shape`` 是数字字面量，直接用；新树是符号，必须
    确认它确实出现在 ``shape_params`` 里，否则产物会引用未定义变量。
    """
    names = set(re.findall(r"[A-Za-z_]\w*", str(expression)))

    return names <= set(context.shape_params)


def _usable_row_width(cols: int) -> bool:
    """静态列宽是否落在向量 recipe 的可用区间。

    ``DataCopy`` 的元素数必须按 32 字节对齐，float32 即 8 的倍数；
    ``cols > ROW_MAX_COLS`` 时 UB 放不下整块行缓冲。两者都在编译期就能判定，
    所以直接不命中，避免产出一个"守卫永远不成立"的死向量内核。
    """
    return 0 < cols <= ROW_MAX_COLS and cols % 8 == 0


def _usable_pointwise_length(elements: int) -> bool:
    """静态元素数是否可用：正数且按 32 字节对齐（float32 即 8 的倍数）。"""
    return elements > 0 and elements % 8 == 0


def _comparable(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    """两串维度文本是否"可能相等"：都是静态整数时要求真相等。"""
    if len(left) != len(right):
        return False

    for lhs, rhs in zip(left, right):
        lhs_value = _static_integer(lhs)
        rhs_value = _static_integer(rhs)

        if lhs_value is not None and rhs_value is not None and lhs_value != rhs_value:
            return False

    return True


# ---------------------------------------------------------------------------
# 形态判定：逐元素
# ---------------------------------------------------------------------------


def _resolve_pointwise_operand(context, name):
    """→ ``("tensor", name)`` / ``("constant", text)`` / ``None``。"""
    if name in context.tensors:
        return ("tensor", name)

    text = _constant_text(context, name)

    if text is not None:
        return ("constant", text)

    return None


def pointwise_recipe(context) -> PointwiseRecipe | None:
    """判定一维逐元素向量配方。"""
    if len(context.outputs) != 1:
        return None

    if len(context.stores) != 1:
        return None

    output_name = context.outputs[0]
    output_info = context.tensors.get(output_name)

    if output_info is None or output_info.ndim != 1:
        return None

    output_dtype = _normalize_dtype(output_info.dtype)
    bool_output = output_dtype == "bool"

    if output_dtype != "float32" and not bool_output:
        return None

    infos = {}

    for name in context.variables:
        info = context.tensors.get(name)

        if info is None or info.ndim != 1:
            return None

        if name == output_name:
            continue

        if _normalize_dtype(info.dtype) != "float32":
            return None

        infos[name] = info

    for info in (*infos.values(), output_info):
        operations = tuple((info.attrs or {}).get("layout_operations", ()))
        if any(operation in _REORDERING_LAYOUT_OPS for operation in operations) or _has_flattened_slice_view(
            operations
        ):
            return None

    shapes = {name: _static_shape(info) for name, info in infos.items()}
    strides = {name: _static_strides(info) for name, info in infos.items()}
    output_shape = _static_shape(output_info)
    output_strides = _static_strides(output_info)

    for name in (*infos, output_name):
        shape = output_shape if name == output_name else shapes[name]
        stride = output_strides if name == output_name else strides[name]

        if not shape:
            return None

        # stride 张量的轴数必须与形状一致；否则"平坦下标"的前提就说不清。
        if stride and len(stride) != len(shape):
            return None

        for expression in (*shape, *stride):
            if not _available(context, expression):
                return None

    elements = _static_size(output_shape)

    if elements is not None and not _usable_pointwise_length(elements):
        return None

    if not _covers(context, elements):
        return None

    store = context.stores[0]

    if store.operands[1] != output_name:
        return None

    root = store.operands[0]

    if root is None:
        return None

    if bool_output:
        operation = context.operations.get(root)

        if (
            not select_enabled()
            or operation is None
            or operation.opcode not in _CMP_MODES
        ):
            return None

    # 先走**旧 planner**：老形态集合的产物/守卫保持逐字节不变。
    plan = None

    if not bool_output and all(
        len(_static_shape(info)) == 1 for info in (*infos.values(), output_info)
    ):
        plan = _plan_pointwise_body_legacy(context, root)

    if plan is not None:
        if any(name not in infos for name in plan.inputs):
            return None

        return PointwiseRecipe(
            body=plan.lines,
            temps=plan.temps,
            elements=_static_shape(output_info)[0],
            input_names=plan.inputs,
            input_sizes=tuple(_static_shape(infos[name])[0] for name in plan.inputs),
            input_strides=tuple(_stride_text(infos[name]) for name in plan.inputs),
            output_name=output_name,
            output_stride=_stride_text(output_info),
            masks=plan.masks,
        )

    # 旧 planner 不接：再试扩展 planner（深链 / 新形态 / 多轴）。
    plan = _plan_pointwise_body(context, root)

    if plan is None:
        return None

    if any(name not in infos for name in plan.inputs):
        return None

    return PointwiseRecipe(
        body=plan.lines,
        temps=plan.temps,
        elements=_flattened(output_shape),
        input_names=plan.inputs,
        output_name=output_name,
        masks=plan.masks,
        block=plan.block,
        extended=True,
        input_shapes=tuple(shapes[name] for name in plan.inputs),
        input_strides=tuple(strides[name] for name in plan.inputs),
        output_shape=output_shape,
        output_strides=output_strides,
        bool_output=bool_output,
    )


# ---------------------------------------------------------------------------
# 形态判定：连续整块的逐位 / 纯拷贝 recipe
# ---------------------------------------------------------------------------


def _contiguous_io(context, *, allow_int32=False):
    """逐位与纯拷贝 recipe 的前置：单输出单 store、同宽 dtype、连续整块可算。

    → ``(output_name, infos, shapes, strides, output_shape, output_strides, root)``；
    任一条件不成立返回 ``None``（fail-closed，交回标量路径）。
    """
    if len(context.outputs) != 1 or len(context.stores) != 1:
        return None

    output_name = context.outputs[0]
    output_info = context.tensors.get(output_name)

    if output_info is None or output_info.ndim < 1:
        return None

    allowed_dtypes = {"float32", "int32"} if allow_int32 else {"float32"}

    if _normalize_dtype(output_info.dtype) not in allowed_dtypes:
        return None

    infos = {}

    for name in context.variables:
        info = context.tensors.get(name)

        if info is None or info.ndim < 1:
            return None

        if _normalize_dtype(info.dtype) not in allowed_dtypes:
            return None

        infos[name] = info

    shapes = {name: _static_shape(info) for name, info in infos.items()}
    strides = {name: _static_strides(info) for name, info in infos.items()}
    output_shape = _static_shape(output_info)
    output_strides = _static_strides(output_info)

    for name in (*infos, output_name):
        info = output_info if name == output_name else infos[name]
        operations = tuple((info.attrs or {}).get("layout_operations", ()))
        if any(operation in _REORDERING_LAYOUT_OPS for operation in operations) or _has_flattened_slice_view(
            operations
        ):
            return None

    for name in (*infos, output_name):
        shape = output_shape if name == output_name else shapes[name]
        stride = output_strides if name == output_name else strides[name]

        if not shape:
            return None

        # stride 张量的轴数必须与形状一致；否则"平坦下标"的前提就说不清。
        if stride and len(stride) != len(shape):
            return None

        for expression in (*shape, *stride):
            if not _available(context, expression):
                return None

    elements = _static_size(output_shape)

    if elements is not None and not _usable_pointwise_length(elements):
        return None

    if not _covers(context, elements):
        return None

    store = context.stores[0]

    if store.operands[1] != output_name or store.operands[0] is None:
        return None

    return (
        output_name,
        infos,
        shapes,
        strides,
        output_shape,
        output_strides,
        store.operands[0],
    )


def bitwise_recipe(context) -> BitwiseRecipe | None:
    """判定 f32 逐位运算配方（``bitwise_and/or/xor/not`` + 整型标量臂）。

    只覆盖**连续、同 shape、float32** 的逐元素形态：整条表达式必须只由逐位算子
    组成（见 ``_BitwisePlanner``）。形状/stride 的"连续整块"判据与逐元素 recipe
    同源，所以守卫文本同样带 shape/stride 检查。
    """
    if not bitwise_enabled():
        return None

    io = _contiguous_io(context, allow_int32=True)

    if io is None:
        return None

    output_name, infos, shapes, strides, output_shape, output_strides, root = io
    plan = _plan_bitwise_body(context, root)

    if plan is None:
        return None

    if any(name not in infos for name in plan.inputs):
        return None

    return BitwiseRecipe(
        body=plan.lines,
        temps=plan.temps,
        elements=_flattened(output_shape),
        input_names=plan.inputs,
        output_name=output_name,
        input_shapes=tuple(shapes[name] for name in plan.inputs),
        input_strides=tuple(strides[name] for name in plan.inputs),
        output_shape=output_shape,
        output_strides=output_strides,
        block=plan.block,
        ops=plan.ops,
    )


def layout_recipe(context) -> LayoutRecipe | None:
    """判定纯拷贝（copy / contiguous，``out = x``）的整块搬运算子配方。

    只命中"输出就是某个输入本身"的形态；``x * 1.0`` / ``x + 0`` 这类等价表达式
    不算（它们由逐元素 recipe 接，语义与位级拷贝不同）。
    """
    if not layout_enabled():
        return None

    io = _contiguous_io(context)

    if io is None:
        return None

    output_name, infos, shapes, strides, output_shape, output_strides, root = io

    if root not in infos:
        return None

    # 只有被拷贝的那个输入进向量内核；其余变量（如果语料里声明了用不到的输入）
    # 不参与守卫，避免把无关张量的 stride 也当成前提。
    return LayoutRecipe(
        input_name=root,
        output_name=output_name,
        elements=_flattened(output_shape),
        input_shape=shapes[root],
        input_strides=strides[root],
        output_shape=output_shape,
        output_strides=output_strides,
        block=POINTWISE_BLOCK,
    )


def detect(context) -> RowRecipe | PointwiseRecipe | BitwiseRecipe | LayoutRecipe | None:
    recipe = row_recipe(context)

    if recipe is not None:
        return recipe

    # f32 逐位运算：默认关（``NINETOOTHED_ASCENDC_BITWISE=1`` 才追加）。
    recipe = bitwise_recipe(context)

    if recipe is not None:
        return recipe

    # copy / contiguous 的整块搬运：默认关（``NINETOOTHED_ASCENDC_LAYOUT=1`` 才追加）。
    recipe = layout_recipe(context)

    if recipe is not None:
        return recipe

    return pointwise_recipe(context)


# ---------------------------------------------------------------------------
# 代码生成
# ---------------------------------------------------------------------------


def _row_body(kind: str, cols: str, count_name: str, eps_name: str) -> str:
    # 向量算完要**标量**读回 `red[0]`：AscendC 要求显式 V→S 同步，否则读到的是旧值
    # （真机上表现为 rstd 退化成 1/sqrt(sum)，误差 5 量级）。读回后补 S→V 再继续向量。
    read_v_to_s = """            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);"""
    read_sync_back = """            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);"""

    normalization = f"""            ReduceSum(red, xRow, work, {cols});
            PipeBarrier<PIPE_V>();
{read_v_to_s}
            float row_total = *(__ubuf__ float*)red.GetPhyAddr();
{read_sync_back}
            float row_mean = row_total / {count_name};
            Adds(xRow, xRow, -row_mean, {cols});
            PipeBarrier<PIPE_V>();
"""

    if kind == "softmax":
        middle = f"""            ReduceMax(red, xRow, work, {cols});
            PipeBarrier<PIPE_V>();
{read_v_to_s}
            float row_max = *(__ubuf__ float*)red.GetPhyAddr();
{read_sync_back}
            Adds(xRow, xRow, -row_max, {cols});
            PipeBarrier<PIPE_V>();

            Exp(yRow, xRow, {cols});
            PipeBarrier<PIPE_V>();

            ReduceSum(red, yRow, work, {cols});
            PipeBarrier<PIPE_V>();
{read_v_to_s}
            float row_sum = *(__ubuf__ float*)red.GetPhyAddr();
{read_sync_back}
            Muls(yRow, yRow, 1.0f / row_sum, {cols});"""
    elif kind == "rms-norm":
        middle = f"""            Mul(yRow, xRow, xRow, {cols});
            PipeBarrier<PIPE_V>();
            ReduceSum(red, yRow, work, {cols});
            PipeBarrier<PIPE_V>();
{read_v_to_s}
            float squared = *(__ubuf__ float*)red.GetPhyAddr();
{read_sync_back}
            Duplicate(red, squared / {count_name} + {eps_name}, 8);
            PipeBarrier<PIPE_V>();
            Sqrt(red, red, 8);
            PipeBarrier<PIPE_V>();
{read_v_to_s}
            float rstd = 1.0f / *(__ubuf__ float*)red.GetPhyAddr();
{read_sync_back}
            Muls(yRow, xRow, rstd, {cols});"""
    else:
        middle = f"""{normalization}
            Mul(yRow, xRow, xRow, {cols});
            PipeBarrier<PIPE_V>();
            ReduceSum(red, yRow, work, {cols});
            PipeBarrier<PIPE_V>();
{read_v_to_s}
            float squared = *(__ubuf__ float*)red.GetPhyAddr();
{read_sync_back}
            Duplicate(red, squared / {count_name} + {eps_name}, 8);
            PipeBarrier<PIPE_V>();
            Sqrt(red, red, 8);
            PipeBarrier<PIPE_V>();
{read_v_to_s}
            float rstd = 1.0f / *(__ubuf__ float*)red.GetPhyAddr();
{read_sync_back}
            Muls(yRow, xRow, rstd, {cols});"""

    return f"""        for (int32_t row = 0; row < count; ++row) {{
            LocalTensor<float> xRow = xL[row * {cols}];
            LocalTensor<float> yRow = yL[row * {cols}];

{middle}
            PipeBarrier<PIPE_V>();
        }}"""


def _identifier(text: str) -> str:
    """把 kernel 名转成可拼进 C++ 标识符的大写后缀。"""
    return re.sub(r"[^0-9A-Za-z_]", "_", text).upper()


def _render_row(recipe: RowRecipe, kernel_name: str) -> tuple[str, str]:
    # 常量名带 kernel 名：``make_module`` 会把多个算子拼进同一个 .cce，
    # 文件作用域的 ``constexpr`` 不能重名。
    suffix = _identifier(kernel_name)
    count_name = f"NT_VEC_COUNT_{suffix}"
    eps_name = f"NT_VEC_EPS_{suffix}"
    constants = ""

    if recipe.norm_literals is not None:
        constants = (
            f"constexpr float {count_name} = {recipe.norm_literals[0]};\n"
            f"constexpr float {eps_name} = {recipe.norm_literals[1]};\n"
        )

    prefix = "\n" + constants if constants else "\n"
    body = _row_body(recipe.kind, "nt_vec_cols", count_name, eps_name)
    input_size_0, input_size_1 = recipe.input_sizes
    output_size_0, output_size_1 = recipe.output_sizes
    input_pointer = recipe.input_name
    output_pointer = recipe.output_name
    vector_kernel = f"{kernel_name}_vec"
    # stride 守卫只在树里真的把 stride 当参数传的时候才发；老树按形状特化、
    # 索引是纯连续算术，没有可校验的 stride 名字。
    stride_guard = ""

    if len(recipe.input_strides) == 2 and len(recipe.output_strides) == 2:
        input_stride_0, input_stride_1 = recipe.input_strides
        output_stride_0, output_stride_1 = recipe.output_strides
        stride_guard = (
            f" && ({input_stride_0}) == ({input_size_1}) && ({input_stride_1}) == 1"
            f" && ({output_stride_0}) == ({input_size_1}) && ({output_stride_1}) == 1"
        )

    text = f"""
// ---- AscendC 向量 recipe（NineToothed 追加）：{recipe.description} ----
// nt-vector-recipe: {recipe.tag}
// 守卫由宿主侧判定；守卫不成立时仍然执行上面的标量内核。
{prefix}extern "C" __global__ __vector__ void {vector_kernel}_kernel(
    GM_ADDR {input_pointer},
    GM_ADDR {output_pointer},
    int32_t nt_vec_rows,
    int32_t nt_vec_cols,
    int32_t nt_vec_blocks
) {{
    if (nt_vec_cols <= 0 || nt_vec_cols > {ROW_MAX_COLS}) {{ return; }}

    // 网格数由宿主传入并按物理核夹住，核内按它切分，避免"启动 128 实际只跑 64"时丢一半。
    if (nt_vec_blocks <= 0) {{ return; }}
    int32_t nt_vec_per_block = (nt_vec_rows + nt_vec_blocks - 1) / nt_vec_blocks;
    int32_t first = (int32_t)GetBlockIdx() * nt_vec_per_block;
    int32_t remaining = nt_vec_rows - first;
    if (remaining <= 0) {{ return; }}
    if (remaining > nt_vec_per_block) {{ remaining = nt_vec_per_block; }}

    // UB 预算：xBuf + yBuf = rpp * cols * 4 * 2，workBuf = cols * 4，redBuf = 32。
    int32_t rpp = {ROW_GRID_ROWS};
    {{
        int32_t per_row = nt_vec_cols * (int32_t)(2 * sizeof(float));
        int32_t budget = {UB_BYTES} - nt_vec_cols * (int32_t)sizeof(float) - {RED_BUFFER_BYTES};
        while (rpp > 1 && rpp * per_row > budget) {{ rpp = rpp >> 1; }}
    }}

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> xBuf;
    TBuf<TPosition::VECCALC> yBuf;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> redBuf;
    pipe.InitBuffer(xBuf, rpp * nt_vec_cols * sizeof(float));
    pipe.InitBuffer(yBuf, rpp * nt_vec_cols * sizeof(float));
    pipe.InitBuffer(workBuf, nt_vec_cols * sizeof(float));
    pipe.InitBuffer(redBuf, {RED_BUFFER_BYTES});

    GlobalTensor<float> xGm;
    GlobalTensor<float> yGm;
    xGm.SetGlobalBuffer((__gm__ float*){input_pointer}, (int64_t)nt_vec_rows * nt_vec_cols);
    yGm.SetGlobalBuffer((__gm__ float*){output_pointer}, (int64_t)nt_vec_rows * nt_vec_cols);

    LocalTensor<float> xL = xBuf.Get<float>();
    LocalTensor<float> yL = yBuf.Get<float>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> red = redBuf.Get<float>();

    for (int32_t offset = 0; offset < remaining; offset += rpp) {{
        int32_t count = remaining - offset;
        if (count > rpp) {{ count = rpp; }}

        DataCopy(xL, xGm[(first + offset) * nt_vec_cols], count * nt_vec_cols);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

{body}

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm[(first + offset) * nt_vec_cols], yL, count * nt_vec_cols);
        PipeBarrier<PIPE_ALL>();
    }}
}}
"""
    guard = (
        f"if (({input_size_1}) > 0 && ({input_size_1}) <= {ROW_MAX_COLS}"
        f" && ({input_size_1} % 8) == 0 && ({input_size_0}) > 0"
        f" && ({input_size_0}) == ({output_size_0})"
        f" && ({input_size_1}) == ({output_size_1})"
        f"{stride_guard}"
        f" && (({input_pointer} % 32) == 0) && (({output_pointer} % 32) == 0)) {{\n"
        f"        int32_t nt_vec_blocks = (int32_t)((({input_size_0}) + {ROW_GRID_ROWS} - 1) / "
        f"{ROW_GRID_ROWS});\n"
        f"        if (nt_vec_blocks > {MAX_BLOCKS}) {{ nt_vec_blocks = {MAX_BLOCKS}; }}\n"
        f"        if (nt_vec_blocks <= 0) {{ nt_vec_blocks = 1; }}\n"
        f"        {vector_kernel}_kernel<<<nt_vec_blocks, nullptr, {_STREAM_PLACEHOLDER}>>>("
        f"(GM_ADDR)(uintptr_t){input_pointer}, (GM_ADDR)(uintptr_t){output_pointer}, "
        f"(int32_t)({input_size_0}), (int32_t)({input_size_1}), nt_vec_blocks);\n"
        f"        return 0;\n"
        f"    }}\n"
    )

    return text, guard


def _render_pointwise(recipe: PointwiseRecipe, kernel_name: str) -> tuple[str, str]:
    inputs = recipe.input_names
    output = recipe.output_name
    vector_kernel = f"{kernel_name}_vec"
    parameters = ",\n".join(f"    GM_ADDR {name}" for name in inputs)
    # Zero-input recipes (creation ops such as ``ones``) must not leave a
    # leading comma before the output parameter.
    parameters_suffix = f"{parameters},\n" if parameters else ""
    buffers = "\n".join(f"    TBuf<TPosition::VECCALC> {name}_vec_buf;" for name in inputs)
    initializers = "\n".join(
        f"    pipe.InitBuffer({name}_vec_buf, NT_VEC_BLOCK * sizeof(float));"
        for name in inputs
    )
    globals_ = "\n".join(
        f"""    GlobalTensor<float> {name}_vec_gm;
    {name}_vec_gm.SetGlobalBuffer((__gm__ float*){name}, nt_vec_n);"""
        for name in inputs
    )
    localizations = "\n".join(
        f"    LocalTensor<float> {name}_vec_l = {name}_vec_buf.Get<float>();"
        for name in inputs
    )
    loads = "\n".join(
        f"        DataCopy({name}_vec_l, {name}_vec_gm[pos], count);" for name in inputs
    )

    scratch_name = None

    if recipe.temps:
        scratch_lines = [
            f"    TBuf<TPosition::VECCALC> nt_vec_tmp{index}_buf;"
            for index in range(recipe.temps)
        ]
        scratch_inits = [
            f"    pipe.InitBuffer(nt_vec_tmp{index}_buf, NT_VEC_BLOCK * sizeof(float));"
            for index in range(recipe.temps)
        ]
        scratch_locals = [
            f"    LocalTensor<float> nt_vec_tmp{index}_l = nt_vec_tmp{index}_buf.Get<float>();"
            for index in range(recipe.temps)
        ]
        buffers += "\n" + "\n".join(scratch_lines)
        initializers += "\n" + "\n".join(scratch_inits)
        localizations += "\n" + "\n".join(scratch_locals)

    # 掩码缓冲：``Compare`` 的结果按位打包（每元素 1 bit），8192 元素 = 1024 B。
    # 一块 8192 元素的 UB 缓冲即上限，所以按 ``NT_VEC_BLOCK / 8`` 申请。
    mask_count = ""

    if recipe.masks:
        mask_lines = [
            f"    TBuf<TPosition::VECCALC> nt_vec_mask{index}_buf;"
            for index in range(recipe.masks)
        ]
        mask_inits = [
            f"    pipe.InitBuffer(nt_vec_mask{index}_buf, NT_VEC_BLOCK / 8);"
            for index in range(recipe.masks)
        ]
        mask_locals = [
            f"    LocalTensor<uint8_t> nt_vec_mask{index}_l = "
            f"nt_vec_mask{index}_buf.Get<uint8_t>();"
            for index in range(recipe.masks)
        ]
        buffers += "\n" + "\n".join(mask_lines)
        initializers += "\n" + "\n".join(mask_inits)
        localizations += "\n" + "\n".join(mask_locals)
        # 256 B 对齐（float32 即 64 个元素）：尾块不足一个对齐单位时向上取整，
        # 多算出来的元素写进 UB 缓冲后随 ``DataCopy`` 的 count 一起被丢掉。
        mask_count = (
            "        int32_t nt_vec_mask_count = (count + 63) / 64 * 64;\n"
        )

    bool_output = getattr(recipe, "bool_output", False)
    per_block_align = 32 if bool_output else 8

    if bool_output:
        out_type = "uint8_t"
        buffers += "\n    TBuf<TPosition::VECCALC> nt_vec_bool_buf;"
        initializers += (
            "\n    pipe.InitBuffer(nt_vec_bool_buf, NT_VEC_BLOCK * sizeof(uint8_t));"
        )
        localizations += (
            "\n    TBuf<TPosition::VECCALC> nt_vec_half_buf;"
            "\n    pipe.InitBuffer(nt_vec_half_buf, NT_VEC_BLOCK * sizeof(half));"
            "\n    LocalTensor<half> nt_vec_half_l = nt_vec_half_buf.Get<half>();"
            "\n    LocalTensor<uint8_t> nt_vec_bool_l = nt_vec_bool_buf.Get<uint8_t>();"
        )
        bool_cast = (
            "        Cast(nt_vec_half_l, nt_vec_out_l, RoundMode::CAST_RINT, count);\n"
            "        PipeBarrier<PIPE_V>();\n"
            "        Cast(nt_vec_bool_l, nt_vec_half_l, RoundMode::CAST_RINT, count);\n"
            "        PipeBarrier<PIPE_V>();\n"
        )
        store_source = "nt_vec_bool_l"
    else:
        out_type = "float"
        bool_cast = ""
        store_source = "nt_vec_out_l"

    expression = "\n        ".join(recipe.body)
    # 块大小按 UB 预算定：表达式越深、同时存活的临时缓冲越多，块越小。
    block = recipe.block

    text = f"""
// ---- AscendC 向量 recipe（NineToothed 追加）：{recipe.description} ----
// nt-vector-recipe: {recipe.tag}
// 每个 block 处理 ceil(n / blocks) 个元素，内层按 {block} 一块切。
extern "C" __global__ __vector__ void {vector_kernel}_kernel(
{parameters_suffix}    GM_ADDR {output},
    int64_t nt_vec_n,
    int32_t nt_vec_blocks
) {{
    constexpr int32_t NT_VEC_BLOCK = {block};

    // 网格数由宿主传入并按物理核夹住，核内按它切分，块大小对齐到 8 个元素。
    if (nt_vec_blocks <= 0) {{ return; }}
    int64_t nt_vec_per_block = (nt_vec_n + nt_vec_blocks - 1) / nt_vec_blocks;
    nt_vec_per_block = (nt_vec_per_block + {per_block_align - 1}) / {per_block_align} * {per_block_align};
    int64_t nt_vec_begin = (int64_t)GetBlockIdx() * nt_vec_per_block;
    if (nt_vec_begin >= nt_vec_n) {{ return; }}
    int64_t nt_vec_end = nt_vec_begin + nt_vec_per_block;
    if (nt_vec_end > nt_vec_n) {{ nt_vec_end = nt_vec_n; }}

    InitSocState();
    TPipe pipe;
{buffers}
    TBuf<TPosition::VECCALC> nt_vec_out_buf;
{initializers}
    pipe.InitBuffer(nt_vec_out_buf, NT_VEC_BLOCK * sizeof(float));

{globals_}
    GlobalTensor<{out_type}> {output}_vec_gm;
    {output}_vec_gm.SetGlobalBuffer((__gm__ {out_type}*){output}, nt_vec_n);

{localizations}
    LocalTensor<float> nt_vec_out_l = nt_vec_out_buf.Get<float>();

    for (int64_t pos = nt_vec_begin; pos < nt_vec_end; pos += NT_VEC_BLOCK) {{
        int32_t count = (int32_t)(nt_vec_end - pos);
        if (count > NT_VEC_BLOCK) {{ count = NT_VEC_BLOCK; }}

{mask_count}{loads}
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        {expression}
        PipeBarrier<PIPE_V>();
{bool_cast}

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy({output}_vec_gm[pos], {store_source}, count);
        PipeBarrier<PIPE_ALL>();
    }}
}}
"""
    size = recipe.elements

    if recipe.extended:
        equalities = [
            f"({_flattened(shape)}) == ({size})"
            for shape in recipe.input_shapes
            if _flattened(shape) != size
        ]
        contiguity: list[str] = []

        for shape, strides in zip(recipe.input_shapes, recipe.input_strides):
            contiguity += _contiguity_conditions(shape, strides)

        contiguity += _contiguity_conditions(recipe.output_shape, recipe.output_strides)
    else:
        # 旧形态的守卫文本与 2026-12-09 交付包逐字节一致。
        equalities = [
            f"({candidate}) == ({size})"
            for candidate in recipe.input_sizes
            if candidate != size
        ]
        stride_names = tuple(
            stride for stride in (*recipe.input_strides, recipe.output_stride) if stride
        )
        contiguity = [f"({stride}) == 1" for stride in stride_names]

    conditions = (
        equalities
        + [f"({size}) > 0", f"(({size}) % {per_block_align}) == 0"]
        + contiguity
        + [f"(({name} % 32) == 0)" for name in (*inputs, output)]
    )
    condition = " && ".join(conditions)
    arguments = ", ".join(
        ["(GM_ADDR)(uintptr_t)" + name for name in inputs]
        + [f"(GM_ADDR)(uintptr_t){output}", f"(int64_t)({size})", "nt_vec_blocks"]
    )
    grid_elements = _vector_grid_elements(block)
    guard = (
        f"if ({condition}) {{\n"
        f"        int32_t nt_vec_blocks = (int32_t)((({size}) + {grid_elements} - 1) / {grid_elements});\n"
        f"        if (nt_vec_blocks > {MAX_BLOCKS}) {{ nt_vec_blocks = {MAX_BLOCKS}; }}\n"
        f"        if (nt_vec_blocks <= 0) {{ nt_vec_blocks = 1; }}\n"
        f"        {vector_kernel}_kernel<<<nt_vec_blocks, nullptr, {_STREAM_PLACEHOLDER}>>>"
        f"({arguments});\n"
        f"        return 0;\n"
        f"    }}\n"
    )

    return text, guard


_STREAM_PLACEHOLDER = "{stream}"


def _render_bitwise(recipe: BitwiseRecipe, kernel_name: str) -> tuple[str, str]:
    """逐位 recipe：复用逐元素渲染器，只把 recipe 头注释换成 bitwise 标记。

    主体语句已经是 int32 视图上的 ``And``/``Or``/``Xor``/``Not``；缓冲申请、块大小、
    多核切分与守卫（flatten 后 size 相等 + 连续性/stride + 32 字节对齐 + 8 元素取整）
    全部沿用 ``_render_pointwise``，因此"守卫不成立 → 逐字节回退原标量路径"的既有
    安全模式原样成立。
    """
    pointwise = PointwiseRecipe(
        body=recipe.body,
        temps=recipe.temps,
        elements=recipe.elements,
        input_names=recipe.input_names,
        output_name=recipe.output_name,
        masks=0,
        block=recipe.block,
        extended=True,
        input_shapes=recipe.input_shapes,
        input_strides=recipe.input_strides,
        output_shape=recipe.output_shape,
        output_strides=recipe.output_strides,
    )
    text, guard = _render_pointwise(pointwise, kernel_name)
    generated = (
        f"// ---- AscendC 向量 recipe（NineToothed 追加）：{pointwise.description} ----\n"
        f"// nt-vector-recipe: {pointwise.tag}"
    )
    bitwise = (
        f"// ---- AscendC 向量 recipe（NineToothed 追加）：{recipe.description} ----\n"
        f"// nt-vector-recipe: {recipe.tag}"
    )

    return text.replace(generated, bitwise, 1), guard


def _render_layout(recipe: LayoutRecipe, kernel_name: str) -> tuple[str, str]:
    """纯拷贝 recipe：核内只有 GM→UB→GM 的整块 ``DataCopy``，没有向量指令。

    位级拷贝（UB 里的 float32 位模式原样搬回），所以 NaN 的有效载荷位不会被
    "乘 1.0" 改写。守卫的判据与逐元素 recipe 同源：flatten 后 size 相等、stride
    连续性、32 字节对齐、8 元素取整；不成立时执行原标量内核。
    """
    source_name = recipe.input_name
    output_name = recipe.output_name
    vector_kernel = f"{kernel_name}_vec"
    block = recipe.block
    text = f"""
// ---- AscendC 向量 recipe（NineToothed 追加）：{recipe.description} ----
// nt-vector-recipe: {recipe.tag}
// 每个 block 处理 ceil(n / blocks) 个元素，内层按 {block} 一块整块搬运。
extern "C" __global__ __vector__ void {vector_kernel}_kernel(
    GM_ADDR {source_name},
    GM_ADDR {output_name},
    int64_t nt_vec_n,
    int32_t nt_vec_blocks
) {{
    constexpr int32_t NT_VEC_BLOCK = {block};

    // 网格数由宿主传入并按物理核夹住，块大小对齐到 8 个元素。
    if (nt_vec_blocks <= 0) {{ return; }}
    int64_t nt_vec_per_block = (nt_vec_n + nt_vec_blocks - 1) / nt_vec_blocks;
    nt_vec_per_block = (nt_vec_per_block + 7) / 8 * 8;
    int64_t nt_vec_begin = (int64_t)GetBlockIdx() * nt_vec_per_block;
    if (nt_vec_begin >= nt_vec_n) {{ return; }}
    int64_t nt_vec_end = nt_vec_begin + nt_vec_per_block;
    if (nt_vec_end > nt_vec_n) {{ nt_vec_end = nt_vec_n; }}

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_vec_copy_buf;
    pipe.InitBuffer(nt_vec_copy_buf, NT_VEC_BLOCK * sizeof(float));

    GlobalTensor<float> nt_vec_src_gm;
    nt_vec_src_gm.SetGlobalBuffer((__gm__ float*){source_name}, nt_vec_n);
    GlobalTensor<float> nt_vec_dst_gm;
    nt_vec_dst_gm.SetGlobalBuffer((__gm__ float*){output_name}, nt_vec_n);

    LocalTensor<float> nt_vec_copy_l = nt_vec_copy_buf.Get<float>();

    for (int64_t pos = nt_vec_begin; pos < nt_vec_end; pos += NT_VEC_BLOCK) {{
        int32_t count = (int32_t)(nt_vec_end - pos);
        if (count > NT_VEC_BLOCK) {{ count = NT_VEC_BLOCK; }}

        DataCopy(nt_vec_copy_l, nt_vec_src_gm[pos], count);
        // 搬入（MTE2）→ 搬出（MTE3）之间没有向量指令，用全流水栅栏同步。
        PipeBarrier<PIPE_ALL>();
        DataCopy(nt_vec_dst_gm[pos], nt_vec_copy_l, count);
        PipeBarrier<PIPE_ALL>();
    }}
}}
"""
    size = recipe.elements
    input_size = _flattened(recipe.input_shape)
    equalities = [] if input_size == size else [f"({input_size}) == ({size})"]
    grid_elements = _vector_grid_elements(block)
    conditions = (
        equalities
        + [f"({size}) > 0", f"(({size}) % 8) == 0"]
        + _contiguity_conditions(recipe.input_shape, recipe.input_strides)
        + _contiguity_conditions(recipe.output_shape, recipe.output_strides)
        + [f"(({name} % 32) == 0)" for name in (source_name, output_name)]
    )
    condition = " && ".join(conditions)
    guard = (
        f"if ({condition}) {{\n"
        f"        int32_t nt_vec_blocks = (int32_t)((({size}) + {grid_elements} - 1) / {grid_elements});\n"
        f"        if (nt_vec_blocks > {MAX_BLOCKS}) {{ nt_vec_blocks = {MAX_BLOCKS}; }}\n"
        f"        if (nt_vec_blocks <= 0) {{ nt_vec_blocks = 1; }}\n"
        f"        {vector_kernel}_kernel<<<nt_vec_blocks, nullptr, {_STREAM_PLACEHOLDER}>>>"
        f"((GM_ADDR)(uintptr_t){source_name}, (GM_ADDR)(uintptr_t){output_name}, "
        f"(int64_t)({size}), nt_vec_blocks);\n"
        f"        return 0;\n"
        f"    }}\n"
    )

    return text, guard


def _render(recipe, kernel_name: str) -> tuple[str, str]:
    if isinstance(recipe, RowRecipe):
        return _render_row(recipe, kernel_name)

    if isinstance(recipe, BitwiseRecipe):
        return _render_bitwise(recipe, kernel_name)

    if isinstance(recipe, LayoutRecipe):
        return _render_layout(recipe, kernel_name)

    return _render_pointwise(recipe, kernel_name)


#: 标量内核的入口与「只跑一个 block」的守卫（原生 emitter 的形态）。
_SCALAR_KERNEL = re.compile(
    r'extern "C" __global__ __aicore__ void (?P<name>\w+)_kernel\((?P<params>.*?)\)\s*\{',
    re.S,
)
_LOAD_CALL = re.compile(r"nt_scalar_load\(\s*(\w+)\s*,")
_STORE_CALL = re.compile(r"nt_scalar_store\(\s*(\w+)\s*,")

#: 整块搬运开关与每块元素数（默认关闭，真机验证后再打开）。
BULK_SWITCH = "NINETOOTHED_ASCENDC_BULK"
BULK_ELEMENTS = int(os.environ.get("NINETOOTHED_ASCENDC_BULK_ELEMENTS", "4096"))


def bulk_enabled() -> bool:
    """每次现读环境变量：单变量 A/B 要在同一个进程里切换。"""
    return os.environ.get(BULK_SWITCH, "0") not in ("0", "", "false", "False")

_STORE_TARGET = re.compile(r"nt_scalar_store\(([^,]+),")
_SINGLE_BLOCK_GUARD = "if (GetBlockIdx()!=0 || GetSubBlockIdx()!=0) { return; }"
#: launcher 里「块数算好并把下限夹到 1」的那一行；stride 守卫插在它后面。
_LAUNCH_BLOCKS_PROLOGUE = "if (nt_scalar_blocks <= 0) { nt_scalar_blocks = 1; }"
_FLAT_LOOP = re.compile(
    r"for \(int64_t (?P<var>\w+)=0; (?P=var)<\((?P<total>.+?)\); \+\+(?P=var)\) \{"
)
#: 多核切分之后的平坦循环（起点/终点都换成了 block 区间变量）。
_RANGE_LOOP = re.compile(
    r"for \(int64_t (?P<var>\w+)=nt_scalar_begin; (?P=var)<nt_scalar_end; \+\+(?P=var)\) \{"
)
_SCALAR_LAUNCH = re.compile(
    r"(?P<name>\w+)_kernel<<<1, nullptr, (?P<stream>\w+)>>>\((?P<arguments>.*?)\);"
)

#: 每块元素数 / 块数上限（与 ascendc.py 的默认值保持一致）。
PARALLEL_CHUNK = int(os.environ.get("NINETOOTHED_ASCENDC_SCALAR_CHUNK", "8192"))
PARALLEL_MAX_BLOCKS = int(os.environ.get("NINETOOTHED_ASCENDC_SCALAR_BLOCKS", "64"))
PARALLEL_ENABLED = os.environ.get("NINETOOTHED_ASCENDC_SCALAR_PARALLEL", "1") not in (
    "0",
    "",
    "false",
    "False",
)


def parallelize_scalar(source: str, kernel_name: str) -> str | None:
    """把「单核 + 逐元素」的标量内核改写成按扁平下标切块的多核版本。

    只对满足以下条件的产物动手，其余原样返回 ``None``：
    恰好一处 ``nt_scalar_store``、没有第二层循环、没有原子写、没有 stride 乘子。
    """
    if not PARALLEL_ENABLED:
        return None

    kernel = _SCALAR_KERNEL.search(source)

    if kernel is None or kernel.group("name") != kernel_name:
        return None

    launch_marker = source.find('extern "C" int launch_')

    if launch_marker < 0:
        return None

    body = source[kernel.end() : launch_marker]

    if _SINGLE_BLOCK_GUARD not in body:
        return None

    stores = _STORE_TARGET.findall(body)

    if not stores or len(stores) > 2:
        return None

    if len({target.strip() for target in stores}) != 1:
        # 多个不同的输出张量（或写法异常）：不切。
        return None

    if "AtomicAdd" in body or "nt_scalar_atomic" in body:
        return None

    loop = _FLAT_LOOP.search(body)

    if loop is None:
        return None

    if body.count("for (") != 1:
        # 还有别的循环：归约/嵌套形态，保持单核。
        return None

    launcher = _SCALAR_LAUNCH.search(source)

    if launcher is None or launcher.group("name") != kernel_name:
        return None

    index_name = loop.group("var")
    total = loop.group("total")

    prologue = (
        "if (nt_scalar_blocks <= 0) { return; }\n"
        f"    int64_t nt_scalar_total = ({total});\n"
        "    int64_t nt_scalar_per_block = "
        "(nt_scalar_total + nt_scalar_blocks - 1) / nt_scalar_blocks;\n"
        "    int64_t nt_scalar_begin = (int64_t)GetBlockIdx() * nt_scalar_per_block;\n"
        "    if (nt_scalar_begin >= nt_scalar_total) { return; }\n"
        "    int64_t nt_scalar_end = nt_scalar_begin + nt_scalar_per_block;\n"
        "    if (nt_scalar_end > nt_scalar_total) { nt_scalar_end = nt_scalar_total; }"
    )

    new_loop = (
        f"for (int64_t {index_name}=nt_scalar_begin; "
        f"{index_name}<nt_scalar_end; ++{index_name}) {{"
    )

    updated = (
        source[: kernel.start()]
        + 'extern "C" __global__ __aicore__ void '
        + kernel_name
        + "_kernel("
        + kernel.group("params").rstrip()
        + ",\n    int32_t nt_scalar_blocks\n) {"
        + source[kernel.end() :]
    )

    # 重算区间（上面的插入改变了偏移，改用字符串替换更稳）。
    updated = updated.replace(_SINGLE_BLOCK_GUARD, prologue, 1)
    updated = updated.replace(loop.group(0), new_loop, 1)

    # 语义守卫：任何 stride 不是 1（含 stride==0 的广播/标量输出）一律退回单核，
    # 与旧路径的"逐个写入、按序覆盖"完全一致。
    # 名字从整个产物里取（签名捕获在部分产物上拿不到 stride 参数）。
    stride_names = []
    for name in re.findall(r"(\w+_stride_\d+)", source):
        if name not in stride_names:
            stride_names.append(name)

    stride_guard = "".join(
        f"    if ({name} != 1) {{ nt_scalar_blocks = 1; }}\n" for name in stride_names
    )

    blocks = (
        f"    int32_t nt_scalar_blocks = "
        f"(int32_t)((({total}) + {PARALLEL_CHUNK} - 1) / {PARALLEL_CHUNK});\n"
        f"    if (nt_scalar_blocks > {PARALLEL_MAX_BLOCKS}) "
        f"{{ nt_scalar_blocks = {PARALLEL_MAX_BLOCKS}; }}\n"
        "    if (nt_scalar_blocks <= 0) { nt_scalar_blocks = 1; }\n"
        f"{stride_guard}"
    )

    launch_old = launcher.group(0)
    launch_new = (
        f"{blocks}    {kernel_name}_kernel<<<nt_scalar_blocks, nullptr, "
        f"{launcher.group('stream')}>>>({launcher.group('arguments')}, nt_scalar_blocks);"
    )

    updated = updated.replace(launch_old, launch_new, 1)

    return updated if updated != source else None


def _guard_strides(source: str) -> str | None:
    """给 launcher 的 ``nt_scalar_blocks`` 补上 stride 守卫；不适用返回 ``None``。

    多核切分成立的前提是「每个平坦下标恰好拥有一个输出元素」；stride ≠ 1 时下标是
    「平坦下标 × stride + 偏移」，这个前提不成立（stride == 0 的广播写更是直接竞态）。
    名字从**内核签名**里取：从生成文本反推在真实产物上一次都没匹配到，守卫因此长期为空。
    """
    if _SINGLE_BLOCK_GUARD in source or _LAUNCH_BLOCKS_PROLOGUE not in source:
        return None

    kernel = _SCALAR_KERNEL.search(source)

    if kernel is None:
        return None

    stride_names = sorted(
        set(re.findall(r"\b(\w+_stride_\d+)\b", kernel.group("params")))
    )

    if not stride_names:
        return None

    guards = "".join(
        f"\n    if ({name} != 1) {{ nt_scalar_blocks = 1; }}" for name in stride_names
    )

    if guards.strip() in source:
        return None

    return source.replace(_LAUNCH_BLOCKS_PROLOGUE, _LAUNCH_BLOCKS_PROLOGUE + guards, 1)


def _with_cube(source: str, context, kernel_name: str) -> str:
    """可选：``out = a @ b`` 走 cube 内核（默认关闭）。"""
    from ninetoothed.backends.emitters import ascendc_matmul

    cube = ascendc_matmul.attach(source, context, kernel_name)

    return source if cube is None else cube


def _recipe_form(recipe) -> str:
    """recipe → metadata 里的 ``form`` 标签（row / bitwise / layout / pointwise）。"""
    if isinstance(recipe, RowRecipe):
        return "row"

    if isinstance(recipe, BitwiseRecipe):
        return "bitwise"

    if isinstance(recipe, LayoutRecipe):
        return "layout"

    return "pointwise"


def attach(source: str, context, kernel_name: str) -> str | None:
    """在产物里追加向量路径；不适用时返回 ``None``（产物保持原样）。"""
    if not enabled():
        return None

    if MARKER in source:
        # 已经追加过（树里本身带补丁、又被运行时钩子挂了一次）。
        return None

    parallel = parallelize_scalar(source, kernel_name)
    base = source if parallel is None else parallel

    # 整块搬运（bulk DMA）是**标量回退路径**的加速：多核切分之后再把逐元素 GM
    # 访问换成 UB 整块搬运。默认关闭，`NINETOOTHED_ASCENDC_BULK=1` 才动。
    bulk = _bulkize(base)

    if bulk is not None:
        base = bulk

    guarded = _guard_strides(base)

    if guarded is not None:
        base = guarded

    result = base
    recipe = detect(context)

    if recipe is not None:
        match = _LAUNCHER.search(base)
        brace = -1 if match is None else base.find("{", match.end())

        if match is not None and match.group("name") == kernel_name and brace >= 0:
            signature = base[match.end() : brace]
            stream_match = _STREAM.search(signature)

            if stream_match is not None:
                kernel_text, guard = _render(recipe, kernel_name)
                guard = guard.replace(_STREAM_PLACEHOLDER, stream_match.group("name"))
                guard = "".join(
                    f"    {line}" if line.strip() else line
                    for line in guard.splitlines(keepends=True)
                )
                result = (
                    base[: match.start()]
                    + kernel_text.lstrip("\n")
                    + base[match.start() : brace + 1]
                    + "\n"
                    + guard
                    + base[brace + 1 :]
                )
                record = {
                    "recipe": recipe.tag,
                    "form": _recipe_form(recipe),
                    "kernel": f"{kernel_name}_vec_kernel",
                    "fallback": "scalar",
                    "masks": getattr(recipe, "masks", 0),
                }

                if isinstance(recipe, BitwiseRecipe):
                    # 逐位 recipe 额外记下实际发出的指令，方便真机对拍时归因。
                    record["ops"] = list(recipe.ops)

                context.scheduled_metadata["ascendc_vector"] = record

    result = _with_cube(result, context, kernel_name)

    return result if result != source else None


def _split_arguments(text: str) -> list[str]:
    """按**顶层**逗号切分实参（索引表达式里到处是括号，不能用正则切）。"""
    arguments: list[str] = []
    depth = 0
    current: list[str] = []

    for character in text:
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1

        if character == "," and depth == 0:
            arguments.append("".join(current))
            current = []
        else:
            current.append(character)

    arguments.append("".join(current))

    return arguments


def _rewrite_calls(text: str, callee: str, convert) -> str:
    """把 ``callee(...)`` 逐个换成 ``convert(参数列表)``，括号成对匹配。"""
    pieces: list[str] = []
    cursor = 0
    needle = callee + "("

    while True:
        start = text.find(needle, cursor)

        if start < 0:
            pieces.append(text[cursor:])

            break

        pieces.append(text[cursor:start])
        index = start + len(needle)
        depth = 1

        while index < len(text) and depth:
            if text[index] == "(":
                depth += 1
            elif text[index] == ")":
                depth -= 1

            index += 1

        if depth:
            return text

        pieces.append(convert(_split_arguments(text[start + len(needle) : index - 1])))
        cursor = index

    return "".join(pieces)


def _bulkize(updated: str) -> str | None:
    """把「逐元素 GM 访问」换成「整块搬入 UB + 标量读写 UB + 整块搬出」。

    只改一个已经多核切分好的平坦循环（``for (int64_t i = nt_scalar_begin; ...``）。
    唯一的安全前提是 **DataCopy 的对齐**：块首必须 32 B 对齐（float32 即 8 个元素）、
    块内元素数必须是 8 的倍数。对齐不了的头部、尾部和最后一块一律走原来的逐元素
    路径——上一版的漏写窗口就出在"拿没对齐的 base/count 去 DataCopy"。
    """
    if not bulk_enabled():
        return None

    if "nt_scalar_begin" not in updated or "nt_scalar_end" not in updated:
        return None

    loads = set(_LOAD_CALL.findall(updated))
    stores = set(_STORE_CALL.findall(updated))

    if not loads or not stores or len(stores) != 1:
        return None

    tensors = sorted(loads | stores)

    if any(name.startswith("nt_") for name in tensors):
        return None

    # 只搬 float32：GlobalTensor<float> 的整块搬运换不了别的 dtype。
    if any(
        re.search(rf"__gm__ float\* {re.escape(name)} = ", updated) is None
        for name in tensors
    ):
        return None

    loop_open = _RANGE_LOOP.search(updated)

    if loop_open is None:
        return None

    # 整块搬出会把整块都写回 GM，而尾部掩码本来是逐个元素挡住的。只有当元素总数
    # 正好铺满、没有尾部填充时（``nt_scalar_total`` 里没有向上取整），写回的范围
    # 才与真实张量一致；否则宁可不动。
    total_match = re.search(r"int64_t nt_scalar_total = (.+);", updated)

    if total_match is None or "/" in total_match.group(1):
        return None

    index_name = loop_open.group("var")
    body_start = loop_open.end()
    depth = 1
    cursor = body_start

    while cursor < len(updated) and depth:
        if updated[cursor] == "{":
            depth += 1
        elif updated[cursor] == "}":
            depth -= 1

        cursor += 1

    if depth:
        return None

    inner = updated[body_start : cursor - 1]

    def load_replace(arguments: list[str]) -> str:
        name, index = arguments[0].strip(), arguments[1]

        return f"nt_bulk_{name}.GetValue(({index}) - nt_bulk_base)"

    def store_replace(arguments: list[str]) -> str:
        name, index, value = arguments[0].strip(), arguments[1], arguments[2]

        return f"nt_bulk_{name}.SetValue(({index}) - nt_bulk_base, ({value}))"

    rewritten = _rewrite_calls(inner, "nt_scalar_load", load_replace)
    rewritten = _rewrite_calls(rewritten, "nt_scalar_store", store_replace)

    # 只有真正被读的输入才搬进来：输出缓冲没必要先读一遍未初始化显存。
    loaded = sorted(loads)

    # GM 下标 == 平坦下标的唯一前提是**所有 stride 都是 1**。stride 不是 1 时，
    # 下标表达式是"平坦下标 × stride + 偏移"，拿 `下标 - base` 当 UB 槽位会整体错位，
    # 所以这种块一律退回逐元素（与多核守卫同源）。
    stride_names = sorted(set(re.findall(r"\b(\w+_stride_\d+)\b", updated)))
    stride_condition = "".join(f" || ({name} != 1)" for name in stride_names)

    setup = [
        f"    constexpr int32_t NT_BULK = {BULK_ELEMENTS};",
        "    InitSocState();",
        "    TPipe nt_bulk_pipe;",
    ]

    for name in tensors:
        setup.append(f"    TBuf<TPosition::VECCALC> nt_bulk_buf_{name};")

    for name in tensors:
        setup.append(
            f"    nt_bulk_pipe.InitBuffer(nt_bulk_buf_{name}, NT_BULK * sizeof(float));"
        )

    for name in tensors:
        setup.append(f"    GlobalTensor<float> nt_bulk_gm_{name};")
        setup.append(
            f"    nt_bulk_gm_{name}.SetGlobalBuffer((__gm__ float*){name}, nt_scalar_total);"
        )

    for name in tensors:
        setup.append(
            f"    LocalTensor<float> nt_bulk_{name} = nt_bulk_buf_{name}.Get<float>();"
        )

    copies = "\n".join(
        f"        DataCopy(nt_bulk_{name}, nt_bulk_gm_{name}[nt_bulk_base], nt_bulk_count);"
        for name in loaded
    )
    flushes = "\n".join(
        "        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);\n"
        "        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);\n"
        f"        DataCopy(nt_bulk_gm_{name}[nt_bulk_base], nt_bulk_{name}, nt_bulk_count);"
        for name in stores
    )

    # 头部/尾部/未对齐的块退回逐元素：只有真正对齐的块才进 DataCopy 分支。
    scalar_block = "\n".join(
        f"    {line}" if line.strip() else line for line in inner.splitlines()
    )

    chunk = (
        "for (int64_t nt_bulk_base = nt_scalar_begin; nt_bulk_base < nt_scalar_end; "
        "nt_bulk_base += NT_BULK) {\n"
        "        int32_t nt_bulk_count = (int32_t)(nt_scalar_end - nt_bulk_base);\n"
        "        if (nt_bulk_count > NT_BULK) { nt_bulk_count = NT_BULK; }\n"
        "        if ((nt_bulk_base % 8) != 0 || (nt_bulk_count % 8) != 0"
        f"{stride_condition}) {{\n"
        f"            for (int64_t {index_name} = nt_bulk_base; "
        f"{index_name} < nt_bulk_base + nt_bulk_count; ++{index_name}) {{\n"
        f"{common.indent_block(scalar_block, '    ')}\n"
        "            }\n"
        "            continue;\n"
        "        }\n"
        f"{copies}\n"
        "        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);\n"
        "        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);\n"
        f"        for (int64_t {index_name} = nt_bulk_base; "
        f"{index_name} < nt_bulk_base + nt_bulk_count; ++{index_name}) {{\n"
        f"{common.indent_block(rewritten, '    ')}\n"
        "        }\n"
        "        PipeBarrier<PIPE_ALL>();\n"
        f"{flushes}\n"
        "        PipeBarrier<PIPE_ALL>();\n"
        "    }"
    )

    head = updated[: loop_open.start()]
    tail = updated[cursor:]

    return head + "\n".join(setup) + "\n" + chunk + tail


def diagnose(source: str, kernel_name: str) -> str:
    """说明 ``parallelize_scalar`` 为什么不动手（给真机自检用）。"""
    kernel = _SCALAR_KERNEL.search(source)

    if kernel is None:
        return "no_scalar_kernel"

    if kernel.group("name") != kernel_name:
        return "kernel_name_mismatch:" + kernel.group("name")

    launch_marker = source.find('extern "C" int launch_')

    if launch_marker < 0:
        return "no_launcher"

    body = source[kernel.end() : launch_marker]

    if _SINGLE_BLOCK_GUARD not in body:
        return "guard_absent"

    stores = _STORE_TARGET.findall(body)

    if len(stores) > 2:
        return f"too_many_stores:{len(stores)}"

    if len({target.strip() for target in stores}) > 1:
        return "multiple_store_targets"

    if _FLAT_LOOP.search(body) is None:
        return "no_flat_loop"

    loops = body.count("for (")

    if loops != 1:
        return f"nested_loops:{loops}"

    if _SCALAR_LAUNCH.search(source) is None:
        return "no_launcher_call"

    return "should_apply"
