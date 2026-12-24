from __future__ import annotations

"""AscendC 行归一化融合 recipe：``add + layer_norm + 收尾`` 一个核出结果。

真机结论（2026-12-10，910B2）：同一语义已验证 ``bad=0``、``max_abs=9.537e-07``
（4096x256，add+layer_norm+clamp，对 numpy 参考）。验证确认三处必须写法：

1. 逐行同步：4 行批量只用于搬运；每行三段计算各自 ``V_S``/``S_V``，共用 EVENT_ID0 顺序使用；
2. Newton 精修：``Rsqrt`` 是近似指令（相对误差约 1e-3），必须迭代两次
   ``y = y * (1.5f - 0.5f * var * y * y)``；aicore 不支持 double；
3. 写回前 ``V_MTE3``：``DataCopy`` 到 GM 之前要有 SetFlag/WaitFlag<HardEvent::V_MTE3>。

性能：逐行同步版 79.2 us，torch 三核（add+layer_norm+clamp）51.0 us，仍是 0.64x；
要靠批内共享同步才可能反超，待移植。

生成器当前仍未移植上述三处（因此默认关闭，且不接入默认路径时不要打开）。
"""



import math
import os
import re

_normalize_dtype = None  # 由 quality 模块提供时再取，避免循环依赖


SWITCH = "NINETOOTHED_ASCENDC_ROWNORM"

#: 通用（符号形状）recipe 的独立开关，**默认关闭**。
#:
#: 理由与 classic 路径当初始默认关闭的理由相同：classic 之所以改成默认打开，是因为
#: 2026-12-10 在 910B2 上验过 ``bad=0``/``max_abs=9.537e-07``；通用路径目前只做过
#: CPU 侧源码生成与结构自检（本机自检，无真机数字），所以必须显式打开：
#: ``NINETOOTHED_ASCENDC_ROWNORM_GENERIC=1``。
GENERIC_SWITCH = "NINETOOTHED_ASCENDC_ROWNORM_GENERIC"

#: ``erf``（gelu 收尾）的独立开关，**默认关闭**，且只有通用路径打开时才可能生效。
#:
#: 打开后 ``math.erf`` 走 ``erf(u) ≈ tanh(P(u))`` 的多项式近似（纯 ``Exp/Div``），
#: 本机 float32 模拟的端到端最大绝对误差 6.7e-6（|x|≤40，见 ``tmp/erf_choose.py``），
#: 低于语料 spec 自己的 ``atol=rtol=1e-4``；但它终究是**近似**，所以默认不发。
ERF_SWITCH = "NINETOOTHED_ASCENDC_ROWNORM_ERF"

#: erf ≈ tanh(P(u)) 的奇多项式系数（u, u^3, u^5, u^7, u^9），对 atanh(erf(u)) 加权最小二乘拟合。
ERF_COEFFICIENTS = (
    1.128359534851342,
    0.10292498992532602,
    -0.0004864089424471245,
    -0.0004194993655151774,
    3.278004274398505e-05,
)

#: 多项式结果（tanh 的自变量）钳位：挡住 Exp 溢出，同时让 |u| 大时精确饱和到 ±1。
ERF_LIMIT = 15.0

ROWS_PER_BATCH = 4
MAX_COLS = 512
MAX_BLOCKS = 64
MARKER = "// nt-row-norm-recipe:"

_LAUNCHER = re.compile(r'extern\s+"C"\s+int\s+launch_(?P<name>\w+)\s*\(')
_STREAM = re.compile(r"aclrtStream\s+(?P<name>\w+)")

EPILOGUES = ("identity", "abs", "relu", "clamp")


def enabled() -> bool:
    return os.environ.get(SWITCH, "1") not in ("0", "", "false", "False")


def generic_enabled() -> bool:
    """通用（符号形状）路径是否打开；默认 **关**（真机未验证）。"""
    if not enabled():
        return False

    return os.environ.get(GENERIC_SWITCH, "0") not in ("0", "", "false", "False")


def erf_enabled() -> bool:
    """``erf``（gelu）近似通道是否打开；默认 **关**，且依赖通用路径。"""
    if not generic_enabled():
        return False

    return os.environ.get(ERF_SWITCH, "0") not in ("0", "", "false", "False")


def _dtype_of(info) -> str:
    try:
        from ninetoothed.backends.emitters.ssa import normalize_dtype

        return normalize_dtype(info.dtype)
    except Exception:  # noqa: BLE001
        return str(info.dtype)


def _literal(operation) -> float | None:
    try:
        return float(str(operation.attrs.get("value")))
    except (TypeError, ValueError):
        return None


def _static(text) -> int | None:
    try:
        return int(str(text))
    except (TypeError, ValueError):
        return None


def _view_broadcast(context, name) -> str | None:
    operation = context.operations.get(name)

    if operation is None or operation.opcode != "tensor.view":
        return None

    if str(operation.attrs.get("subscript")) != "(:, None)":
        return None

    return operation.operands[0] if operation.operands else None


def _divided_by_columns(context, operation, collected=None):
    """``x / k`` 或 ``x * (1/k)`` -> 分子名；把 k 收进 collected。

    符号除数（如语料里的 hidden）无法静态判定，记为 None，由最终守卫核对列宽。
    """
    if operation is None or operation.opcode not in {"arith.div", "arith.mul"}:
        return None

    if len(operation.operands) != 2:
        return None

    left, right = operation.operands

    for value, constant_name in ((left, right), (right, left)):
        constant = context.operations.get(constant_name)

        if constant is None or constant.opcode != "arith.constant":
            if constant_name not in context.variables:
                if collected is not None:
                    collected.append(None)

                return value

            continue

        number = _literal(constant)

        if number is None:
            continue

        if operation.opcode == "arith.div":
            if collected is not None:
                collected.append(number)

            return value

        if abs(number) > 1e-12:
            if collected is not None:
                collected.append(1.0 / number)

            return value

    return None


def _strip_epilogue(context, name):
    """→ (epilogue, 内层值, 参数)；认不出返回 ``None``。"""
    operation = context.operations.get(name)

    if operation is None:
        return None

    if operation.opcode == "math.abs" and operation.operands:
        return "abs", operation.operands[0], ()

    if operation.opcode == "arith.maximum" and len(operation.operands) == 2:
        left, right = operation.operands
        for value, constant in ((left, right), (right, left)):
            operation_right = context.operations.get(constant)

            if operation_right is None or operation_right.opcode != "arith.constant":
                continue

            number = _literal(operation_right)

            if number is None:
                continue

            if number == 0.0:
                return "relu", value, ()

            return "clamp", value, (number, None)

    if operation.opcode == "arith.minimum" and len(operation.operands) == 2:
        left, right = operation.operands
        inner = _strip_epilogue(context, left)

        if inner is not None and inner[0] == "clamp" and inner[2][1] is None:
            operation_right = context.operations.get(right)

            if operation_right is not None and operation_right.opcode == "arith.constant":
                number = _literal(operation_right)

                if number is not None:
                    return "clamp", inner[1], (inner[2][0], number)

    return None


def detect(context):
    """→ recipe 或 ``None``。

    两级识别面，先窄后宽：

    1. **classic**：形状在 IR 里是数字字面量（老树 / 固定形状特化），列宽静态可比，
       收尾只认 identity/abs/relu/clamp。这条路径的产物文本被
       ``tests/test_ascendc_rownorm.py`` 逐字锁住，所以原样保留。
    2. **generic**：形状是**符号**（语料里的 ``layer_norm`` / ``add_rms_norm`` 全是这种，
       列宽就是 ``hidden`` 这个运行期标量），列宽改从排布块宽 ``context.axes[-1]`` 取，
       几何关系改由 launcher 守卫在运行时核对；收尾改成**按 IR 表达式逐条翻译**，
       于是 22 个 ``add_layer_norm_*`` / 21 个 ``add_rms_norm_*`` 共用同一个模板。
    """
    classic = _detect_classic(context)

    if classic is not None:
        classic["form"] = "classic"

        return classic

    if not generic_enabled():
        return None

    return _detect_generic(context)


def _detect_classic(context):
    if len(context.outputs) != 1 or len(context.stores) != 1:
        return None

    output_name = context.outputs[0]
    output = context.tensors.get(output_name)

    if output is None or output.ndim != 2 or _dtype_of(output) != "float32":
        return None

    store = context.stores[0]

    if store.operands[1] != output_name:
        return None

    divisors = []

    epilogue = _strip_epilogue(context, store.operands[0])

    if epilogue is None:
        return None

    kind, value_name, parameters = epilogue
    low, high = (parameters + (None, None))[:2] if kind == "clamp" else (None, None)

    # value = add(mul(mul(centered, rsqrt), gamma), beta)
    value = context.operations.get(value_name)

    if value is None or value.opcode != "arith.add" or len(value.operands) != 2:
        return None

    scaled, beta_name = value.operands
    scaled_op = context.operations.get(scaled)

    if scaled_op is None or scaled_op.opcode != "arith.mul" or len(scaled_op.operands) != 2:
        return None

    normalised, gamma_name = scaled_op.operands

    if gamma_name not in context.variables or beta_name not in context.variables:
        return None

    normalised_op = context.operations.get(normalised)

    if normalised_op is None or normalised_op.opcode != "arith.mul":
        return None

    centered_name, rsqrt_name = normalised_op.operands
    rsqrt_op = context.operations.get(rsqrt_name)

    if rsqrt_op is None or rsqrt_op.opcode != "math.rsqrt" or not rsqrt_op.operands:
        return None

    add_eps = context.operations.get(rsqrt_op.operands[0])

    if add_eps is None or add_eps.opcode != "arith.add" or len(add_eps.operands) != 2:
        return None

    variance_scaled, epsilon_name = add_eps.operands
    epsilon_op = context.operations.get(epsilon_name)

    if epsilon_op is None or epsilon_op.opcode != "arith.constant":
        return None

    epsilon = _literal(epsilon_op)

    if epsilon is None:
        return None

    # var = sum(c*c, 1) / hidden
    squared_sum = _divided_by_columns(
        context,
        context.operations.get(_view_broadcast(context, variance_scaled) or ""),
        divisors,
    )

    if squared_sum is None:
        return None
    squared = context.operations.get(squared_sum)

    if squared is None or squared.opcode != "reduce.sum":
        return None

    squared_product = context.operations.get(squared.operands[0])

    if squared_product is None or squared_product.opcode != "arith.mul":
        return None

    if squared_product.operands[0] != centered_name or squared_product.operands[1] != centered_name:
        return None

    # centered = y - mean[:, None]
    centered_op = context.operations.get(centered_name)

    if centered_op is None or centered_op.opcode != "arith.sub":
        return None

    y_name, mean_view = centered_op.operands

    if _view_broadcast(context, mean_view) is None:
        return None

    mean_sum_name = _divided_by_columns(
        context,
        context.operations.get(_view_broadcast(context, mean_view)),
        divisors,
    )

    if mean_sum_name is None:
        return None

    mean_sum = context.operations.get(mean_sum_name)

    if mean_sum is None or mean_sum.opcode != "reduce.sum" or mean_sum.operands[0] != y_name:
        return None

    # y = x (+ residual)
    y_op = context.operations.get(y_name)
    inputs = [name for name in context.variables if name not in {gamma_name, beta_name}]
    residual = None

    if y_name in inputs:
        x_name = y_name
    elif y_op is not None and y_op.opcode == "arith.add" and len(y_op.operands) == 2:
        x_name, residual = y_op.operands

        if x_name not in context.variables or residual not in context.variables:
            return None
    else:
        return None

    x = context.tensors.get(x_name)

    if x is None or x.ndim != 2 or _dtype_of(x) != "float32":
        return None

    rows, cols = (str(axis) for axis in x.source_shape)
    columns = _static(cols)

    if columns is None or columns <= 0 or columns > MAX_COLS or columns % 8 != 0:
        return None

    for divisor in divisors:
        if divisor is not None and abs(divisor - columns) > 1e-9:
            return None

    if str(x.source_strides[-1]) not in {"1"} and _static(x.source_strides[-1]) != 1:
        symbolic = _static(x.source_strides[-1]) is None

        if not symbolic:
            return None

    gamma = context.tensors.get(gamma_name)
    beta = context.tensors.get(beta_name)

    if gamma is None or beta is None:
        return None

    # gamma/beta 在排布里被 expand 成 (rows, cols) 的视图，但源形状仍是 1D。
    if len(gamma.source_shape) != 1 or len(beta.source_shape) != 1:
        return None

    if _static(gamma.source_shape[0]) not in (None, columns):
        return None

    if _static(beta.source_shape[0]) not in (None, columns):
        return None

    return {
        "kind": kind,
        "low": low,
        "high": high,
        "epsilon": epsilon,
        "input": x_name,
        "residual": residual,
        "gamma": gamma_name,
        "beta": beta_name,
        "output": output_name,
        "rows": rows,
        "cols": cols,
        "columns": columns,
        "input_strides": tuple(str(item) for item in x.source_strides),
        "output_strides": tuple(str(item) for item in output.source_strides),
    }


"""rownorm 的产物生成：add + layer_norm + 收尾，一个向量核出结果。

每 block 吃若干行，4 行一批：搬 x/residual → 加 → 行均值 → 中心化 → 平方和 → 方差
→ 标量 rsqrt → 归一化 → gamma/beta → 收尾 → 一次写回。
"""

import re

_LAUNCHER = re.compile(r'extern\s+"C"\s+int\s+launch_(?P<name>\w+)\s*\(')
_STREAM = re.compile(r"aclrtStream\s+(?P<name>\w+)")


def _epilogue_lines(recipe) -> str:
    kind = recipe["kind"]

    if kind == "identity":
        return ""
    if kind == "abs":
        return "            Abs(nt_norm[i], nt_norm[i], NT_COLS);\n"
    if kind == "relu":
        return "            Maxs(nt_norm[i], nt_norm[i], 0.0f, NT_COLS);\n"
    if kind == "clamp":
        low = recipe["low"]
        high = recipe["high"]

        return (
            f"            Maxs(nt_norm[i], nt_norm[i], {low!r}f, NT_COLS);\n"
            f"            Mins(nt_norm[i], nt_norm[i], {high!r}f, NT_COLS);\n"
        )

    return ""


KERNEL_TEMPLATE = """
// ---- AscendC 行归一化融合 recipe（NineToothed 追加）：add + layer_norm + @KIND@ ----
// nt-row-norm-recipe: @KIND@
// 每批 @ROWS_PER_BATCH@ 行只批量搬运；计算段逐行同步（V_S / S_V 顺序使用 EVENT_ID0）。
constexpr int32_t NT_RN_BATCH = @ROWS_PER_BATCH@;

extern "C" __global__ __vector__ void @KERNEL@_kernel(
    GM_ADDR @INPUT@,
@RESIDUAL_PARAM@    GM_ADDR @GAMMA@,
    GM_ADDR @BETA@,
    GM_ADDR @OUTPUT@,
    int64_t nt_rows
) {
    constexpr int32_t NT_COLS = @COLUMNS@;
    constexpr float NT_EPS = @EPSILON@f;
    if (nt_rows <= 0) { return; }

    int32_t nt_blocks = GetBlockNum();
    int64_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int64_t nt_begin = (int64_t)GetBlockIdx() * nt_per_block;
    if (nt_begin >= nt_rows) { return; }
    int64_t nt_end = nt_begin + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
    TBuf<TPosition::VECCALC> nt_y_bufs[NT_RN_BATCH];
    TBuf<TPosition::VECCALC> nt_res_bufs[NT_RN_BATCH];
    TBuf<TPosition::VECCALC> nt_sq_bufs[NT_RN_BATCH];
    TBuf<TPosition::VECCALC> nt_norm_bufs[NT_RN_BATCH];
    TBuf<TPosition::VECCALC> nt_red_bufs[NT_RN_BATCH];
    TBuf<TPosition::VECCALC> nt_inv_bufs[NT_RN_BATCH];
    TBuf<TPosition::VECCALC> nt_work_bufs[NT_RN_BATCH];
    TBuf<TPosition::VECCALC> nt_gamma_buf;
    TBuf<TPosition::VECCALC> nt_beta_buf;

    LocalTensor<float> nt_y[NT_RN_BATCH];
    LocalTensor<float> nt_res[NT_RN_BATCH];
    LocalTensor<float> nt_sq[NT_RN_BATCH];
    LocalTensor<float> nt_norm[NT_RN_BATCH];
    LocalTensor<float> nt_red[NT_RN_BATCH];
    LocalTensor<float> nt_inv[NT_RN_BATCH];
    LocalTensor<float> nt_work[NT_RN_BATCH];

    for (int32_t i = 0; i < NT_RN_BATCH; ++i) {
        pipe.InitBuffer(nt_y_bufs[i], NT_COLS * sizeof(float));
        pipe.InitBuffer(nt_res_bufs[i], NT_COLS * sizeof(float));
        pipe.InitBuffer(nt_sq_bufs[i], NT_COLS * sizeof(float));
        pipe.InitBuffer(nt_norm_bufs[i], NT_COLS * sizeof(float));
        pipe.InitBuffer(nt_red_bufs[i], 32);
        pipe.InitBuffer(nt_inv_bufs[i], 32);
        pipe.InitBuffer(nt_work_bufs[i], NT_COLS * sizeof(float));
        nt_y[i] = nt_y_bufs[i].Get<float>();
        nt_res[i] = nt_res_bufs[i].Get<float>();
        nt_sq[i] = nt_sq_bufs[i].Get<float>();
        nt_norm[i] = nt_norm_bufs[i].Get<float>();
        nt_red[i] = nt_red_bufs[i].Get<float>();
        nt_inv[i] = nt_inv_bufs[i].Get<float>();
        nt_work[i] = nt_work_bufs[i].Get<float>();
    }

    pipe.InitBuffer(nt_gamma_buf, NT_COLS * sizeof(float));
    pipe.InitBuffer(nt_beta_buf, NT_COLS * sizeof(float));
    LocalTensor<float> nt_gamma = nt_gamma_buf.Get<float>();
    LocalTensor<float> nt_beta = nt_beta_buf.Get<float>();

    GlobalTensor<float> nt_x_gm;
    GlobalTensor<float> nt_gamma_gm;
    GlobalTensor<float> nt_beta_gm;
    GlobalTensor<float> nt_out_gm;
    GlobalTensor<float> nt_residual_gm;
    nt_x_gm.SetGlobalBuffer((__gm__ float*)@INPUT@, nt_rows * NT_COLS);
    nt_gamma_gm.SetGlobalBuffer((__gm__ float*)@GAMMA@, NT_COLS);
    nt_beta_gm.SetGlobalBuffer((__gm__ float*)@BETA@, NT_COLS);
    nt_out_gm.SetGlobalBuffer((__gm__ float*)@OUTPUT@, nt_rows * NT_COLS);
@RESIDUAL_GLOBAL@
    DataCopy(nt_gamma, nt_gamma_gm[0], NT_COLS);
    DataCopy(nt_beta, nt_beta_gm[0], NT_COLS);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (int64_t row = nt_begin; row < nt_end; row += NT_RN_BATCH) {
        for (int32_t i = 0; i < NT_RN_BATCH; ++i) {
            if (row + i < nt_end) { DataCopy(nt_y[i], nt_x_gm[(row + i) * NT_COLS], NT_COLS); }
@LOAD_RESIDUAL@        }

        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t i = 0; i < NT_RN_BATCH; ++i) {
            if (row + i >= nt_end) { break; }

@ADD_RESIDUAL@            PipeBarrier<PIPE_V>();
            ReduceSum(nt_red[i], nt_y[i], nt_work[i], NT_COLS);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            float nt_mean = *(__ubuf__ float*)nt_red[i].GetPhyAddr() / (float)NT_COLS;
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);

            Adds(nt_y[i], nt_y[i], -nt_mean, NT_COLS);
            Mul(nt_sq[i], nt_y[i], nt_y[i], NT_COLS);
            PipeBarrier<PIPE_V>();
            ReduceSum(nt_red[i], nt_sq[i], nt_work[i], NT_COLS);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            float nt_variance = *(__ubuf__ float*)nt_red[i].GetPhyAddr() / (float)NT_COLS + NT_EPS;
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);

            Duplicate(nt_inv[i], nt_variance, 8);
            Rsqrt(nt_inv[i], nt_inv[i], 8);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);

            // Rsqrt 近似：两次 Newton 迭代把相对误差压到 1e-6 量级（aicore 无 double）。
            float nt_scale = *(__ubuf__ float*)nt_inv[i].GetPhyAddr();
            nt_scale = nt_scale * (1.5f - 0.5f * nt_variance * nt_scale * nt_scale);
            nt_scale = nt_scale * (1.5f - 0.5f * nt_variance * nt_scale * nt_scale);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);

            Muls(nt_norm[i], nt_y[i], nt_scale, NT_COLS);
            Mul(nt_norm[i], nt_norm[i], nt_gamma, NT_COLS);
            Add(nt_norm[i], nt_norm[i], nt_beta, NT_COLS);
@EPILOGUE@            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(nt_out_gm[(row + i) * NT_COLS], nt_norm[i], NT_COLS);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
"""


def _epilogue_lines(recipe) -> str:
    kind = recipe["kind"]

    if kind == "identity":
        return ""
    if kind == "abs":
        return "            Abs(nt_norm[i], nt_norm[i], NT_COLS);\n"
    if kind == "relu":
        return "            Maxs(nt_norm[i], nt_norm[i], 0.0f, NT_COLS);\n"
    if kind == "clamp":
        return (
            f"            Maxs(nt_norm[i], nt_norm[i], {recipe['low']!r}f, NT_COLS);\n"
            f"            Mins(nt_norm[i], nt_norm[i], {recipe['high']!r}f, NT_COLS);\n"
        )

    return ""


def _render(recipe, kernel_name: str, rows_per_batch: int, max_cols: int, max_blocks: int):
    kernel = f"{kernel_name}_rownorm"
    columns = recipe["columns"]
    rows, cols = recipe["rows"], recipe["cols"]
    residual = recipe["residual"]

    text = KERNEL_TEMPLATE
    text = text.replace("@KIND@", recipe["kind"])
    text = text.replace("@ROWS_PER_BATCH@", str(rows_per_batch))
    text = text.replace("@COLUMNS@", str(columns))
    text = text.replace("@EPSILON@", repr(recipe["epsilon"]))
    text = text.replace("@KERNEL@", kernel)
    text = text.replace("@INPUT@", recipe["input"])
    text = text.replace("@GAMMA@", recipe["gamma"])
    text = text.replace("@BETA@", recipe["beta"])
    text = text.replace("@OUTPUT@", recipe["output"])
    text = text.replace("@RESIDUAL_PARAM@", "    GM_ADDR residual,\n" if residual else "")
    text = text.replace(
        "@RESIDUAL_GLOBAL@",
        f"    nt_residual_gm.SetGlobalBuffer((__gm__ float*){residual}, nt_rows * NT_COLS);\n"
        if residual
        else "",
    )
    text = text.replace(
        "@LOAD_RESIDUAL@",
        "            if (row + i < nt_end) { DataCopy(nt_res[i], nt_residual_gm[(row + i) * NT_COLS], NT_COLS); }\n"
        if residual
        else "",
    )
    text = text.replace(
        "@ADD_RESIDUAL@",
        "            Add(nt_y[i], nt_y[i], nt_res[i], NT_COLS);\n" if residual else "",
    )
    text = text.replace("@EPILOGUE@", _epilogue_lines(recipe))

    conditions = [
        f"({rows}) > 0",
        f"({cols}) == ({columns})",
        f"({columns}) % 8 == 0",
        f"({columns}) <= {max_cols}",
    ]
    strides = [s for s in (*recipe["input_strides"], *recipe["output_strides"]) if s]
    conditions += [f"({s}) == 1" for s in strides]
    condition = " && ".join(conditions)
    residual_argument = "(GM_ADDR)(uintptr_t)residual, " if residual else ""

    guard = (
        "if (" + condition + ") {\n"
        f"        int32_t nt_blocks = (int32_t)((({rows}) + {rows_per_batch} - 1) / {rows_per_batch});\n"
        f"        if (nt_blocks > {max_blocks}) {{ nt_blocks = {max_blocks}; }}\n"
        "        if (nt_blocks <= 0) { nt_blocks = 1; }\n"
        f"        {kernel}_kernel<<<nt_blocks, nullptr, {{stream}}>>>("
        f"(GM_ADDR)(uintptr_t){recipe['input']}, {residual_argument}"
        f"(GM_ADDR)(uintptr_t){recipe['gamma']}, (GM_ADDR)(uintptr_t){recipe['beta']}, "
        f"(GM_ADDR)(uintptr_t){recipe['output']}, (int64_t)({rows}));\n"
        "        return 0;\n"
        "    }\n"
    )

    return text, guard


def attach(source: str, context, kernel_name: str) -> str | None:
    

    if not enabled() or MARKER in source:
        return None

    recipe = detect(context)

    if recipe is None:
        return None

    match = _LAUNCHER.search(source)

    if match is None or match.group("name") != kernel_name:
        return None

    brace = source.find("{", match.end())

    if brace < 0:
        return None

    stream_match = _STREAM.search(source[match.end() : brace])

    if stream_match is None:
        return None

    if recipe.get("form") == "generic":
        kernel_text, guard = _render_generic(recipe, kernel_name)
    else:
        kernel_text, guard = _render(
            recipe, kernel_name, ROWS_PER_BATCH, MAX_COLS, MAX_BLOCKS
        )
    guard = guard.replace("{stream}", stream_match.group("name"))
    guard = "".join(
        f"    {line}" if line.strip() else line for line in guard.splitlines(keepends=True)
    )

    tag = recipe.get("tag") or recipe["kind"]
    context.scheduled_metadata["ascendc_rownorm"] = {
        "recipe": f"row-norm-{tag}",
        "columns": recipe["columns"],
        "residual": recipe["residual"] is not None,
        "epsilon": recipe["epsilon"],
        "form": recipe.get("form", "classic"),
    }

    return (
        source[: match.start()]
        + kernel_text.lstrip("\n")
        + source[match.start() : brace + 1]
        + "\n"
        + guard
        + source[brace + 1 :]
    )


# ---------------------------------------------------------------------------
# 通用（符号形状）行归一 recipe
# ---------------------------------------------------------------------------
#
# 语料里的 ``layer_norm`` / ``rms_norm`` / ``add_layer_norm_*`` / ``add_rms_norm_*`` 全都写成
# ``x.tile((1, hidden.value))``，而 ``hidden`` 是**运行期标量**，于是 IR 里行宽是一串符号
# 表达式而不是数字字面量。classic 路径用 ``_static(cols)`` 取列宽，在这些算子上恒为
# ``None``，整族因此掉回标量内核、被质量闸门判 ``degenerate``。
#
# 这一段的三处放宽：
#
# 1. 列宽改从**排布块宽** ``context.axes[-1]`` 取——它才是"一块铺开多少列"，而且是静态的；
# 2. 行宽 / stride / 仿射表长度的几何关系改成 launcher 里的**运行时守卫**（符号全部取自
#    ``shape_params``，与守卫同一份，不会引用未定义变量）；
# 3. 收尾（relu / clamp / tanh / silu / softplus / … 共 19 种）不再逐个枚举，而是把
#    ``store`` 值到归一骨架之间的 SSA 表达式**逐条翻译**成向量指令。于是"同一模板换
#    epilogue"这一族被一个模板整体覆盖。

#: 通用 recipe 的列宽上界（UB 里要放 y/sq/work/norm + 收尾临时 + 仿射表）。
MAX_GENERIC_COLS = 512

#: 每个 block 负责的行数上限；网格数还要按 MAX_BLOCKS 夹一次。
GENERIC_ROWS_PER_BLOCK = 1

#: 收尾表达式允许的临时缓冲数（每个 NT_COLS 个 float）。``tanh`` 那种
#: ``(exp(2v) - 1) / (exp(2v) + 1)`` 要 4 张，``gelu`` 的 erf 近似要 8 张，留点余量。
EPILOGUE_MAX_TEMPS = 10

#: BFS 找归一骨架时最多访问多少个节点（fail-closed 的护栏）。
SEARCH_LIMIT = 96

_VIEW_SUBSCRIPT = "(:, None)"

#: 收尾一元指令白名单：SSA opcode → AscendC 指令。
_UNARY_LANES = {
    "math.abs": "Abs",
    "math.exp": "Exp",
    "math.log": "Ln",
    "math.sqrt": "Sqrt",
}

#: 收尾二元指令表：opcode → (张量-张量, 张量-标量, 是否交换律)。
_BINARY_LANES = {
    "arith.add": ("Add", "Adds", True),
    "arith.mul": ("Mul", "Muls", True),
    "arith.maximum": ("Max", "Maxs", True),
    "arith.minimum": ("Min", "Mins", True),
    "arith.sub": ("Sub", None, False),
    "arith.div": ("Div", None, False),
}

_CMP_MODES = {
    "cmp.lt": "LT",
    "cmp.le": "LE",
    "cmp.gt": "GT",
    "cmp.ge": "GE",
    "cmp.eq": "EQ",
    "cmp.ne": "NE",
}

_FLIP_MODE = {"GT": "LT", "GE": "LE", "LT": "GT", "LE": "GE", "EQ": "EQ", "NE": "NE"}

_SELECT_OPS = frozenset({"select.where", "arith.select"})

_PAD = "        "


class _EpilogueUnsupported(Exception):
    """该收尾表达式不在向量化范围内（fail-closed）。"""


def _c_float(value: float) -> str:
    """Python 浮点 → 带 ``f`` 后缀的 C++ 字面量（aicore 没有 double）。"""
    text = repr(float(value))

    if text in {"inf", "-inf", "nan"}:
        raise ValueError(text)

    if "e" in text or "E" in text:
        return f"{text}f"

    if "." not in text:
        return f"{text}.0f"

    return f"{text}f"


def _strip_view(context, name):
    """``tensor.view(:, None)`` → 内层名；不是就原样返回。"""
    operation = context.operations.get(name)

    if operation is not None and operation.opcode == "tensor.view" and operation.operands:
        if str(operation.attrs.get("subscript")) == _VIEW_SUBSCRIPT:
            return operation.operands[0]

    return name


def _strip_cast(context, name):
    """``tensor.cast`` 链 → 内层名（``x.to(ntl.float32)`` 会留下这个节点）。

    只在**源 dtype 就是 float32** 时有意义；调用方随后会用 ``_dtype_of`` 复核，
    bf16/fp16 输入不会被误当成 float32 指针。
    """
    for _ in range(4):
        operation = context.operations.get(name)

        if operation is None or operation.opcode != "tensor.cast" or len(operation.operands) != 1:
            return name

        name = operation.operands[0]

    return name


def _expanded_leaf(context, name):
    """``gamma[None, :].expand`` / ``weight.tile((n,)).expand`` 那种仿射表 → tensor info。

    两种排布都要认：``add_layer_norm_*`` 是"2D 视图 + 1D 源"，``layer_norm`` / ``rms_norm``
    是"1D tile + expand"，区别只在 ``ndim``，判据统一为"源形状只有 1 维"。
    """
    if context.operations.get(name) is not None:
        return None

    info = context.tensors.get(name)

    if info is None or len(info.source_shape) != 1:
        return None

    return info


def _row_tensor(context, name):
    """真正的 2D 行张量（不是符号 op、不是 expand 出来的仿射表）。"""
    if context.operations.get(name) is not None:
        return False

    info = context.tensors.get(name)

    return info is not None and info.ndim == 2 and len(info.source_shape) == 2


def _same_count(context, left, right) -> bool:
    if left is None or right is None:
        return False

    if left == right:
        return True

    left_operation = context.operations.get(left)
    right_operation = context.operations.get(right)

    if left_operation is None or right_operation is None:
        return False

    if left_operation.opcode != "arith.constant" or right_operation.opcode != "arith.constant":
        return False

    left_value = _literal(left_operation)
    right_value = _literal(right_operation)

    if left_value is None or right_value is None:
        return False

    return abs(left_value - right_value) <= 1e-9


def _parse_mean(context, name):
    """``sum(v, axis=1) / count``（外层可能包一层 view）→ ``(被归约的 v, count)``。"""
    operation = context.operations.get(_strip_view(context, name))

    if operation is None or operation.opcode != "arith.div" or len(operation.operands) != 2:
        return None, None

    total, count = operation.operands
    reduction = context.operations.get(total)

    if reduction is None or reduction.opcode != "reduce.sum":
        return None, None

    if len(reduction.operands) != 1 or str(reduction.attrs.get("axis")) != "1":
        return None, None

    return reduction.operands[0], count


def _parse_rstd(context, name):
    """``rsqrt(sum(v * v, 1) / count + eps)`` → ``(v, count, eps)``。"""
    operation = context.operations.get(_strip_view(context, name))

    if operation is None or operation.opcode != "math.rsqrt" or len(operation.operands) != 1:
        return None

    add = context.operations.get(_strip_view(context, operation.operands[0]))

    if add is None or add.opcode != "arith.add" or len(add.operands) != 2:
        return None

    for scaled, epsilon in (add.operands, add.operands[::-1]):
        constant = context.operations.get(epsilon)

        if constant is None or constant.opcode != "arith.constant":
            continue

        value = _literal(constant)

        if value is None:
            continue

        total, count = _parse_mean(context, scaled)

        if total is None:
            continue

        return total, count, value

    return None


def _affine_pair(context, operands):
    for value, other in (operands, operands[::-1]):
        inner = _strip_cast(context, value)

        if _expanded_leaf(context, inner) is not None:
            return inner, other

    return None


def _match_affine(context, name):
    """剥掉 ``+ beta`` / ``* gamma`` 两层仿射 → ``(gamma, beta, 内层)``。"""
    beta = None
    node = name
    operation = context.operations.get(node)

    if operation is not None and operation.opcode == "arith.add" and len(operation.operands) == 2:
        pair = _affine_pair(context, operation.operands)

        if pair is not None:
            beta, node = pair

    gamma = None
    operation = context.operations.get(node)

    if operation is not None and operation.opcode == "arith.mul" and len(operation.operands) == 2:
        pair = _affine_pair(context, operation.operands)

        if pair is not None:
            gamma, node = pair

    if gamma is None and beta is None:
        return None

    return gamma, beta, node


def _match_core(context, name):
    """命中归一骨架 → recipe 片段；否则 ``None``。

    认两种骨架（``layer`` 只在有 ``centered = y - mean`` 时才为真）：

    * ``(y) * rsqrt(sum(y * y, 1) / count + eps) * gamma [+ beta]``
    * ``(y - mean[:, None]) * rsqrt(sum(centered * centered, 1) / count + eps) * gamma [+ beta]``
    """
    affine = _match_affine(context, name)

    if affine is None:
        return None

    gamma, beta, node = affine
    operation = context.operations.get(node)

    if operation is None or operation.opcode != "arith.mul" or len(operation.operands) != 2:
        return None

    numerator = None
    parsed = None

    for value, scale in (operation.operands, operation.operands[::-1]):
        candidate = _parse_rstd(context, scale)

        if candidate is not None:
            numerator, parsed = value, candidate
            break

    if parsed is None:
        return None

    total_square, count, epsilon = parsed
    squared = context.operations.get(total_square)

    if squared is None or squared.opcode != "arith.mul" or len(squared.operands) != 2:
        return None

    if squared.operands[0] != numerator or squared.operands[1] != numerator:
        return None

    layer = False
    y_name = numerator
    centered = context.operations.get(numerator)

    if centered is not None and centered.opcode == "arith.sub" and len(centered.operands) == 2:
        candidate_y, mean_operand = centered.operands
        inner = _strip_view(context, mean_operand)

        if inner != mean_operand:
            total_mean, mean_count = _parse_mean(context, inner)

            if total_mean == candidate_y and _same_count(context, mean_count, count):
                layer = True
                y_name = candidate_y

    residual = None
    y_inner = _strip_cast(context, y_name)

    if _row_tensor(context, y_inner):
        x_name = y_inner
    else:
        combine = context.operations.get(y_inner)

        if combine is None or combine.opcode != "arith.add" or len(combine.operands) != 2:
            return None

        left = _strip_cast(context, combine.operands[0])
        right = _strip_cast(context, combine.operands[1])

        if not (_row_tensor(context, left) and _row_tensor(context, right)):
            return None

        x_name, residual = left, right

    x = context.tensors.get(x_name)

    if x is None or x.ndim != 2 or len(x.source_shape) != 2 or _dtype_of(x) != "float32":
        return None

    for name in (gamma, beta, residual):
        if name is not None and _dtype_of(context.tensors[name]) != "float32":
            return None

    return {
        "skeleton": "affine",
        "gamma": gamma,
        "beta": beta,
        "layer": layer,
        "input": x_name,
        "residual": residual,
        "count": count,
        "epsilon": epsilon,
    }


def _parse_square_total(context, name):
    """``sum(x * x, 1)`` 或 ``sum(x * x, 1) / count`` → ``(平方和输入, count|None)``。"""
    node = _strip_view(context, name)
    count = None
    operation = context.operations.get(node)

    if operation is not None and operation.opcode == "arith.div" and len(operation.operands) == 2:
        node = operation.operands[0]
        count = operation.operands[1]
        operation = context.operations.get(node)

    if operation is None or operation.opcode != "reduce.sum":
        return None

    if len(operation.operands) != 1 or str(operation.attrs.get("axis")) != "1":
        return None

    return operation.operands[0], count


def _parse_epsilon(context, name):
    operation = context.operations.get(name)

    if operation is None or operation.opcode != "arith.constant":
        return None

    return _literal(operation)


def _parse_radius(context, name):
    """``x / R`` 里的 R → ``(平方和输入, count|None, eps, 形状标签)``。

    语料里三种写法（``normalize`` / ``normalize_l2_width*`` / ``normalize_rms_width*``）：

    * ``max(sqrt(sum(x * x)), eps)``            → ``max-sqrt``
    * ``sqrt(sum(x * x) + eps)``                → ``sqrt-add``
    * ``sqrt(sum(x * x) / count + eps)``        → ``sqrt-mean-add``
    """
    operation = context.operations.get(name)

    if operation is None:
        return None

    if operation.opcode == "arith.maximum" and len(operation.operands) == 2:
        for value, constant in (operation.operands, operation.operands[::-1]):
            epsilon = _parse_epsilon(context, constant)

            if epsilon is None:
                continue

            root = context.operations.get(value)

            if root is None or root.opcode != "math.sqrt" or len(root.operands) != 1:
                continue

            parsed = _parse_square_total(context, root.operands[0])

            if parsed is None or parsed[1] is not None:
                continue

            return parsed[0], None, epsilon, "max-sqrt"

        return None

    if operation.opcode != "math.sqrt" or len(operation.operands) != 1:
        return None

    body = context.operations.get(operation.operands[0])

    if body is None or body.opcode != "arith.add" or len(body.operands) != 2:
        return None

    for value, constant in (body.operands, body.operands[::-1]):
        epsilon = _parse_epsilon(context, constant)

        if epsilon is None:
            continue

        parsed = _parse_square_total(context, value)

        if parsed is None:
            return None

        total, count = parsed

        return total, count, epsilon, "sqrt-mean-add" if count is not None else "sqrt-add"

    return None


def _match_div_core(context, name):
    """``x / R``（per-row 归一，无仿射表）→ recipe 片段；否则 ``None``。"""
    operation = context.operations.get(name)

    if operation is None or operation.opcode != "arith.div" or len(operation.operands) != 2:
        return None

    numerator, denominator = operation.operands
    x_name = _strip_cast(context, numerator)

    if not _row_tensor(context, x_name):
        return None

    inner = _strip_view(context, denominator)

    if inner == denominator:  # 必须是 (:, None) 广播，否则不是按行归一
        return None

    parsed = _parse_radius(context, inner)

    if parsed is None:
        return None

    total, count, epsilon, tag = parsed
    squared = context.operations.get(total)

    if squared is None or squared.opcode != "arith.mul" or len(squared.operands) != 2:
        return None

    if squared.operands[0] != numerator or squared.operands[1] != numerator:
        return None

    x = context.tensors.get(x_name)

    if x is None or x.ndim != 2 or len(x.source_shape) != 2 or _dtype_of(x) != "float32":
        return None

    return {
        "skeleton": "radius",
        "radius": tag,
        "gamma": None,
        "beta": None,
        "layer": False,
        "input": x_name,
        "residual": None,
        "count": count,
        "epsilon": epsilon,
    }


def _find_core(context, root):
    """从 ``store`` 值向下 BFS 找归一骨架（收尾层最多几层，深度很小）。"""
    queue = [root]
    seen = set()

    while queue and len(seen) < SEARCH_LIMIT:
        name = queue.pop(0)

        if name in seen:
            continue

        seen.add(name)

        if _match_core(context, name) is not None:
            return name

        if _match_div_core(context, name) is not None:
            return name

        operation = context.operations.get(name)

        if operation is None:
            continue

        queue.extend(operation.operands)

    return None


def _evaluate(context, name, substitution):
    """把表达式在给定 ``{核名: 值}`` 下折成常数；折不动返回 ``None``。"""
    if name in substitution:
        return substitution[name]

    operation = context.operations.get(name)

    if operation is None:
        return None

    opcode = operation.opcode

    if opcode == "arith.constant":
        return _literal(operation)

    values = []

    for operand in operation.operands:
        value = _evaluate(context, operand, substitution)

        if value is None:
            return None

        values.append(value)

    try:
        if len(values) == 3 and opcode in _SELECT_OPS:
            return values[1] if values[0] != 0.0 else values[2]

        if len(values) == 2 and opcode in _CMP_MODES:
            left, right = values
            verdict = {
                "LT": left < right,
                "LE": left <= right,
                "GT": left > right,
                "GE": left >= right,
                "EQ": left == right,
                "NE": left != right,
            }[_CMP_MODES[opcode]]

            return 1.0 if verdict else 0.0

        if len(values) == 1:
            if opcode == "math.abs":
                return abs(values[0])
            if opcode == "math.exp":
                return math.exp(values[0])
            if opcode == "math.log":
                return math.log(values[0])
            if opcode == "math.sqrt":
                return math.sqrt(values[0])
            if opcode == "math.rsqrt":
                return 1.0 / math.sqrt(values[0])

            return None

        if len(values) != 2:
            return None

        if opcode == "arith.add":
            return values[0] + values[1]
        if opcode == "arith.sub":
            return values[0] - values[1]
        if opcode == "arith.mul":
            return values[0] * values[1]
        if opcode == "arith.div":
            return values[0] / values[1]
        if opcode == "arith.maximum":
            return max(values[0], values[1])
        if opcode == "arith.minimum":
            return min(values[0], values[1])
    except (ZeroDivisionError, ValueError, OverflowError):
        return None

    return None


def _constant_value(context, name):
    """``arith.constant`` 节点的字面值；不是常量返回 ``None``。"""
    operation = context.operations.get(name)

    if operation is None or operation.opcode != "arith.constant":
        return None

    return _literal(operation)


def _slope_one_offset(context, name, core_name):
    """``core + k`` / ``core - k`` / ``core`` 的偏移 ``k``；其余形态返回 ``None``。"""
    if name == core_name:
        return 0.0

    operation = context.operations.get(name)

    if operation is None or len(operation.operands) != 2:
        return None

    if operation.opcode == "arith.add":
        for value, constant in (operation.operands, operation.operands[::-1]):
            if value == core_name:
                number = _constant_value(context, constant)

                if number is not None:
                    return number

        return None

    if operation.opcode == "arith.sub":
        left, right = operation.operands

        if left == core_name:
            number = _constant_value(context, right)

            if number is not None:
                return -number

    return None


def _plan_epilogue(context, root_name, core_name, core_ref, target_ref):
    """把归一骨架之上的收尾翻译成 AscendC 语句 → ``(lines, temps)`` 或 ``None``。"""
    lines: list[str] = []
    state = {"temps": 0, "core": core_ref, "memo": {}, "literals": {}}

    def alloc() -> str:
        if state["temps"] >= EPILOGUE_MAX_TEMPS:
            raise _EpilogueUnsupported

        name = f"nt_t{state['temps']}"
        state["temps"] += 1

        return name

    def classify(name):
        """→ ``("value"|"constant", 引用)`` / ``None``（节点要先算出来）。"""
        if name == core_name:
            return ("value", state["core"])

        operation = context.operations.get(name)

        if operation is None:
            raise _EpilogueUnsupported

        if operation.opcode == "arith.constant":
            number = _literal(operation)

            if number is None:
                raise _EpilogueUnsupported

            return ("constant", _c_float(number))

        return None

    def materialize(name) -> str:
        known = classify(name)

        if known is not None:
            if known[0] != "value":
                raise _EpilogueUnsupported

            return known[1]

        # 同一子表达式会被收尾树引用多次（``tanh`` 的 ``exp(2v)`` 出现两遍），
        # 按 (节点, 当前核缓冲) 记住目标，既不重复发射也不多占 UB。
        key = (name, state["core"])

        if key in state["memo"]:
            return state["memo"][key]

        target = alloc()
        emit(context.operations[name], target)
        state["memo"][key] = target

        return target

    def broadcast(name) -> str:
        """比较/选择与 ``c - x`` 这类位置只吃 LocalTensor：常量先 ``Duplicate``。"""
        known = classify(name)

        if known is None:
            return materialize(name)

        if known[0] == "value":
            return known[1]

        key = (known[1], state["core"])

        if key in state["literals"]:
            return state["literals"][key]

        target = alloc()
        lines.append(f"{_PAD}Duplicate({target}, {known[1]}, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")
        state["literals"][key] = target

        return target

    def operand(name):
        known = classify(name)

        if known is None:
            return ("value", materialize(name))

        return known

    def selection(operation, target: str) -> None:
        """``where(cmp(v, c), 甲, 乙)`` → 钳位 + 代数等价式（只用 ``Maxs/Mins/Adds``）。

        甲乙里**必须有一支是斜率为 1 的仿射**``v + k``（``k`` 可为 0，即恒等支），
        另一支 ``f`` 要满足 ``f(c) == c + k``（符号算得出来才算数）。于是

            out = (v+k)(高侧钳位) + f(低侧钳位) - (c + k)

        在 ``v > c`` 与 ``v <= c`` 两侧分别还原成 ``v+k`` 与 ``f(v)``，与逐位 ``Select``
        等价——边界处两式同值，所以不需要掩码，也就不产生 ``Compare/Select``。

        斜率为 1 这一档是给 ``softshrink`` 的：``where(v>λ, v-λ, where(v<-λ, v+λ, 0))``
        两支都是 ``v ± λ``，``k = ∓λ`` 时 ``f(c) == c + k`` 恰好成立。
        """
        operands = tuple(operation.operands)

        if len(operands) != 3:
            raise _EpilogueUnsupported

        comparison = context.operations.get(operands[0])

        if comparison is None or comparison.opcode not in _CMP_MODES:
            raise _EpilogueUnsupported

        if len(comparison.operands) != 2:
            raise _EpilogueUnsupported

        left, right = comparison.operands
        mode = _CMP_MODES[comparison.opcode]
        other = None

        if left == core_name:
            other = right
        elif right == core_name:
            other = left
            mode = _FLIP_MODE[mode]

        if other is None:
            raise _EpilogueUnsupported

        constant = classify(other)

        if constant is None or constant[0] != "constant":
            raise _EpilogueUnsupported

        threshold = _literal(context.operations[other])

        if threshold is None:
            raise _EpilogueUnsupported

        chosen, rejected = operands[1], operands[2]
        limit = 1e-9 * max(1.0, abs(threshold))
        candidate = None

        for affine_name, free_name in ((chosen, rejected), (rejected, chosen)):
            offset = _slope_one_offset(context, affine_name, core_name)

            if offset is None:
                continue

            evaluated = _evaluate(context, free_name, {core_name: threshold})

            if evaluated is None:
                continue

            if abs(evaluated - (threshold + offset)) > limit:
                continue

            candidate = (affine_name, free_name, offset)

            break

        if candidate is None:
            raise _EpilogueUnsupported

        affine_name, free_name, offset = candidate
        # 仿射支落在 v 的哪一侧：条件为真的一侧由 CMPMODE 决定。
        affine_high = (mode in {"GT", "GE"}) == (affine_name == chosen)

        keep = alloc()
        lines.append(
            f"{_PAD}{'Maxs' if affine_high else 'Mins'}"
            f"({keep}, {state['core']}, {constant[1]}, NT_COLS);"
        )
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

        if offset != 0.0:
            lines.append(f"{_PAD}Adds({keep}, {keep}, {_c_float(offset)}, NT_COLS);")
            lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

        fed = alloc()
        lines.append(
            f"{_PAD}{'Mins' if affine_high else 'Maxs'}"
            f"({fed}, {state['core']}, {constant[1]}, NT_COLS);"
        )
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

        previous = state["core"]
        state["core"] = fed

        try:
            value = broadcast(free_name)
        finally:
            state["core"] = previous

        shift = -(threshold + offset)

        if shift != 0.0:
            lines.append(f"{_PAD}Adds({value}, {value}, {_c_float(shift)}, NT_COLS);")
            lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

        lines.append(f"{_PAD}Add({target}, {keep}, {value}, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

    def emit_erf(reference: str, target: str) -> None:
        """``erf(u) ≈ tanh(P(u))``，``P`` 是 5 阶奇多项式（Horner，2 张临时缓冲）。

        为什么用 tanh 形而不是 CANN 的 ``Erf`` 向量内建：``Erf`` 在本仓只有
        ``ascendc_vector`` 那条通道映射过，而那一侧也因此默认关闭（未真机对拍）。
        这里只用 ``Mul/Muls/Adds/Exp/Div``——都是本通道产物里已经在用的指令。

        系数是对 ``atanh(erf(u))`` 做加权最小二乘拟合来的（``tmp/fit_erf.py``）；
        把 ``z`` 钳到 ±15 既挡住 ``Exp`` 溢出，又让 |u| 大时精确饱和到 ±1。
        """
        if not erf_enabled():
            raise _EpilogueUnsupported

        coefficients = ERF_COEFFICIENTS
        squared = alloc()
        accumulator = alloc()

        lines.append(f"{_PAD}Mul({squared}, {reference}, {reference}, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")
        lines.append(
            f"{_PAD}Duplicate({accumulator}, {_c_float(coefficients[-1])}, NT_COLS);"
        )
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

        for coefficient in reversed(coefficients[:-1]):
            lines.append(f"{_PAD}Mul({accumulator}, {accumulator}, {squared}, NT_COLS);")
            lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")
            lines.append(
                f"{_PAD}Adds({accumulator}, {accumulator}, {_c_float(coefficient)}, NT_COLS);"
            )
            lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

        lines.append(f"{_PAD}Mul({target}, {accumulator}, {reference}, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")
        lines.append(f"{_PAD}Maxs({target}, {target}, {_c_float(-ERF_LIMIT)}, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")
        lines.append(f"{_PAD}Mins({target}, {target}, {_c_float(ERF_LIMIT)}, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")
        lines.append(f"{_PAD}Muls({target}, {target}, 2.0f, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")
        lines.append(f"{_PAD}Exp({accumulator}, {target}, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")
        lines.append(f"{_PAD}Adds({target}, {accumulator}, -1.0f, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")
        lines.append(f"{_PAD}Adds({accumulator}, {accumulator}, 1.0f, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")
        lines.append(f"{_PAD}Div({target}, {target}, {accumulator}, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

    def emit(operation, target: str) -> None:
        opcode = operation.opcode
        operands = tuple(operation.operands)

        if opcode in _SELECT_OPS:
            selection(operation, target)

            return

        if len(operands) == 1 and opcode == "math.erf":
            emit_erf(materialize(operands[0]), target)

            return

        if len(operands) == 1 and opcode in _UNARY_LANES:
            reference = materialize(operands[0])
            lines.append(f"{_PAD}{_UNARY_LANES[opcode]}({target}, {reference}, NT_COLS);")
            lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

            return

        if len(operands) == 1 and opcode == "arith.neg":
            reference = materialize(operands[0])
            lines.append(f"{_PAD}Muls({target}, {reference}, -1.0f, NT_COLS);")
            lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

            return

        if opcode not in _BINARY_LANES or len(operands) != 2:
            raise _EpilogueUnsupported

        tensor_form, scalar_form, commutative = _BINARY_LANES[opcode]
        left = operand(operands[0])
        right = operand(operands[1])

        if left[0] != "constant" and right[0] != "constant":
            lines.append(f"{_PAD}{tensor_form}({target}, {left[1]}, {right[1]}, NT_COLS);")
            lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

            return

        if left[0] == "constant" and right[0] == "constant":
            raise _EpilogueUnsupported

        constant, other = (left, right) if left[0] == "constant" else (right, left)

        if scalar_form is not None and (constant is right or commutative):
            lines.append(f"{_PAD}{scalar_form}({target}, {other[1]}, {constant[1]}, NT_COLS);")
            lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

            return

        # ``c - x`` / ``c / x``：常量广播成向量再走张量-张量指令（逐位一致）。
        scratch = alloc()
        lines.append(f"{_PAD}Duplicate({scratch}, {constant[1]}, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

        first, second = (scratch, other[1]) if constant is left else (other[1], scratch)
        lines.append(f"{_PAD}{tensor_form}({target}, {first}, {second}, NT_COLS);")
        lines.append(f"{_PAD}PipeBarrier<PIPE_V>();")

    if root_name == core_name:
        return [], 0

    try:
        emit(context.operations[root_name], target_ref)
    except (_EpilogueUnsupported, KeyError, AttributeError):
        return None

    return lines, state["temps"]


def _generic_columns(context):
    """排布块宽 → 静态列宽；不满足"一行一块 + 32B 对齐"就返回 ``None``。"""
    axes = getattr(context, "axes", ())

    if len(axes) != 2:
        return None

    if _static(axes[0]) not in (None, 1):
        return None

    columns = _static(axes[-1])

    if columns is None or columns <= 0 or columns > MAX_GENERIC_COLS:
        return None

    if columns % 8 != 0:
        return None

    return columns


def _available(context, expression) -> bool:
    """守卫里要引用的符号是否确实来自 launcher 参数（纯数字表达式视为可用）。"""
    names = set(re.findall(r"[A-Za-z_]\w*", str(expression)))

    return names <= set(context.shape_params)


def _geometry(context, recipe):
    """收集守卫要用到的几何表达式 → dict 或 ``None``。"""
    x = context.tensors[recipe["input"]]
    out = context.tensors[recipe["output"]]

    if len(x.source_strides) != 2 or len(out.source_strides) != 2:
        return None

    if len(out.source_shape) != 2:
        return None

    geometry = {
        "rows": str(x.source_shape[0]),
        "column_symbol": str(x.source_shape[1]),
        "input_strides": tuple(str(item) for item in x.source_strides),
        "output_rows": str(out.source_shape[0]),
        "output_columns": str(out.source_shape[1]),
        "output_strides": tuple(str(item) for item in out.source_strides),
    }

    residual = recipe["residual"]

    if residual is not None:
        info = context.tensors[residual]

        if len(info.source_shape) != 2 or len(info.source_strides) != 2:
            return None

        geometry["residual_rows"] = str(info.source_shape[0])
        geometry["residual_columns"] = str(info.source_shape[1])
        geometry["residual_strides"] = tuple(str(item) for item in info.source_strides)

    for name in ("gamma", "beta"):
        leaf = recipe[name]

        if leaf is None:
            continue

        info = context.tensors[leaf]

        if len(info.source_shape) != 1 or len(info.source_strides) != 1:
            return None

        geometry[f"{name}_length"] = str(info.source_shape[0])
        geometry[f"{name}_stride"] = str(info.source_strides[0])

    for value in geometry.values():
        for item in value if isinstance(value, tuple) else (value,):
            if not _available(context, item):
                return None

    return geometry


def _static_conflicts(recipe, columns: int) -> bool:
    """守卫里凡是**静态可算**的比较，编译期就核一遍；对不上直接不命中。

    否则会生成一个"守卫永远不成立"的死向量内核（形状特化时静默多出几 KB 无用代码）。
    """
    pairs = [
        (recipe["column_symbol"], columns),
        (recipe["output_columns"], columns),
        (recipe["input_strides"][0], columns),
        (recipe["input_strides"][1], 1),
        (recipe["output_strides"][0], columns),
        (recipe["output_strides"][1], 1),
    ]

    if recipe["residual"] is not None:
        pairs += [
            (recipe["residual_columns"], columns),
            (recipe["residual_strides"][0], columns),
            (recipe["residual_strides"][1], 1),
        ]

    for name in ("gamma", "beta"):
        if recipe[name] is None:
            continue

        pairs += [
            (recipe[name + "_length"], columns),
            (recipe[name + "_stride"], 1),
        ]

    for expression, expected in pairs:
        value = _static(expression)

        if value is not None and value != expected:
            return True

    return False


def _count_text(context, count):
    """除数的 C++ 文本：静态常量就地折成字面量，符号则原样引用 launcher 参数。"""
    operation = context.operations.get(count)

    if operation is not None and operation.opcode == "arith.constant":
        value = _literal(operation)

        if value is None:
            return None

        return _c_float(value)

    if count not in context.shape_params:
        return None

    return str(count)


def _detect_generic(context):
    if len(context.outputs) != 1 or len(context.stores) != 1:
        return None

    output_name = context.outputs[0]
    output = context.tensors.get(output_name)

    if output is None or output.ndim != 2 or _dtype_of(output) != "float32":
        return None

    store = context.stores[0]

    if len(store.operands) != 2 or store.operands[1] != output_name:
        return None

    columns = _generic_columns(context)

    if columns is None:
        return None

    root = store.operands[0]
    core_name = _find_core(context, root)

    if core_name is None:
        return None

    core = _match_core(context, core_name)

    if core is None:
        core = _match_div_core(context, core_name)

    if core is None:
        return None

    plan = _plan_epilogue(context, root, core_name, "nt_norm", "nt_norm")

    if plan is None:
        return None

    lines, temps = plan
    recipe = dict(core)
    recipe["form"] = "generic"
    recipe["columns"] = columns
    recipe["output"] = output_name
    recipe["epilogue"] = "identity" if root == core_name else "expr"
    recipe["epilogue_lines"] = lines
    recipe["temps"] = temps

    if core["skeleton"] == "radius":
        recipe["tag"] = f"norm-{core['radius']}"
    else:
        recipe["tag"] = ("layer" if core["layer"] else "rms") + "-" + recipe["epilogue"]

    recipe["output_columns"] = str(output.source_shape[1])

    geometry = _geometry(context, recipe)

    if geometry is None:
        return None

    count_text = None

    if core["count"] is not None:
        count_text = _count_text(context, core["count"])

        if count_text is None:
            return None

    recipe.update(geometry)

    if _static_conflicts(recipe, columns):
        return None

    recipe["count_text"] = count_text

    return recipe


def _generic_guard(recipe, kernel_name: str, columns: int) -> str:
    conditions = [
        f"({recipe['rows']}) > 0",
        f"({recipe['column_symbol']}) == {columns}",
        f"({recipe['input_strides'][0]}) == {columns}",
        f"({recipe['input_strides'][1]}) == 1",
        f"({recipe['output_rows']}) == ({recipe['rows']})",
        f"({recipe['output_columns']}) == {columns}",
        f"({recipe['output_strides'][0]}) == {columns}",
        f"({recipe['output_strides'][1]}) == 1",
    ]

    if recipe["residual"] is not None:
        conditions += [
            f"({recipe['residual_rows']}) == ({recipe['rows']})",
            f"({recipe['residual_columns']}) == {columns}",
            f"({recipe['residual_strides'][0]}) == {columns}",
            f"({recipe['residual_strides'][1]}) == 1",
        ]

    for name in ("gamma", "beta"):
        if recipe[name] is None:
            continue

        conditions += [
            f"({recipe[name + '_length']}) == {columns}",
            f"({recipe[name + '_stride']}) == 1",
        ]

    if recipe["count_text"] is not None and not recipe["count_text"].endswith("f"):
        conditions.append(f"((float)({recipe['count_text']})) > 0.0f")

    arguments = [f"(GM_ADDR)(uintptr_t){recipe['input']}"]

    if recipe["residual"] is not None:
        arguments.append(f"(GM_ADDR)(uintptr_t){recipe['residual']}")

    if recipe["gamma"] is not None:
        arguments.append(f"(GM_ADDR)(uintptr_t){recipe['gamma']}")

    if recipe["beta"] is not None:
        arguments.append(f"(GM_ADDR)(uintptr_t){recipe['beta']}")

    arguments += [
        f"(GM_ADDR)(uintptr_t){recipe['output']}",
        f"(int32_t)({recipe['rows']})",
        "nt_rn_blocks",
    ]

    if recipe["count_text"] is not None:
        arguments.append(f"(float)({recipe['count_text']})")

    return (
        "if (" + " && ".join(conditions) + ") {\n"
        f"        int32_t nt_rn_blocks = (int32_t)((({recipe['rows']}) + "
        f"{GENERIC_ROWS_PER_BLOCK} - 1) / {GENERIC_ROWS_PER_BLOCK});\n"
        f"        if (nt_rn_blocks > {MAX_BLOCKS}) {{ nt_rn_blocks = {MAX_BLOCKS}; }}\n"
        "        if (nt_rn_blocks <= 0) { nt_rn_blocks = 1; }\n"
        f"        {kernel_name}_rownorm_kernel<<<nt_rn_blocks, nullptr, {{stream}}>>>("
        + ", ".join(arguments) + ");\n"
        "        return 0;\n"
        "    }\n"
    )


GENERIC_TEMPLATE = """
@HELPERS@
// ---- AscendC 行归一化融合 recipe（NineToothed 追加，符号形状模板）：@TAG@ ----
// nt-row-norm-recipe: @TAG@
// 每核吃若干行；每行：整块搬运 → 向量归约 → 标量读回归约值 → 向量归一 → 收尾 → 整块写回。
// 归约骨架固定（mean / var / rstd / affine），收尾由 SSA 表达式逐条翻译而来。
extern "C" __global__ __vector__ void @KERNEL@_kernel(
@PARAMETERS@
) {
    if (nt_rows <= 0 || nt_blocks <= 0) { return; }

    constexpr int32_t NT_COLS = @COLUMNS@;
    constexpr float NT_EPS = @EPSILON@;

    int32_t nt_per_block = (nt_rows + nt_blocks - 1) / nt_blocks;
    int32_t nt_first = (int32_t)GetBlockIdx() * nt_per_block;
    if (nt_first >= nt_rows) { return; }
    int32_t nt_end = nt_first + nt_per_block;
    if (nt_end > nt_rows) { nt_end = nt_rows; }

    InitSocState();
    TPipe pipe;
@DECLARED@
@INITIALIZED@
@LOCALIZED@

@GLOBALS@

@PROLOGUE@
    for (int32_t row = nt_first; row < nt_end; ++row) {
@BODY@
    }
}
"""


def _radius_body(recipe) -> list[str]:
    """``x / R`` 归一（``normalize`` 家族）的半径计算段。

    ``NT_EPS`` 在三种写法里含义一致（要么是 sqrt 里的 eps，要么是 sqrt 外的下限），
    所以共用同一个常量名。
    """
    tag = recipe["radius"]

    if tag == "max-sqrt":
        shift = "float nt_shifted = nt_square;"
    elif tag == "sqrt-mean-add":
        shift = "float nt_shifted = nt_square / nt_count + NT_EPS;"
    else:
        shift = "float nt_shifted = nt_square + NT_EPS;"

    lines = [
        f"        {shift}",
        "        Duplicate(nt_red, nt_shifted, 8);",
        "        PipeBarrier<PIPE_V>();",
        "        Sqrt(nt_red, nt_red, 8);",
        "        PipeBarrier<PIPE_V>();",
        f"        float nt_radius = {recipe['read_helper']}(nt_red);",
    ]

    if tag == "max-sqrt":
        lines.append("        if (nt_radius < NT_EPS) { nt_radius = NT_EPS; }")

    lines += [
        "        Duplicate(nt_work, nt_radius, NT_COLS);",
        "        PipeBarrier<PIPE_V>();",
        "        Div(nt_norm, nt_y, nt_work, NT_COLS);",
        "        PipeBarrier<PIPE_V>();",
    ]

    return lines


GENERIC_HELPERS = """// nt-row-norm-recipe 的搬运同步 / 归约读回小工具（每个 kernel 一份，名字带后缀防重名）。
__aicore__ inline void @WAIT@() {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

// 向量写 → 标量读必须显式 V→S，读回后补 S→V 才能继续向量。
__aicore__ inline float @READ@(const LocalTensor<float> &src) {
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float value = *(__ubuf__ float *)src.GetPhyAddr();
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    return value;
}
"""


def _identifier(text: str) -> str:
    """把 kernel 名转成可拼进 C++ 标识符的大写后缀。"""
    return re.sub(r"[^0-9A-Za-z_]", "_", text).upper()


def _render_generic(recipe, kernel_name: str):
    columns = recipe["columns"]
    suffix = _identifier(kernel_name)
    recipe["wait_helper"] = f"nt_rn_wait_{suffix}"
    recipe["read_helper"] = f"nt_rn_read_{suffix}"
    helpers = GENERIC_HELPERS.replace("@WAIT@", recipe["wait_helper"]).replace(
        "@READ@", recipe["read_helper"]
    )
    names = ["nt_y", "nt_sq", "nt_work", "nt_red", "nt_norm"]

    if recipe["residual"] is not None:
        names.append("nt_res")

    if recipe["gamma"] is not None:
        names.append("nt_gamma")

    if recipe["beta"] is not None:
        names.append("nt_beta")

    names += [f"nt_t{index}" for index in range(recipe["temps"])]

    declared = "\n".join(f"    TBuf<TPosition::VECCALC> {name}_buf;" for name in names)
    initialized = "\n".join(
        f"    pipe.InitBuffer({name}_buf, 32);"
        if name == "nt_red"
        else f"    pipe.InitBuffer({name}_buf, NT_COLS * sizeof(float));"
        for name in names
    )
    localized = "\n".join(
        f"    LocalTensor<float> {name} = {name}_buf.Get<float>();" for name in names
    )

    globals_ = [
        "    GlobalTensor<float> nt_in_gm;",
        "    GlobalTensor<float> nt_out_gm;",
        "    nt_in_gm.SetGlobalBuffer((__gm__ float*)nt_in, (int64_t)nt_rows * NT_COLS);",
        "    nt_out_gm.SetGlobalBuffer((__gm__ float*)nt_out, (int64_t)nt_rows * NT_COLS);",
    ]

    if recipe["residual"] is not None:
        globals_ += [
            "    GlobalTensor<float> nt_residual_gm;",
            "    nt_residual_gm.SetGlobalBuffer((__gm__ float*)nt_residual, "
            "(int64_t)nt_rows * NT_COLS);",
        ]

    if recipe["gamma"] is not None:
        globals_ += [
            "    GlobalTensor<float> nt_gamma_gm;",
            "    nt_gamma_gm.SetGlobalBuffer((__gm__ float*)_nt_gm_gamma, NT_COLS);",
        ]

    if recipe["beta"] is not None:
        globals_ += [
            "    GlobalTensor<float> nt_beta_gm;",
            "    nt_beta_gm.SetGlobalBuffer((__gm__ float*)_nt_gm_beta, NT_COLS);",
        ]

    prologue = []

    if recipe["gamma"] is not None:
        prologue.append("    DataCopy(nt_gamma, nt_gamma_gm[0], NT_COLS);")

    if recipe["beta"] is not None:
        prologue.append("    DataCopy(nt_beta, nt_beta_gm[0], NT_COLS);")

    # 仿射表的搬运同步**并进第一行的等**：EVENT_ID0 的 MTE2→V 事件是顺序语义，
    # 循环体里那一次 ``wait`` 会一并覆盖前面的 gamma/beta 搬运。这样等点多一个不多，
    # 产物里也不会出现逐字重复的同步语句。
    body = ["        DataCopy(nt_y, nt_in_gm[(int64_t)row * NT_COLS], NT_COLS);"]

    if recipe["residual"] is not None:
        body.append(
            "        DataCopy(nt_res, nt_residual_gm[(int64_t)row * NT_COLS], NT_COLS);"
        )

    body += [f"        {recipe['wait_helper']}();"]

    if recipe["residual"] is not None:
        body += ["        Add(nt_y, nt_y, nt_res, NT_COLS);", "        PipeBarrier<PIPE_V>();"]

    if recipe["layer"]:
        body += [
            "        ReduceSum(nt_red, nt_y, nt_work, NT_COLS);",
            "        PipeBarrier<PIPE_V>();",
            f"        float nt_total = {recipe['read_helper']}(nt_red);",
            "        float nt_mean = nt_total / nt_count;",
            "        Adds(nt_y, nt_y, -nt_mean, NT_COLS);",
            "        PipeBarrier<PIPE_V>();",
        ]

    body += [
        "        Mul(nt_sq, nt_y, nt_y, NT_COLS);",
        "        PipeBarrier<PIPE_V>();",
        "        ReduceSum(nt_red, nt_sq, nt_work, NT_COLS);",
        "        PipeBarrier<PIPE_V>();",
        f"        float nt_square = {recipe['read_helper']}(nt_red);",
    ]

    if recipe["skeleton"] == "radius":
        body += _radius_body(recipe)
    else:
        body += [
            "        float nt_variance = nt_square / nt_count + NT_EPS;",
            "        Duplicate(nt_red, nt_variance, 8);",
            "        PipeBarrier<PIPE_V>();",
            "        Sqrt(nt_red, nt_red, 8);",
            "        PipeBarrier<PIPE_V>();",
            f"        float nt_rstd = 1.0f / {recipe['read_helper']}(nt_red);",
            "        Muls(nt_norm, nt_y, nt_rstd, NT_COLS);",
            "        PipeBarrier<PIPE_V>();",
        ]

    if recipe["gamma"] is not None:
        body += ["        Mul(nt_norm, nt_norm, nt_gamma, NT_COLS);", "        PipeBarrier<PIPE_V>();"]

    if recipe["beta"] is not None:
        body += ["        Add(nt_norm, nt_norm, nt_beta, NT_COLS);", "        PipeBarrier<PIPE_V>();"]

    body += list(recipe["epilogue_lines"])
    body += [
        "        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);",
        "        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);",
        "        DataCopy(nt_out_gm[(int64_t)row * NT_COLS], nt_norm, NT_COLS);",
        "        PipeBarrier<PIPE_ALL>();",
    ]

    parameters = ["    GM_ADDR nt_in"]

    if recipe["residual"] is not None:
        parameters.append("    GM_ADDR nt_residual")

    if recipe["gamma"] is not None:
        parameters.append("    GM_ADDR _nt_gm_gamma")

    if recipe["beta"] is not None:
        parameters.append("    GM_ADDR _nt_gm_beta")

    parameters += [
        "    GM_ADDR nt_out",
        "    int32_t nt_rows",
        "    int32_t nt_blocks",
    ]

    if recipe["count_text"] is not None:
        parameters.append("    float nt_count")

    text = GENERIC_TEMPLATE
    text = text.replace("@HELPERS@", helpers)
    text = text.replace("@TAG@", recipe["tag"])
    text = text.replace("@KERNEL@", f"{kernel_name}_rownorm")
    text = text.replace("@PARAMETERS@", ",\n".join(parameters))
    text = text.replace("@COLUMNS@", str(columns))
    text = text.replace("@EPSILON@", _c_float(recipe["epsilon"]))
    text = text.replace("@DECLARED@", declared)
    text = text.replace("@INITIALIZED@", initialized)
    text = text.replace("@LOCALIZED@", localized)
    text = text.replace("@GLOBALS@", "\n".join(globals_))
    text = text.replace("@PROLOGUE@", "\n".join(prologue))
    text = text.replace("@BODY@", "\n".join(body))

    return text, _generic_guard(recipe, kernel_name, columns)
