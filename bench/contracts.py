"""contracts：MathForm 的语义契约层（草案 v0，离线）。

为什么有它（2026-12-14，从 12-12 all-on 真机数据反推）：

50 个 mismatch 不是 50 个 bug，而是四个簇 + 1 个单点——每一簇都是一条**没有写下来的数学契约**（addmv 单点另记）：

| 簇 | 实测 | 契约缺失 |
|---|---|---|
| hardshrink 融合 | `max_abs≈0.500`（= λ），7 个 cell | `hardshrink(x)=x·(|x|>λ)` 在 `|x|=λ` 处跳变，连续指令表达不了；**该 fail-closed，而不是近似**（spec 里 `value > 0.5 / value < -0.5` 是严格不等式） |
| gelu / tanh 融合 | `4.7e-4` / `≤1.5e-3` | 参考实现是 **erf 版 gelu**（`0.5*a*(1+erf(a/√2))`）；近似公式改用 tanh/多项式时，误差界从没声明 |
| 归约宽度 @S | `1.0–6.7`，22 个 cell | width ∈ {8,16,32,64} 的**尾块/宽度语义**（沿最后一维归约）；算错的是元素不是尾数 |
| pad 边界 | 三处同为 `2.485` | `pad*` 的**边界常量与方向**（spec 用 `torch.full(..., 0.0)` 先填 0 再拷贝内部区域） |

本模块把"形态 + 变体 → 契约条款 + 风险旗标"写成**可被机器读取的声明**，让：

- 编译器：知道哪些形态允许近似（带误差界）、哪些必须精确（hardshrink 边界）、哪些是累加顺序相关；
- bench：知道每个 cell 应该用哪条契约（容差、边界、随机性）；
- 报告：每个数字能追到它测的是哪条契约。

v0 只做**声明与汇总**（离线、确定性），不改变编译器行为。用法：

    python -m bench.contracts --out bench/results/contracts
    python -m bench.contracts --mismatch-file mismatch_ids.txt --out ...
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from . import forms as forms_mod

SCHEMA = "ntbench-contract/1"

#: 每个形态的基础契约（数学骨架 + 轴/形状 + 数值 + 能力）。
FORM_CONTRACTS: dict[str, dict[str, Any]] = {
    "elementwise": {
        "skeleton": "out[I] = f(x1[I], x2[I], ...)，I 遍历 out 形状；支持广播",
        "axes": "全部并行；无归约轴",
        "shape_rule": "out_shape = broadcast(in_shapes)；标量/0 维变体允许",
        "numeric": "dtype 按 torch 提升；比较结果为 bool；NaN/inf 必须与参考一致（equal_nan）",
        "capability": "vector；标量回退允许",
        "clauses": ["broadcast", "dtype_promotion", "special_values_exact"],
    },
    "reduction": {
        "skeleton": "out[I] = op_{j in axis} x[I, j]（axis 可多轴）",
        "axes": "归约轴（1..k 条）与并行轴分离",
        "shape_rule": "去掉归约轴，或 keepdim 保留为 1；arg* 输出 int64；all/any 输出 bool",
        "numeric": "half/bf16 归约需 fp32 累加；NaN 传播按 torch；极值与相等元素按值精确",
        "capability": "row-reduce",
        "flags": {"accumulation_order_sensitive": True},
        "clauses": ["axis", "keepdim", "accumulation_dtype", "nan_policy"],
    },
    "normalization": {
        "skeleton": "μ=mean(x, N), σ²=var(x, N); out = (x-μ)/√(σ²+ε)·γ + β（或 RMS：x/√(mean(x²)+ε)·γ）",
        "axes": "归一化轴（通常最后一维或 C 维）",
        "shape_rule": "输出形状 = 输入形状；γ/β 沿归一化维广播",
        "numeric": "ε 必须与参考一致（常见 1e-5）；方差用有偏/无偏按 torch；累加 fp32；batch_norm 的 running stats/training 语义",
        "capability": "row-norm",
        "flags": {"accumulation_order_sensitive": True},
        "clauses": ["epsilon", "biased_variance", "affine", "running_stats"],
    },
    "contraction": {
        "skeleton": "out[..., M, N] = Σ_k A[..., M, k]·B[..., k, N]（可含 bias/add）",
        "axes": "收缩轴 k；并行轴 M/N/batch",
        "shape_rule": "torch 的 matmul 广播规则；transpose 标志须显式",
        "numeric": "fp16 收缩 fp32 累加；累加顺序未规定；NaN/inf 按参考",
        "capability": "cube（矩阵单元）",
        "flags": {"accumulation_order_sensitive": True},
        "clauses": ["contraction_axes", "accumulation_dtype", "bias", "layout_stride"],
    },
    "fused_norm": {
        "skeleton": "norm(x [+ residual], γ, β) → act(·)",
        "axes": "归一化轴 + 逐元素轴",
        "shape_rule": "与 norm 相同；residual 与 x 同形",
        "numeric": "继承 normalization 的 ε/方差异合同；激活继承其近似/边界契约",
        "capability": "row-norm + vector",
        "flags": {"accumulation_order_sensitive": True},
        "clauses": ["decomposition", "epsilon", "activation_contract"],
    },
    "fused_contraction": {
        "skeleton": "contraction → (+bias/+add) → act(·)",
        "axes": "收缩轴 + 输出并行轴",
        "shape_rule": "与 contraction 相同；bias 沿 N 广播",
        "numeric": "继承 contraction 的累加 dtype；激活继承其近似/边界契约",
        "capability": "cube + epilogue",
        "flags": {"accumulation_order_sensitive": True},
        "clauses": ["decomposition", "accumulation_dtype", "activation_contract"],
    },
    "fused_elementwise": {
        "skeleton": "elementwise 组合：abs(a+b)、abs(a+b+c)、rotary_embedding 等",
        "axes": "全部并行",
        "shape_rule": "广播或同形；rotary 按位置索引",
        "numeric": "继承 elementwise；abs 在 0 处非光滑但连续",
        "capability": "vector",
        "clauses": ["decomposition", "broadcast", "activation_contract"],
    },
    "gate": {
        "skeleton": "mul: act(a)·b；add_mul: act(a+b)·c；mul_add: act(a)·b + c",
        "axes": "全部并行",
        "shape_rule": "a/b/c 同形（或可广播）",
        "numeric": "激活继承其近似/边界契约",
        "capability": "vector",
        "clauses": ["decomposition", "activation_contract", "broadcast"],
    },
    "glu": {
        "skeleton": "glu: a·sigmoid(b)；swiglu: silu(a)·b；geglu/reglu/gelu_and_mul/silu_and_mul 为同类门控组合",
        "axes": "全部并行；沿最后一维做通道拆分",
        "shape_rule": "两个输入同形，输出同形",
        "numeric": "sigmoid/silu/gelu 继承近似契约",
        "capability": "vector",
        "clauses": ["decomposition", "activation_contract"],
    },
    "attention": {
        "skeleton": "out = softmax(Q·Kᵀ·scale + mask) · V（causal/kvpacked/qkvpacked 变体）",
        "axes": "Q 行并行、seq 归约、head 并行",
        "shape_rule": "(..., S, D) × (..., S, D) → (..., S, D)；packed 变体多 pack 轴",
        "numeric": "softmax 必须减最大值保稳定；scale 与 mask 值须精确；fp16 乘加 fp32 累加",
        "capability": "vector + reduction（可选 cube）",
        "flags": {"accumulation_order_sensitive": True},
        "clauses": ["softmax_stability", "mask_semantics", "scale", "dtype"],
    },
    "loss": {
        "skeleton": "out = reduce(loss_fn(x, y, weight, ...)), reduce ∈ {none, mean, sum}",
        "axes": "逐元素损失 + 归约轴",
        "shape_rule": "标量或按 batch 保留；ignore_index/weight 参与掩码",
        "numeric": "log/exp 形式需稳定性（logits、logsumexp）；mean 的分母口径须精确",
        "capability": "vector + reduction",
        "flags": {"accumulation_order_sensitive": True},
        "clauses": ["reduction", "weight", "ignore_index", "log_stability"],
    },
    "data_movement": {
        "skeleton": "out[I] = in[perm(I)]；或 view/copy/pad/slice/channel_shuffle 等",
        "axes": "索引映射",
        "shape_rule": "按算子语义；pad 输出形状 = 输入 + 各侧 padding",
        "numeric": "逐位搬移（位精确）；pad 的填充值/模式必须与参考一致（常见 0.0）",
        "capability": "DMA / vector copy",
        "flags": {"boundary_exact": True},
        "clauses": ["index_map", "pad_value_and_mode", "contiguity"],
    },
    "stencil": {
        "skeleton": "out[I] = op_{offset∈window} in[I+offset]（conv/pool/upsample/fold/unfold）",
        "axes": "空间轴（stencil）、通道/ batch 并行",
        "shape_rule": "由 kernel/stride/padding/dilation 决定；adaptive_pool 目标尺寸须精确；ceil_mode",
        "numeric": "max_pool 平局、avg_pool 的计数分母、padding 参与方式须与 torch 一致",
        "capability": "vector/im2col（高阶）",
        "clauses": ["window", "padding", "tie_breaking", "count_include_pad"],
    },
    "gather": {
        "skeleton": "out[i] = in[idx[i]]（embedding/embedding_bag）",
        "axes": "索引轴、通道轴",
        "shape_rule": "输出 = 索引形状 × 最后一维；padding_idx/offsets 参与",
        "numeric": "索引越界与 padding_idx 语义；取值位精确",
        "capability": "gather / DMA",
        "clauses": ["index_validity", "padding_idx", "offsets"],
    },
    "creation": {
        "skeleton": "out[I] = const / i / eye(i==j) / one_hot(i==idx) / affine_grid",
        "axes": "全部并行构造",
        "shape_rule": "由 size/填充参数决定",
        "numeric": "常量、dtype、device 与参考一致；random 变体为随机语义",
        "capability": "vector / 常量填充",
        "flags": {"deterministic": True},
        "clauses": ["fill_value", "dtype", "shape"],
    },
    "scan": {
        "skeleton": "out[i] = op_{j ≤ i} x[j]（含 cumsum/cumprod/…）",
        "axes": "扫描轴、其余并行",
        "shape_rule": "与输入同形",
        "numeric": "前向包含式；累加 fp32；NaN/∞ 按参考",
        "capability": "scan（高阶）",
        "flags": {"accumulation_order_sensitive": True},
        "clauses": ["inclusive", "axis", "accumulation_dtype"],
    },
}

#: 激活/边界变体的覆盖（按变体名匹配）。只写有把握的；没写的按形态默认。
ACTIVATION_OVERRIDES: dict[str, dict[str, Any]] = {
    "hardshrink": {
        "discontinuous": True,
        "boundary_exact": True,
        "approx_allowed": False,
        "clause": "hardshrink(x,λ)=x·(|x|>λ)；|x|=λ 必须为 0（spec 用严格 >/<）；λ=0.5；不连续 → 禁止近似；阈值附近对前序数值差极敏感，测试必须含边界样本",
        "known_evidence": "12-12 all-on 快照：7 个 hardshrink 融合 cell 的 max_abs≈0.500（=λ）；12-15 渲染显示当前包为标量严格比较；CPU 边界分析：addmm@M 有 12 个参考值恰为 λ（@L 150），add_layer_norm@M 最近 4.77e-7 → 支持阈值翻转，根因待 12/18 A/B",
    },
    "gelu": {
        "approx_allowed": True,
        "approx_bound": "1e-3（参考实现是 erf 版：0.5·a·(1+erf(a/√2))）",
        "clause": "gelu 的参考为 erf 形式；若换 tanh/多项式近似，必须声明误差界且不超过 cell 的 atol/rtol",
        "known_evidence": "12-12 all-on：gelu/gate 家族 max_abs≈4.7e-4",
    },
    "tanh": {
        "approx_allowed": True,
        "approx_bound": "1e-3",
        "clause": "tanh 的近似公式须声明误差界",
        "known_evidence": "12-12 all-on：tanh 家族 max_abs≤1.5e-3",
    },
    "sigmoid": {"approx_allowed": True, "approx_bound": "1e-3", "clause": "sigmoid 的近似公式须声明误差界"},
    "silu": {"approx_allowed": True, "approx_bound": "1e-3", "clause": "silu = x·sigmoid(x)，继承 sigmoid 近似界"},
    "softplus": {"approx_allowed": True, "approx_bound": "1e-3", "clause": "softplus 的 log(1+exp) 形式需稳定实现"},
    "logsigmoid": {"approx_allowed": True, "approx_bound": "1e-3", "clause": "logsigmoid 需 log 稳定性"},
    "mish": {"approx_allowed": True, "approx_bound": "1e-3", "clause": "mish 依赖 tanh/softplus 近似"},
    "softsign": {"approx_allowed": True, "approx_bound": "1e-3", "clause": "softsign 为有理近似"},
    "tanhshrink": {"approx_allowed": True, "approx_bound": "1e-3", "clause": "tanhshrink = x - tanh(x)"},
    "elu": {"boundary_exact": True, "clause": "elu 在 x=0 处连续但分段（x>=0 用 x，否则 α(e^x-1)）"},
    "celu": {"boundary_exact": True, "clause": "celu 在 x=0 处分段"},
    "relu": {"boundary_exact": True, "clause": "relu 在 x=0 处分段（f(0)=0）"},
    "relu6": {"boundary_exact": True, "clause": "relu6 在 0 与 6 处分段"},
    "leaky_relu": {"boundary_exact": True, "clause": "leaky_relu 在 x=0 处分段"},
    "hardtanh": {"boundary_exact": True, "clause": "hardtanh 在 ±1 处分段"},
    "hardsigmoid": {"boundary_exact": True, "clause": "hardsigmoid 在 ±3 处分段"},
    "hardswish": {"boundary_exact": True, "clause": "hardswish 在 ±3 处分段"},
    "softshrink": {"boundary_exact": True, "clause": "softshrink 在 ±λ 处连续但分段（|x|<=λ 为 0）"},
    "clamp": {"boundary_exact": True, "clause": "clamp 在 min/max 边界处相等判定"},
    "abs": {"boundary_exact": True, "clause": "abs 在 x=0 处连续但非光滑"},
    "neg": {},
    "cube": {},
    "square": {},
}

#: 融合族的分解（{family} → 语义）。family 是 forms.classify 的第二个返回值。
FAMILY_DECOMPOSITION: dict[str, str] = {
    "layer_norm": "y = layer_norm(x; γ,β,ε=1e-5)，out = act(y)",
    "rms_norm": "y = x / √(mean(x²)+ε) · weight，out = act(y)",
    "add_layer_norm": "y = x + residual；y = layer_norm(y; γ,β,ε=1e-5)；out = act(y)",
    "add_rms_norm": "y = x + residual；y = y / √(mean(y²)+ε) · weight；out = act(y)",
    "fused_add_rms_norm": "y = x + residual；out = y / √(mean(y²)+ε) · weight",
    "skip_layernorm": "y = x + skip；out = layer_norm(y; γ,β,ε=1e-5)",
    "mm": "out = act(A·B)",
    "bmm": "out = act(bmm(A,B))",
    "addmm": "out = act(C + A·B)",
    "gemm_bias": "out = act(A·B + bias)",
    "fused_addmm_bias": "out = act(A·B + bias)",
    "fused_gemm_bias": "out = act(A·B + bias)",
    "residual": "out = act(a + b)",
    "residual_bias": "out = act(a + b + c)",
    "gate×mul": "out = act(a) · b",
    "gate×add_mul": "out = act(a + b) · c",
    "gate×mul_add": "out = act(a) · b + c",
    "glu": "out = a · sigmoid(b)",
    "swiglu": "out = silu(a) · b",
    "geglu": "out = gelu(a) · b",
    "reglu": "out = relu(a) · b",
    "gelu_and_mul": "out = gelu(a) · b",
    "silu_and_mul": "out = silu(a) · b",
    "rotary": "按位置旋转 Q/K（cos/sin 乘加）",
    "beam": "attention 变体（见 attention 骨架）",
}


def _pick_override(form: str, family: str, variant: str) -> dict[str, Any]:
    """按变体名/族名找激活覆盖。"""
    candidates: list[str] = []
    if form in ("fused_norm", "fused_contraction", "fused_elementwise", "gate", "glu"):
        candidates.append(variant)
    if form == "elementwise":
        candidates.extend([family, variant])
    for key in candidates:
        if key in ACTIVATION_OVERRIDES:
            return ACTIVATION_OVERRIDES[key]
    return {}


def contract_for(op: str, category: str, *, width_hint: str | None = None) -> dict[str, Any]:
    """一个算子的契约：形态基础条款 + 变体覆盖 + 旗标。"""
    form, family, variant = forms_mod.classify(op, category)
    base = FORM_CONTRACTS.get(form, {})
    override = _pick_override(form, family, variant)
    flags: dict[str, Any] = dict(base.get("flags") or {})
    for key, value in override.items():
        if key in ("clause", "known_evidence", "approx_bound", "decomposition"):
            continue
        flags[key] = value
    clauses = list(base.get("clauses") or [])
    if form in ("fused_norm", "fused_contraction", "fused_elementwise", "gate", "glu", "attention", "loss"):
        if "decomposition" not in clauses:
            clauses.insert(0, "decomposition")
    if form == "reduction" and variant.startswith("width"):
        flags["width_contract"] = True
        clauses.append("width_and_tail")
    if form == "data_movement" and str(family).startswith("pad"):
        flags["boundary_exact"] = True
    if form == "elementwise" and variant in ("bitwise", "compare"):
        flags["bit_exact"] = True
    if form == "elementwise" and variant == "stochastic":
        flags["stochastic"] = True
        flags["deterministic"] = False

    decomposition = FAMILY_DECOMPOSITION.get(family, "")
    if not decomposition and form in ("fused_norm", "fused_contraction", "fused_elementwise", "gate", "glu"):
        decomposition = FAMILY_DECOMPOSITION.get(family.split("×")[0], "")
    if form == "attention":
        decomposition = "softmax(Q·Kᵀ·scale + mask)·V（causal/packed 为变体）"
    if form == "loss":
        decomposition = "逐元素 loss → reduce(mean/sum)（weight/ignore_index）"

    return {
        "op": op,
        "form": form,
        "family": family,
        "variant": variant,
        "skeleton": base.get("skeleton", ""),
        "clauses": clauses,
        "decomposition": decomposition,
        "override_clause": override.get("clause", ""),
        "known_evidence": override.get("known_evidence", ""),
        "approx_bound": override.get("approx_bound", ""),
        "flags": flags,
    }


def _resolved_forms() -> list[str]:
    return list(FORM_CONTRACTS)


def analyze(cells: list[dict[str, Any]], mismatch: Iterable[str] = ()) -> dict[str, Any]:
    """对 1124 个算子逐条求契约，并汇总旗标/特殊族。"""
    mismatch_set = set(mismatch)
    per_form: dict[str, dict[str, Any]] = {}
    plans: dict[str, dict[str, Any]] = {}
    op_info: dict[str, dict[str, Any]] = {}
    for cell in cells:
        op = cell["op"]
        if op in op_info:
            continue
        info = contract_for(op, str(cell.get("category") or ""))
        op_info[op] = info
        plan = per_form.setdefault(
            info["form"],
            {"ops": 0, "flags": Counter(), "examples": [], "variants": Counter(),
             "mismatch_cells": 0},
        )
        plan["ops"] += 1
        plan["variants"][info["variant"] or "(none)"] += 1
        if len(plan["examples"]) < 5:
            plan["examples"].append(op)
        for key, value in info["flags"].items():
            if value is True:
                plan["flags"][key] += 1
        if info["override_clause"]:
            plans.setdefault(info["override_clause"], {"ops": 0, "examples": []})
            plans[info["override_clause"]]["ops"] += 1
            if len(plans[info["override_clause"]]["examples"]) < 5:
                plans[info["override_clause"]]["examples"].append(op)
    # mismatch join（按 op 前缀映射回 cell）
    op_mismatch: Counter[str] = Counter()
    for ident in mismatch_set:
        op = ident.split("@")[0]
        op_mismatch[op] += 1
    for op, info in op_info.items():
        per_form[info["form"]]["mismatch_cells"] += op_mismatch.get(op, 0)

    flagged: dict[str, list[str]] = defaultdict(list)
    for op, info in op_info.items():
        for key, value in info["flags"].items():
            if value is True:
                flagged[key].append(op)

    contracts = {
        "schema": SCHEMA,
        "operators": len(op_info),
        "cells": len(cells),
        "forms": per_form,
        "clauses_by_family": plans,
        "flagged": {key: sorted(value) for key, value in sorted(flagged.items())},
        "form_contracts": FORM_CONTRACTS,
        "activations": {key: {k: v for k, v in value.items() if k != "known_evidence"}
                        for key, value in ACTIVATION_OVERRIDES.items()},
        "activations_evidence": {key: value["known_evidence"]
                                 for key, value in ACTIVATION_OVERRIDES.items()
                                 if value.get("known_evidence")},
        "mismatch_by_op": dict(op_mismatch),
    }
    return contracts


def render_markdown(data: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    add("# MathForm 契约层（草案 v0）")
    add("")
    add(f"- 算子 {data['operators']} / 测点 {data['cells']}；形态 **{len(data['forms'])}** 个；每个算子都带契约（0 个无契约）")
    add("")
    add("## 1 形态契约（基础条款）")
    add("")
    add("| 形态 | 算子 | 骨架 | 能力 | 旗标族数 | 例 |")
    add("|---|---:|---|---|---:|---|")
    for form, entry in sorted(data["forms"].items(), key=lambda kv: -kv[1]["ops"]):
        base = FORM_CONTRACTS.get(form, {})
        flags = [k for k, v in entry["flags"].items() if v]
        add(f"| {form} | {entry['ops']} | {base.get('skeleton', '')[:70]} | "
            f"{base.get('capability', '')} | {len(flags)} | {', '.join(entry['examples'][:2])} |")
    add("")
    add("## 2 旗标（有特殊语义的算子，必须显式处理）")
    add("")
    add("| 旗标 | 算子数 | 例 |")
    add("|---|---:|---|")
    for key, ops in sorted(data["flagged"].items(), key=lambda kv: -len(kv[1])):
        add(f"| {key} | {len(ops)} | {', '.join(ops[:4])} |")
    add("")
    add("## 3 活跃的变体契约（含 12-12 证据）")
    add("")
    add("| 变体 | 条款 | 已知证据（12-12 all-on 快照） |")
    add("|---|---|---|")
    for key, value in data["activations"].items():
        add(f"| {key} | {value.get('clause', '')[:120]} | {data['activations_evidence'].get(key, '')[:80]} |")
    add("")
    add("## 4 契约 ↔ 已知 mismatch 四簇 + 单点")
    add("")
    add("见 `证据/2026-12-14-v2-gate/contracts/` 与 `升级-v2-失败驱动.md`：hardshrink（0.500=λ）、"
        "gelu/tanh（4.7e-4 / ≤1.5e-3）、归约宽度 @S（1.0–6.7）、pad（2.485）。")
    return "\n".join(lines) + "\n"


def write_outputs(data: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "contracts.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "contracts.md").write_text(render_markdown(data), encoding="utf-8")
    with (out / "contracts.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        import csv

        writer = csv.writer(handle)
        writer.writerow(["form", "ops", "flags", "variants", "mismatch_cells"])
        for form, entry in sorted(data["forms"].items(), key=lambda kv: -kv[1]["ops"]):
            flags = ",".join(k for k, v in sorted(entry["flags"].items()) if v)
            variants = ",".join(f"{k}:{v}" for k, v in sorted(entry["variants"].items())[:6])
            writer.writerow([form, entry["ops"], flags, variants, entry["mismatch_cells"]])


def build(out: str | Path, *, manifest: str | Path | None = None, mismatch_file: str | None = None) -> dict[str, Any]:
    manifest = manifest or (Path(__file__).resolve().parent / "manifest.json")
    cells = forms_mod.load_manifest(manifest)
    mismatch: list[str] = []
    if mismatch_file and Path(mismatch_file).is_file():
        mismatch = [line.strip() for line in Path(mismatch_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    data = analyze(cells, mismatch)
    write_outputs(data, Path(out))
    print(render_markdown(data))
    print(f"wrote {Path(out)}/contracts.json, contracts.md, contracts.csv")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MathForm 契约层（草案 v0）")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--mismatch-file", default="")
    parser.add_argument("--out", default="bench/results/contracts")
    args = parser.parse_args(argv)
    build(args.out, manifest=args.manifest or None, mismatch_file=args.mismatch_file or None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
