"""forms：把 1124 个算子归约成 N 个数学形态（MathForm），给"统摄"一个可核对的表。

为什么有它（2026-12-14 架构复盘）：

- 语料（1124 算子 / 2984 测点）按"名字"是 1124 个；
- 按"数学骨架"看其实只有十来个：elementwise / reduction / normalization / contraction /
  data movement / stencil / gather / creation / scan / attention / loss，
  以及它们的"模板 × 激活"组合（fused_norm / fused_contraction / fused_elementwise / gate / glu）。
- 报告里"1124 → N"这张表比"609/1124 vectorized"更能解释 NineTooth 在做什么：
  **编译器要覆盖的是形态，不是名字。**

本模块只依赖 manifest（以及可选的 coverage JSON / mismatch id 列表），纯离线、确定性：

    python -m bench.forms --out bench/results/forms
    python -m bench.forms --coverage 覆盖.json --mismatch-file mismatch_ids.txt --out ...

输出 ``forms.json`` / ``forms.md`` / ``forms.csv``。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

#: 语料里出现的激活/阈值函数（fused 模板的变体维度）。按长度倒序匹配，避免 relu/relu6 撞。
ACTIVATIONS: tuple[str, ...] = (
    "hardshrink",
    "hardsigmoid",
    "hardswish",
    "hardtanh",
    "leaky_relu",
    "logsigmoid",
    "softplus",
    "softshrink",
    "tanhshrink",
    "softsign",
    "relu6",
    "sigmoid",
    "square",
    "sigmoid",
    "mish",
    "clamp",
    "cube",
    "silu",
    "gelu",
    "tanh",
    "relu",
    "neg",
    "abs",
    "elu",
)
ACTIVATIONS = tuple(dict.fromkeys(ACTIVATIONS))  # 去重（sigmoid 写了两遍）
_ACT_SET = set(ACTIVATIONS)
_ACTS_SORTED = sorted(ACTIVATIONS, key=len, reverse=True)

#: 纯形态（无激活后缀时）仍是原形态的基；只有带激活后缀或本身带融合语义的才进 fused 形态。
_PURE_WHEN_BARE: dict[str, str] = {
    "layer_norm": "normalization",
    "rms_norm": "normalization",
    "mm": "contraction",
    "bmm": "contraction",
    "addmm": "contraction",
    "gemm_bias": "contraction",
}

LOSS_OPS: frozenset[str] = frozenset(
    {
        "binary_cross_entropy",
        "binary_cross_entropy_with_logits",
        "binary_cross_entropy_with_logits_out",
        "cosine_embedding_loss",
        "cross_entropy",
        "gaussian_nll_loss",
        "hinge_embedding_loss",
        "huber_loss",
        "kl_div",
        "l1_loss",
        "margin_ranking_loss",
        "mse_loss",
        "multi_margin_loss",
        "multilabel_margin_loss",
        "multilabel_soft_margin_loss",
        "nll_loss",
        "poisson_nll_loss",
        "smooth_l1_loss",
        "soft_margin_loss",
    }
)

#: 融合模板（基）→ 形态。base 按长度倒序匹配。
_FUSED_BASES: dict[str, str] = {
    "add_layer_norm": "fused_norm",
    "add_rms_norm": "fused_norm",
    "fused_add_rms_norm": "fused_norm",
    "skip_layernorm": "fused_norm",
    "layer_norm": "fused_norm",
    "rms_norm": "fused_norm",
    "fused_addmm_bias": "fused_contraction",
    "fused_gemm_bias": "fused_contraction",
    "gemm_bias": "fused_contraction",
    "addmm": "fused_contraction",
    "bmm": "fused_contraction",
    "mm": "fused_contraction",
    "residual_bias": "fused_elementwise",
    "residual": "fused_elementwise",
    "gate": "gate",
}
_FUSED_BASES_SORTED = sorted(_FUSED_BASES, key=len, reverse=True)

_COMPARE_RE = re.compile(
    r"^(eq|ne|lt|le|gt|ge|equal|not_equal|less|less_equal|greater|greater_equal|"
    r"isclose|isfinite|isinf|isnan|isneginf|isposinf|logical_\w+|allclose|approx)_?"
)
_BITWISE_RE = re.compile(r"(bitwise_(and|or|xor|not|left_shift|right_shift)|^(and|or|xor|not)$)")
_STOCHASTIC_RE = re.compile(r"dropout|bernoulli|random")
_SELECT_RE = re.compile(r"^(where|masked_fill|masked_scatter|clamp|clip|threshold|select|triu|tril|nan_to_num|diag_embed|pad$)")
_BINARY_NAMES = frozenset(
    {
        "add", "sub", "rsub", "mul", "div", "pow", "fmod", "remainder", "atan2", "hypot",
        "copysign", "maximum", "minimum", "max", "min", "addcdiv", "addcmul", "logaddexp",
        "logaddexp2", "xlogy", "nextafter", "true_divide", "floor_divide", "and", "or", "xor",
    }
)
_UNARY_NAMES = frozenset(
    {
        "abs", "absolute", "acos", "arccos", "acosh", "arccosh", "angle", "asin", "arcsin",
        "asinh", "arcsinh", "atan", "arctan", "atanh", "arctanh", "ceil", "celu", "clamp",
        "cos", "cosh", "deg2rad", "elu", "erf", "erfc", "erfinv", "exp", "exp2", "expm1",
        "floor", "frac", "gelu", "hardshrink", "hardsigmoid", "hardswish", "hardtanh",
        "isneg", "lgamma", "log", "log10", "log1p", "log2", "logsigmoid", "mish", "neg",
        "negative", "positive", "rad2deg", "reciprocal", "rectified", "relu", "relu6",
        "round", "rsqrt", "sigmoid", "sign", "signbit", "sin", "sinc", "sinh", "softplus",
        "softshrink", "softsign", "sqrt", "square", "tan", "tanh", "tanhshrink", "trunc",
        "conj", "real", "imag", "resolve_conj", "nan_to_num", "zeros_like", "ones_like",
    }
)


def _match_activation(suffix: str) -> str | None:
    if suffix in _ACT_SET:
        return suffix
    return None


def _parse_gate(op: str) -> tuple[str | None, str | None]:
    """``gate_<act>_<combo>``；combo ∈ {mul, add_mul, mul_add}。"""
    if not op.startswith("gate_"):
        return None, None
    rest = op[len("gate_") :]
    for combo in ("add_mul", "mul_add", "mul"):
        if rest.endswith("_" + combo):
            act = rest[: -len(combo) - 1]
            if act in _ACT_SET:
                return act, combo
    return None, None


def classify(op: str, category: str) -> tuple[str, str, str]:
    """返回 ``(form, family, variant)``。规则是确定性的、有顺序的；未知归 ``unknown``。"""
    # 组合形态：先匹配，避免被 category 的粗分类吞掉
    if op.startswith(("flash_attention", "scaled_dot_product_attention", "multi_head_attention")):
        return "attention", op, ""
    if op in LOSS_OPS or op.endswith("_loss") or op in ("cross_entropy", "kl_div"):
        return "loss", op, ""
    if op in ("cumsum", "cumprod", "cummax", "cummin", "logcumsumexp"):
        return "scan", op, ""
    if op in ("glu", "geglu", "reglu", "swiglu", "gelu_and_mul", "silu_and_mul", "gelu_and_mul_out"):
        return "glu", op, ""
    if op.startswith("gate_"):
        act, combo = _parse_gate(op)
        if act:
            return "gate", f"gate×{combo}", act
        return "gate", "gate", "?"
    if op == "rotary_embedding":
        return "fused_elementwise", "rotary", ""
    # 融合模板：<base>[_<act>]
    for base in _FUSED_BASES_SORTED:
        if op == base:
            if base in _PURE_WHEN_BARE:
                return _PURE_WHEN_BARE[base], base, ""
            return _FUSED_BASES[base], base, ""
        if op.startswith(base + "_"):
            suffix = op[len(base) + 1 :]
            act = _match_activation(suffix)
            if act:
                return _FUSED_BASES[base], base, act
            if suffix == "out":  # mm_out / bmm_out
                if base in _PURE_WHEN_BARE:
                    return _PURE_WHEN_BARE[base], base, ""
                return _FUSED_BASES[base], base, ""
    # 粗分类
    if category == "pointwise":
        return "elementwise", _elementwise_family(op), _elementwise_variant(op)
    if category == "reduction":
        return "reduction", _reduction_family(op), _reduction_variant(op)
    if category == "normalization":
        return "normalization", op, ""
    if category == "linear":
        return "contraction", _contraction_family(op), ""
    if category == "creation":
        return "creation", op, ""
    if category == "layout":
        form = _layout_form(op)
        return form, op, ""
    if category == "fused/fla":
        return "scan", op, ""
    return "unknown", op, ""


# ------------------------------------------------------------ sub-classifiers


def _elementwise_family(op: str) -> str:
    name = re.sub(r"(_out|_)$", "", op)
    name = re.sub(r"_(scalar|scalar_left|tensor|tensor_)$", "", name)
    return name


def _elementwise_variant(op: str) -> str:
    name = re.sub(r"(_out|_)$", "", op)
    if _STOCHASTIC_RE.search(op):
        return "stochastic"
    if _BITWISE_RE.search(name):
        return "bitwise"
    if name.startswith(("where", "masked", "clamp", "clip", "threshold", "select", "triu", "tril", "nan_to_num")):
        return "select"
    if _COMPARE_RE.match(name) or name.startswith(("is", "greater", "less", "equal", "allclose", "approx")):
        return "compare"
    if "_scalar" in op or name.endswith("_left"):
        return "scalar"
    base = name.split("_")[0]
    if name in _UNARY_NAMES or base in _UNARY_NAMES or name in _ACT_SET:
        return "unary"
    if name in _BINARY_NAMES or base in _BINARY_NAMES:
        return "binary"
    if name.startswith(("add_", "sub_", "mul_", "div_", "max_", "min_", "logaddexp")):
        return "binary"
    return "other"


def _reduction_family(op: str) -> str:
    name = re.sub(r"(_out|_)$", "", op)
    return name


def _reduction_variant(op: str) -> str:
    m = re.search(r"_width(\d+)$", op)
    if m:
        return f"width{m.group(1)}"
    if op.startswith("log_softmax") or op.startswith("_safe_softmax") or op.startswith("softmax"):
        return "softmax"
    if op.startswith("normalize"):
        return "normalize"
    if "norm" in op:
        return "norm"
    return "reduce"


def _contraction_family(op: str) -> str:
    return re.sub(r"(_out|_)$", "", op)


def _layout_form(op: str) -> str:
    probe = op.lstrip("_")
    if ("pool" in probe) or probe.startswith(("conv", "cudnn_conv", "adaptive_", "upsample", "interpolate", "fold", "unfold")):
        return "stencil"
    if op.startswith(("embedding",)):
        return "gather"
    return "data_movement"


# ------------------------------------------------------------ aggregation

HYPOTHESES: dict[str, str] = {
    "hardshrink": "不连续点 |x|=λ：禁止近似；12-12 all-on 有 7 个融合 cell max_abs≈0.500；12-15 渲染当前包为标量严格比较；CPU 边界分析 addmm@M 有 12 个参考值恰为 λ、add_layer_norm@M 最近 4.77e-7 → 支持阈值翻转，待 12/18 A/B",
    "gelu": "近似公式：all-on 实测 4.7e-4；契约需写明近似界与容差",
    "tanh": "近似公式：all-on 实测 ≤1.5e-3；契约需写明近似界与容差",
    "width": "归约宽度/尾块语义：all-on @S 实测 1.0–6.7（不是精度问题）→ 宽度路径契约；已知 22 个 cell",
    "pad": "边界常量/方向：all-on 三处同为 2.485 → 边界契约",
}


def analyze(
    cells: list[dict[str, Any]],
    coverage: dict[str, dict[str, Any]] | None = None,
    mismatch: Iterable[str] = (),
    coverage_allon: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    coverage = coverage or {}
    coverage_allon = coverage_allon or {}
    mismatch_set = set(mismatch)
    forms: dict[str, dict[str, Any]] = {}
    op_form: dict[str, tuple[str, str, str]] = {}
    cells_by_op: dict[str, list[str]] = defaultdict(list)
    for cell in cells:
        op = cell["op"]
        cells_by_op[op].append(cell["id"])
        if op in op_form:
            continue
        op_form[op] = classify(op, str(cell.get("category") or ""))
    op_cells: Counter[str] = Counter({op: len(ids) for op, ids in cells_by_op.items()})
    for op, (form, family, variant) in op_form.items():
        entry = forms.setdefault(
            form,
            {"ops": 0, "cells": 0, "families": set(), "variants": set(), "examples": [],
             "verdicts": Counter(), "verdicts_allon": Counter(), "mismatch_cells": 0,
             "width_variants": set()},
        )
        entry["ops"] += 1
        entry["cells"] += op_cells[op]
        entry["families"].add(family)
        if variant:
            entry["variants"].add(variant)
            if variant.startswith("width"):
                entry["width_variants"].add(variant)
        if len(entry["examples"]) < 6:
            entry["examples"].append(op)
        verdict = coverage.get(op, {}).get("verdict")
        if verdict:
            entry["verdicts"][verdict] += 1
        verdict_allon = coverage_allon.get(op, {}).get("verdict")
        if verdict_allon:
            entry["verdicts_allon"][verdict_allon] += 1
        entry["mismatch_cells"] += sum(1 for cid in cells_by_op[op] if cid in mismatch_set)
    # 汇总成可序列化结构
    payload: dict[str, Any] = {
        "schema": "ntbench-forms/1",
        "operators": len(op_form),
        "cells": len(cells),
        "forms": {},
        "unknown": sorted({op for op, (f, _, _) in op_form.items() if f == "unknown"}),
    }
    for form, entry in sorted(forms.items(), key=lambda kv: -kv[1]["ops"]):
        payload["forms"][form] = {
            "ops": entry["ops"],
            "cells": entry["cells"],
            "families": len(entry["families"]),
            "variants": len(entry["variants"]),
            "verdicts": dict(entry["verdicts"]),
            "verdicts_allon": dict(entry["verdicts_allon"]),
            "mismatch_cells": entry["mismatch_cells"],
            "examples": entry["examples"],
        }
    payload["activations"] = list(ACTIVATIONS)
    payload["fused_bases"] = sorted({base for op, (form, base, _) in op_form.items()
                                     if form in ("fused_norm", "fused_contraction", "fused_elementwise", "gate")})
    payload["hypotheses"] = HYPOTHESES
    return payload


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data.get("cells") or []


def load_coverage(path: str | Path | None) -> dict[str, dict[str, Any]]:
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {row["op"]: row for row in data.get("rows", [])}


def render_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    total_ops = payload["operators"]
    forms = payload["forms"]
    add("# 数学形态归约：1124 个算子 → N 个形态")
    add("")
    add(f"- 算子 {total_ops} 个 / 测点 {payload['cells']} 个；归约为 **{len(forms)} 个形态**"
        f"（平均每形态 {total_ops / max(1, len(forms)):.0f} 个算子）")
    add(f"- 激活变体 {len(payload['activations'])} 种；融合模板基 {len(payload['fused_bases'])} 个")
    add("")
    add("| 形态 | 算子 | 测点 | 族 | 变体 | 默认 vec/ms/deg | 全开 vec/ms/deg | 例 |")
    add("|---|---:|---:|---:|---:|---|---|---|")
    for form, entry in forms.items():
        v = entry["verdicts"]
        a = entry.get("verdicts_allon") or {}
        add(f"| {form} | {entry['ops']} | {entry['cells']} | {entry['families']} | {entry['variants']} | "
            f"{v.get('vectorized', 0)}/{v.get('multicore_scalar', 0)}/{v.get('degenerate', 0)} | "
            f"{a.get('vectorized', 0)}/{a.get('multicore_scalar', 0)}/{a.get('degenerate', 0)} | "
            f"{', '.join(entry['examples'][:3])} |")
    add("")
    if payload["unknown"]:
        add(f"**未归类 {len(payload['unknown'])} 个**：{payload['unknown'][:20]}")
        add("")
    add("## 契约候选（已知失败模式 ↔ 形态）")
    add("")
    add("| 关键变体 | 契约假设 / 证据 |")
    add("|---|---|")
    for key, text in payload["hypotheses"].items():
        add(f"| {key} | {text} |")
    return "\n".join(lines) + "\n"


def write_outputs(payload: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "forms.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "forms.md").write_text(render_markdown(payload), encoding="utf-8")
    with (out / "forms.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["form", "ops", "cells", "families", "variants", "vectorized", "multicore_scalar", "degenerate",
                         "allon_vectorized", "allon_multicore_scalar", "allon_degenerate", "mismatch_cells"])
        for form, entry in payload["forms"].items():
            v = entry["verdicts"]
            a = entry.get("verdicts_allon") or {}
            writer.writerow([form, entry["ops"], entry["cells"], entry["families"], entry["variants"],
                             v.get("vectorized", 0), v.get("multicore_scalar", 0), v.get("degenerate", 0),
                             a.get("vectorized", 0), a.get("multicore_scalar", 0), a.get("degenerate", 0),
                             entry["mismatch_cells"]])


def build(manifest: str | Path, out: str | Path, coverage: str | None = None, mismatch_file: str | None = None,
          coverage_allon: str | None = None) -> dict[str, Any]:
    cells = load_manifest(manifest)
    cov = load_coverage(coverage)
    cov_allon = load_coverage(coverage_allon)
    mismatch: list[str] = []
    if mismatch_file and Path(mismatch_file).is_file():
        mismatch = [line.strip() for line in Path(mismatch_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = analyze(cells, cov, mismatch, coverage_allon=cov_allon)
    write_outputs(payload, Path(out))
    print(render_markdown(payload))
    print(f"wrote {Path(out)}/forms.json, forms.md, forms.csv")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把算子归约成数学形态")
    parser.add_argument("--manifest", default=str(Path(__file__).resolve().parent / "manifest.json"))
    parser.add_argument("--coverage", default="")
    parser.add_argument("--coverage-allon", default="")
    parser.add_argument("--mismatch-file", default="")
    parser.add_argument("--out", default="bench/results/forms")
    args = parser.parse_args(argv)
    build(args.manifest, args.out, coverage=args.coverage or None, mismatch_file=args.mismatch_file or None,
          coverage_allon=args.coverage_allon or None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
