# 50-cell 归因预判（离线 coverage；device A/B 为准）

> 来源：`上机/ids-mismatch50.txt`（12-12 all-on 快照的 50 个 mismatch）；结构判定来自 `证据/2026-12-14-v2-gate/cov-{default,allon}-gate.json`。
> 注意：`vectorized` 是**命中 recipe 的结构判定**，不等于真机一定错或一定对；这里只用于预判。

## 汇总

| 默认口径 | 全开口径 | cell 数 | 含义 |
|---|---|---:|---|
| vectorized | vectorized | 22 | 默认与全开命中同一 recipe；若真机错，默认基线也会错（recipe bug，不只是开关） |
| degenerate | vectorized | 20 | 默认退化/标量，全开才走 recipe；默认 A/B 干净 → 开关/新形态引入 |
| multicore_scalar | vectorized | 7 | 默认多核标量，全开才走 recipe；默认 A/B 干净 → 开关/新形态引入 |
| degenerate | degenerate | 1 | 两套口径都退化；mismatch 来自标量路径或 dtype/容差 |

**默认口径已是 `vectorized` 的 cell：22 / 50** —— 这是 validated 全量可能暴露的已知 recipe 问题（归约宽度/range/aminmax/pad）；其余 28 个是 all-on 新形态/开关带来的风险。

## 逐 cell

| cell | op | 默认 verdict | 默认 recipe | 全开 verdict | 全开 recipe |
|---|---|---|---|---|---|
| `add_layer_norm_gelu@L` | `add_layer_norm_gelu` | degenerate | R3-rownorm | vectorized | R3-rownorm |
| `add_layer_norm_gelu@S` | `add_layer_norm_gelu` | degenerate | R3-rownorm | vectorized | R3-rownorm |
| `add_layer_norm_hardshrink@M` | `add_layer_norm_hardshrink` | degenerate | R3-rownorm | degenerate | R3-rownorm |
| `add_rms_norm_gelu@L` | `add_rms_norm_gelu` | degenerate | R3-rownorm | vectorized | R3-rownorm |
| `add_rms_norm_gelu@M` | `add_rms_norm_gelu` | degenerate | R3-rownorm | vectorized | R3-rownorm |
| `add_rms_norm_gelu@S` | `add_rms_norm_gelu` | degenerate | R3-rownorm | vectorized | R3-rownorm |
| `addmm_hardshrink@L` | `addmm_hardshrink` | degenerate | R4-cube-epilogue | vectorized | R4-cube-epilogue |
| `addmm_hardshrink@M` | `addmm_hardshrink` | degenerate | R4-cube-epilogue | vectorized | R4-cube-epilogue |
| `addmm_tanh@L` | `addmm_tanh` | degenerate | R4-cube-epilogue | vectorized | R4-cube-epilogue |
| `addmv@S` | `addmv` | degenerate | R4-cube-epilogue | vectorized | R4-cube-epilogue |
| `amax_width16@S` | `amax_width16` | vectorized | R2-reduce | vectorized | R2-reduce |
| `amax_width32@S` | `amax_width32` | vectorized | R2-reduce | vectorized | R2-reduce |
| `amax_width64@S` | `amax_width64` | vectorized | R2-reduce | vectorized | R2-reduce |
| `amax_width8@S` | `amax_width8` | vectorized | R2-reduce | vectorized | R2-reduce |
| `amin_width16@S` | `amin_width16` | vectorized | R2-reduce | vectorized | R2-reduce |
| `amin_width32@S` | `amin_width32` | vectorized | R2-reduce | vectorized | R2-reduce |
| `amin_width64@S` | `amin_width64` | vectorized | R2-reduce | vectorized | R2-reduce |
| `aminmax@S` | `aminmax` | vectorized | R2-reduce | vectorized | R2-reduce |
| `bmm_tanh@L` | `bmm_tanh` | degenerate | R4-cube-epilogue | vectorized | R4-cube-epilogue |
| `cosine_similarity@S` | `cosine_similarity` | degenerate | R2-reduce | vectorized | R2-reduce |
| `fused_addmm_bias_hardshrink@L` | `fused_addmm_bias_hardshrink` | degenerate | R6-chain | vectorized | R6-chain |
| `fused_addmm_bias_hardshrink@M` | `fused_addmm_bias_hardshrink` | degenerate | R6-chain | vectorized | R6-chain |
| `fused_addmm_bias_tanh@L` | `fused_addmm_bias_tanh` | degenerate | R6-chain | vectorized | R6-chain |
| `fused_gemm_bias_hardshrink@M` | `fused_gemm_bias_hardshrink` | degenerate | R6-chain | vectorized | R6-chain |
| `fused_gemm_bias_hardshrink@S` | `fused_gemm_bias_hardshrink` | degenerate | R6-chain | vectorized | R6-chain |
| `fused_gemm_bias_tanh@L` | `fused_gemm_bias_tanh` | degenerate | R6-chain | vectorized | R6-chain |
| `gate_gelu_add_mul@L` | `gate_gelu_add_mul` | multicore_scalar | R6-chain | vectorized | R6-chain |
| `gate_gelu_add_mul@M` | `gate_gelu_add_mul` | multicore_scalar | R6-chain | vectorized | R6-chain |
| `gate_gelu_add_mul@S` | `gate_gelu_add_mul` | multicore_scalar | R6-chain | vectorized | R6-chain |
| `gate_gelu_mul@L` | `gate_gelu_mul` | multicore_scalar | R6-chain | vectorized | R6-chain |
| `gate_gelu_mul@M` | `gate_gelu_mul` | multicore_scalar | R6-chain | vectorized | R6-chain |
| `gate_gelu_mul_add@L` | `gate_gelu_mul_add` | multicore_scalar | R6-chain | vectorized | R6-chain |
| `gate_gelu_mul_add@S` | `gate_gelu_mul_add` | multicore_scalar | R6-chain | vectorized | R6-chain |
| `layer_norm_gelu@L` | `layer_norm_gelu` | degenerate | R3-rownorm | vectorized | R3-rownorm |
| `logsumexp_width32@S` | `logsumexp_width32` | degenerate | R2-reduce | vectorized | R2-reduce |
| `logsumexp_width64@S` | `logsumexp_width64` | degenerate | R2-reduce | vectorized | R2-reduce |
| `max_abs_width32@S` | `max_abs_width32` | vectorized | R2-reduce | vectorized | R2-reduce |
| `max_abs_width64@S` | `max_abs_width64` | vectorized | R2-reduce | vectorized | R2-reduce |
| `max_keepdim_width64@S` | `max_keepdim_width64` | vectorized | R2-reduce | vectorized | R2-reduce |
| `max_keepdim_width8@S` | `max_keepdim_width8` | vectorized | R2-reduce | vectorized | R2-reduce |
| `max_width16@S` | `max_width16` | vectorized | R2-reduce | vectorized | R2-reduce |
| `max_width8@S` | `max_width8` | vectorized | R2-reduce | vectorized | R2-reduce |
| `min_keepdim_width64@S` | `min_keepdim_width64` | vectorized | R2-reduce | vectorized | R2-reduce |
| `min_width64@S` | `min_width64` | vectorized | R2-reduce | vectorized | R2-reduce |
| `min_width8@S` | `min_width8` | vectorized | R2-reduce | vectorized | R2-reduce |
| `pad2d_border@D` | `pad2d_border` | vectorized | R7-layout | vectorized | R7-layout |
| `pad3d_last@D` | `pad3d_last` | vectorized | R7-layout | vectorized | R7-layout |
| `pad3d_middle@D` | `pad3d_middle` | vectorized | R7-layout | vectorized | R7-layout |
| `range_width32@S` | `range_width32` | vectorized | R2-reduce | vectorized | R2-reduce |
| `range_width64@S` | `range_width64` | vectorized | R2-reduce | vectorized | R2-reduce |

## 12/18 怎么读结果

1. **22 个默认已 vectorized 的 cell**：若默认 A/B 仍 mismatch → 是默认 recipe 的既有正确性 bug（归约宽度 19 个 + pad 3 个），需要修或列负结果；若默认 A/B 通过 → 说明 12-12 的 mismatch 来自全开附加开关或旧包。
2. **28 个默认未 vectorized 的 cell**：默认 A/B 通过 → mismatch 属于 all-on 新形态（hardshrink / gelu-tanh / addmv 等）；默认 A/B 不通过 → 标量路径或 dtype/容差问题。
3. 记录时连同 `max_abs`、`compare`、`switches` 一起存（`runner.py` 已记），放入 `证据/2026-12-18-真机/`。
