# 4 卡下一轮：fused_contraction / fused_norm default recipe gate（2026-12-20）

## 选择对象

- 只选 default coverage = `degenerate`、all-on coverage = `vectorized` 的算子；
- 排除 ids-200 / ids-400 / ids-mismatch50 里出现过的算子；
- 排除名称带 `gelu` / `tanh` / `hardshrink` 的近似/边界风险项（先测 recipe，不混入已知数值风险）；
- 每个 form 选 **12 个不同算子，各取 S 和 M 两个 cell**（24 cell/form）。

选样（sha1 seed `fused-gate-2026-12-20`，按算子族保底 + 权重分配）：

- **fused_contraction**（候选 43 个）：
  `addmm_softshrink`, `bmm_square`, `fused_addmm_bias_cube`,
  `fused_addmm_bias_hardsigmoid`, `fused_addmm_bias_sigmoid`,
  `fused_gemm_bias_clamp`, `fused_gemm_bias_hardswish`,
  `fused_gemm_bias_logsigmoid`, `fused_gemm_bias_silu`, `gemm_bias_cube`,
  `mm_leaky_relu`, `mm_softplus`
- **fused_norm**（候选 31 个）：
  `add_layer_norm_neg`, `add_layer_norm_relu6`, `add_layer_norm_softshrink`,
  `add_rms_norm`, `add_rms_norm_softsign`, `add_rms_norm_square`,
  `fused_add_rms_norm`, `layer_norm_logsigmoid`, `layer_norm_softshrink`,
  `rms_norm_logsigmoid`, `rms_norm_relu6`, `rms_norm_silu`

## A/B

- FC：baseline `validated` vs candidate `validated + NINETOOTHED_ASCENDC_MATMUL=1`
- FN：baseline `validated` vs candidate `validated + NINETOOTHED_ASCENDC_ROWNORM_GENERIC=1`

4 卡，`--chunk 6 --timeout 600 --max-attempts 2 --warmup 2 --iters 8`。
结果由 `fused_gate_followup_opt4.ipynb` 生成（复用已解压的 `bulk-opt4-2026-12-20` 代码）。
