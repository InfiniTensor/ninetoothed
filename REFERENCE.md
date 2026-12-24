# REFERENCE.md

本文件由 `HONOR_CODE.md` 引用，列出本提交使用的全部外部来源与自主贡献边界。

## 1. 外部来源

| # | 名称 | 版本 / 路径 | 用途 |
|---|---|---|---|
| 1 | NineToothed | `github.com/InfiniTensor/ninetoothed`，原始基线 `4295e9c767805b619418f9ab8d0692f186772b1b`，PR 头基于 master（含 #261/#272/#273） | 被优化的编译器本体；上游版权与许可证保留 |
| 2 | ntops.lab | 赛题提供的 1124 个 runnable 算子集合与 2984 测点；`testing/specs` 参考实现 | 算子语料、输入与 PyTorch 参考基线 |
| 3 | CANN / AscendC | CANN 9.0，910B2C 的 `kernel_operator.h`、Compare/Select、ReduceSum/ReduceMax、DataCopy 等接口 | 生成的设备侧内核所用的公开 API |
| 4 | PyTorch / torch_npu | 设备侧与 torch 2.10.0+cpu 参考环境 | 仅作对照基线，不参与产物生成 |
| 5 | 公开技术资料 | CANN / 华为昇腾社区公开接口与调优文档、Triton 官方接口文档 | 查询 API 语义与约束；未拷贝其源码 |
| 6 | 通用 AI 编程助手 | 代码实现、审查与文档整理辅助 | 由参赛者 jsoncrean 指导、审阅并对全部提交负责 |

## 2. 自主贡献清单（非上游原有）

| 层 | 模块 / 文件 | 内容 |
|---|---|---|
| IR | `compiler/redundancy.py`、`compiler/passes.py` | 后端无关的 CSE/DCE、恒等式与冗余读消除 pass；`mem.load` CSE；保留副作用边界 |
| 编译器 | `compiler/driver.py`、`runtime.py`、`fastlaunch.py`、`specialization` 相关接口的使用 | launch 契约缓存、host fast path；运行时 dtype specialization 的配方保留 |
| AscendC 点式 | `backends/emitters/ascendc_vector.py` | Pointwise/Compare+Select recipes、bitwise int16 路径、layout-copy、stride 守卫、flat view fail-closed；本轮修复 ndim≥3 contiguity 守卫 |
| AscendC 归约 | `backends/emitters/ascendc_rowreduce.py` | sum/max/min/mean 等行归约、packed reduce、vecstore、多遍归约；本轮修复 int64 标量参数在 specialization 中被过滤的问题、静态宽度常量折叠，并回退有数值错误的 variance/std |
| AscendC 归一 / 矩阵 | `ascendc_rownorm.py`、`ascendc_matmul.py` 及 `backends/materializers/ascendc.py` | row-norm/cube-epilogue 通道、参数池/启动器修复、bmm 的安全口径 |
| 其他后端 | `backends/emitters/triton.py`、`ssa.py`、`bangc.py`、`cuda.py` 等 | Triton 三规则、发射器去重、ceil 折叠与多后端支持 |
| 评测 | `bench/`、`start_full.py`、`上机/ids-*.txt` | 1124 算子 manifest、逐点 journal、driver、rollup、profile、check_emit、scorecard 与上机清单 |
| 文档 | 本文件、`HONOR_CODE.md`、PR 描述 | 方法、口径、真机结果与未完成事项 |

## 3. 明确排除

- 未把 torch/Triton/catlass 的参考实现直接拷进生成产物；产物只含自身生成的
  AscendC 代码与公开头文件。
- 未使用预置结果或篡改对照数据；不把 torch fallback、slow_fallback 计时算作加速。
- 未把未经真机验证的路线写成成功：GELU erf、全局 bool 输出、variance/std
  recipe、bmm 跨参数模板等已回退或关闭，相关负结果保留在 PR 描述。
- 未修改上游既有版权头或许可证；上游新增的 #261/#272 修复在 PR 分支中保留，
  `compiler/driver.py`、`backends/emitters/triton.py` 的合并已保留双方改动。

## 4. 关联仓库

- 上游仓库：`https://github.com/InfiniTensor/ninetoothed`
- 参赛 fork：`https://github.com/jsoncrean/ninetoothed`
- 提交分支：`2026-autumn-jsoncrean-1-2`
