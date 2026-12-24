# 性能篮子：100 点分层采样（`ids-perf100.txt`）

> 2026-12-15 生成；**26 点手工篮子全部保留**（`ids-perf.txt` ⊂ `ids-perf100.txt`）。
> 用途：性能战役日常迭代的分层样本；**不能**用它外推全量 2984 的 geomean 或胜率——全量结论只在 G0/G1/G2 的 2984 全量运行里出。

## 怎么选出来的

- 层 = **form × bucket**（16 形态 × S/M/L/D），共 49 个非空层；每层至少 1 个。
- 26 点手工篮子先放进各层；剩余席位按 `层大小 × form 权重 × bucket 权重` 用 D'Hondt 分配：
  - T1 四个融合形态（fused_contraction / fused_norm / gate / fused_elementwise）权重 **2.0×**；
  - elementwise / reduction **1.2×**；
  - 桶权重 S 1.2 / M 1.0 / L 1.15 / D 0.8。
- 层内按 `P0 → P1 → P2`、再按 `sha1(id)` 稳定排序；无人工挑 cell。
- 复现：`python 九尺参赛/tools/build_perf_basket.py`（只读 manifest，不 import torch）。

## 分布

| form | 数量 | S | M | L | D |
|---|---:|---:|---:|---:|---:|
| elementwise | 26 | 9 | 7 | 9 | 1 |
| fused_contraction | 13 | 5 | 4 | 4 | 0 |
| reduction | 12 | 3 | 3 | 5 | 1 |
| fused_norm | 9 | 3 | 3 | 3 | 0 |
| gate | 6 | 2 | 2 | 2 | 0 |
| contraction | 5 | 1 | 1 | 2 | 1 |
| normalization | 5 | 1 | 1 | 2 | 1 |
| creation | 4 | 1 | 1 | 1 | 1 |
| data_movement | 4 | 1 | 1 | 1 | 1 |
| fused_elementwise | 4 | 1 | 1 | 1 | 1 |
| gather | 3 | 1 | 1 | 1 | 0 |
| glu | 3 | 1 | 1 | 1 | 0 |
| loss | 3 | 1 | 1 | 1 | 0 |
| attention | 1 | 0 | 0 | 0 | 1 |
| scan | 1 | 0 | 0 | 0 | 1 |
| stencil | 1 | 0 | 0 | 0 | 1 |
| **合计** | **100** | **30** | **27** | **33** | **10** |

优先级：P0 46 / P1 20 / P2 34。每个 form 至少 1 个；但 attention/scan/stencil 只有 D 档（语料本身如此）。

## 怎么跑

把 100 点替换 26 点即可（driver 命令不变）：

```bash
$PY -m bench.driver --profile validated --out /data/ntbench/results-perf100 \
  --base-pattern /data/ntpack-v2 --cache-pattern /data/ntbench/cache-{profile}-card{card} \
  --ids-file 上机/ids-perf100.txt --cards 4 --devices 0,1,2,3 \
  --chunk 25 --timeout 600 --warmup 10 --iters 30
```

- 快速回归仍用 **26 点**（约 30–40 分钟/组）；调优迭代用 **100 点**（约 2 倍时间）；结论用 **全量 2984**。
- **宿主开销专用子集**：`ids-perf-host.txt` = 100 点里的 30 个 S + 10 个 M 控制（40 点；是 100 点子集），
  用于 `HOST_FAST=0/1` A/B；方案与命令见 `代码实现/host-fastpath-A-B方案.md`。
- 对外报告必须带 n、分 form、分桶、worst 榜；不能只报篮子 geomean。分层篮子与全量的差异要在 G0 后校准一次（对照全量分布判断是否偏差）。
- 任何 mismatch/error 的 cell 不计入加速；`torch_fallback`/`slow_fallback`/采样<5 按 `rollup` 的 clean 口径剔除。
