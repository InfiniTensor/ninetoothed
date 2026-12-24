# 4 卡 BULK A/B：其他算子 60 点（2026-12-20）

## 目的

用另外 4 张卡做 **`NINETOOTHED_ASCENDC_BULK` 单变量 A/B**：

- baseline：`profile=validated`（BULK=0）
- candidate：`profile=validated` + `--set NINETOOTHED_ASCENDC_BULK=1`

这是「默认标量回退 → 整块 DMA」的优化候选，不是把 all-on 整体开默认。
A/B 使用同一批 cell、同一 4 卡、同样 warmup/iters；结果回来后才决定是否升默认。

## 选样（60 个 cell / 60 个不同算子）

候选池：
- 离线 coverage 中 default verdict = `multicore_scalar` 的 165 个算子；
- 排除 `ids-200`、`ids-400`、`ids-mismatch50` 里出现过的算子；
- 剩下 100 个算子 / 256 个 cell（elementwise 84、gate 5、loss 5、creation 3、
  fused_elementwise 2、normalization 1）。

从候选池抽 **60 个 cell，每个来自不同算子**：

- 按 form 分层，D'Hondt（每 form 至少 1，剩余按候选 cell 数分配）；
- form 内按 bucket 的 cell 分布最大余数分配；
- 同层按 sha1(`bulk-opt4-2026-12-20:<id>`) 稳定排序；全局每个算子只取 1 个 cell。

选样分布：

| form | 选中 |
|---|---:|
| elementwise | 51 |
| loss | 3 |
| gate | 3 |
| creation | 1 |
| normalization | 1 |
| fused_elementwise | 1 |

- bucket：S/M/L/D = **17/18/19/6**
- priority：P0/P1/P2 = **1/7/52**

（候选池排除 200/400 后，P0/P1 的算子本来就少，所以 P2 占比高；
这是**优化定向**样本，不是新的代表性全量样本。）

脚本：`九尺参赛/tools/build_bulk_opt4.py`；每个 cell 的来源层在
`ids-opt4-meta.json`。

## 运行

4 卡实例：`RUN_BULK_OPT4.sh`（`--cards 4 --devices 0,1,2,3`，`--chunk 10`），
先 baseline 再 BULK；两套分别 `results-opt4-base` / `results-opt4-bulk`。
结果文件：`opt4-results.tgz`、`opt4-report-base.md`、`opt4-report-bulk.md`。
