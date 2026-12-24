# 上机一页纸（12/18 窗口·4 卡）

> 前提：当前提交包已传到设备 `/data/ntpack-v2`（整目录，含 `bench/`、`src/`、`上机/`）。
> 解释器：`/usr/local/python3.11.15/bin/python3.11`；语料：`/data/ntops.lab`。
> 目标：**① 50-cell 默认口径归因 → ② validated 全量 2984 → ③（可选）26 点性能协议**。
> 失败时**只加证据、不编数字**：能跑多少写多少（`rollup` 会把已落盘的全部计入）。

## 0 环境（2 分钟）

```bash
cd /data/ntpack-v2
PY=/usr/local/python3.11.15/bin/python3.11
$PY -c "import torch, torch_npu; print('torch', torch.__version__)"
npu-smi info | head -20
# 四卡健康（~40s；任一 BAD 先别开跑）
for d in 0 1 2 3; do
  env ASCEND_RT_VISIBLE_DEVICES=$d PYTHONUTF8=1 $PY -c "
import torch, torch_npu
a=torch.randn(1024,device='npu:0'); b=torch.empty(1024,device='npu:0').normal_(); torch.npu.synchronize(); print('dev$d ok')" || echo "dev$d BAD"
done
```

驱动自检（不占卡，秒级）：
```bash
$PY bench/selftest.py | tail -3        # 期望：全部通过（42 条）
$PY bench/check_emit.py | tail -3      # 期望：全部通过
$PY -m bench.driver --profile validated --out /tmp/dry --ids-file 上机/ids-perf.txt --cards 1 --dry-run
```

## 1 第 1 步：50-cell 默认口径 A/B（≈10–20 分钟，1 卡）

```bash
$PY -m bench.driver --profile validated --out /data/ntbench/results-mismatch-ab \
  --base-pattern /data/ntpack-v2 --cache-pattern /data/ntbench/cache-{profile}-card{card} \
  --cards 1 --devices 0 --ids-file 上机/ids-mismatch50.txt \
  --chunk 10 --timeout 300 --warmup 2 --iters 8 --probe-every 2
```

看结果：
```bash
$PY -m bench.rollup --results /data/ntbench/results-mismatch-ab --out /data/ntbench/rollup-mismatch-ab | sed -n '1,40p'
```
**要的那句话**：50 个在默认口径下有 `ok` 几个、`mismatch` 几个、`error` 几个。
- **先看 `上机/归因-50cell.md`**：50 个 all-on mismatch 中 **22 个在默认口径已是 vectorized**
  （19 个归约宽度/range/aminmax + 3 个 pad），**28 个默认是 degenerate / multicore_scalar**（all-on 新形态/开关）。
- 若 `mismatch` = 0 → 可以写"默认口径在这 50 个上 0 mismatch；mismatch 全在 all-on 诊断通道"（validated 全量还要再确认）。
- 若 > 0 → 记下 id 与 `max_abs`：**落在 22 个 vectorized 里的 = 默认 recipe 的既有正确性 bug（不是开关引入）**；
  落在其余 28 个里的 = 标量路径 / all-on 新形态；两路都要按四簇 + 单点契约（hardshrink/gelu/宽度/pad；addmv@S）归因。

## 2 第 2 步：validated 全量 2984（4 卡，2.5–4 h）

```bash
cd /data/ntpack-v2
setsid nohup $PY -m bench.driver --profile validated --out /data/ntbench/results-validated-v2 \
  --base-pattern /data/ntpack-v2 --cache-pattern /data/ntbench/cache-{profile}-card{card} \
  --cards 4 --devices 0,1,2,3 --chunk 25 --timeout 900 --max-attempts 2 \
  --warmup 2 --iters 8 --probe-every 3 \
  > /data/drive-validated.log 2>&1 < /dev/null &
echo "driver pid=$!"
```

监控（每 20–30 分钟一次）：
```bash
tail -2 /data/drive-validated.log
wc -l /data/ntbench/results-validated-v2/journal/*.jsonl 2>/dev/null | tail -1
```
- 正常：`pending` 递减；`rc=0`；挂掉的块会 `suspect=...`、块长减半、下一轮补。
- 若日志出现 `codegen gate failed`：`pkill -f bench.driver`，记下规则名；重开时加 `--env NINETOOTHED_CODEGEN_GATE=warn`（先别改代码）。
- 若卡住（20 min 无进展且无 `bisheng` 子进程）：`pkill -9 -f 'cardN.*run_task'` 只会杀这一块，driver 继续；实在不动就 `pkill -f bench.driver` 后用同一命令重开（journal 续跑，幂等）。
- 完成后看：
```bash
$PY -m bench.rollup --results /data/ntbench/results-validated-v2 --out /data/ntbench/rollup-validated | sed -n '1,60p'
```

**验收**：`state.json` 的 `remaining` = 0（或列出剩余）；`rollup-validated/report.md` 出状态/失败/mismatch/性能四节；若还有 remaining，重开同一命令一次即可续跑。

## 3 第 3 步（可选）：性能协议（26 点快速回归 / 100 点分层迭代，4 卡）

快速回归用 **26 点**（`上机/ids-perf.txt`，约 30–40 分钟/组）；日常调优建议用 **100 点分层篮子**
（`上机/ids-perf100.txt`，26 点是它的子集；按 form×bucket 分层、T1 融合形态 2× 权重，
说明见 `上机/ids-perf100-说明.md`）。同一篮子跑 3 组：`validated`、`all-on`、`validated + HOST_FAST=0`：
```bash
for tag in default allon hostfast0; do
  extra=""; prof=validated
  [ $tag = allon ] && prof=all-on
  [ $tag = hostfast0 ] && extra="--env NINETOOTHED_HOST_FAST=0"
  $PY -m bench.driver --profile $prof --out /data/ntbench/results-perf-$tag \
    --base-pattern /data/ntpack-v2 --cache-pattern /data/ntbench/cache-{profile}-card{card} \
    --cards 4 --devices 0,1,2,3 --ids-file 上机/ids-perf.txt \
    --chunk 13 --timeout 600 --warmup 10 --iters 30 $extra || break
  $PY -m bench.rollup --results /data/ntbench/results-perf-$tag --out /data/ntbench/rollup-perf-$tag | tail -20
done
```
（不做也不影响中期报告；做了就能回答"对称口径下到底谁快"。）

宿主 fastpath 的专项 A/B 用 `上机/ids-perf-host.txt`（30 S + 10 M 控制），
方案与命令见 `代码实现/host-fastpath-A-B方案.md`。

rowreduce 输出写回开关 A/B（实验，默认关）：在上面的命令加
`--env NINETOOTHED_ASCENDC_ROWREDUCE_VECSTORE=1`；先按
`代码实现/rowreduce-向量写回-方案.md` §4 做归约 family 的 `bad=0`，再上 100 点对比。
**验证前不要写进默认 profile。**

## 4 数据回拉（5 分钟）

```bash
tar czf /data/12-18-results.tgz \
  /data/ntbench/results-mismatch-ab /data/ntbench/rollup-mismatch-ab \
  /data/ntbench/results-validated-v2 /data/ntbench/rollup-validated \
  /data/drive-validated.log 2>/dev/null
# 若有性能：再加 /data/ntbench/results-perf-* /data/ntbench/rollup-perf-*
```
把 `12-18-results.tgz` 下载到本机 `C:\Users\86153\Downloads\`。我归档进 `九尺参赛/证据/2026-12-18-真机/` 并用 `rollup/forms/contracts` 回填数字口径表与报告 §3.4.3（真机）和摘要。

## 5 失败处置速查

| 现象 | 处理 |
|---|---|
| `codegen gate failed` | 记录规则/cell；重开加 `--env NINETOOTHED_CODEGEN_GATE=warn` |
| 某卡探针连续失败 | driver 会让它退出，其余卡继续；不用救 |
| 全卡挂住 | `pkill -f bench.driver`，同一命令重开（journal 续跑） |
| 时间不够 | 先保证第 1 步；第 2 步能跑多少算多少（`rollup` 会报完成度） |
| 设备数据回拉失败 | 至少下载 `rollup-validated/` 与 journal（便宜、信息全） |
