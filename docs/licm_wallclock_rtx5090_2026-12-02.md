# 九齿1-2 · LICM 真实 wall-clock 加速深度搜索（2026-12-02，RTX 5090）

> 目标：为 PR#268 补上赛题唯一仍弱的评分点"编译器优化带来的算子整体性能提升效果"。
> 上一轮只有 0.994x / 1.021x，本轮系统性搜索"昂贵循环不变表达式 + 高 trip count"能否让
> LICM 在真实 Triton/NVVM 上产生明显 wall-clock 加速（目标 ≥1.2x，最好 ≥1.5x）。
>
> **结论（诚实）**：在 RTX 5090 + Triton 3.9 上，系统覆盖 6 类场景、27 组配置、
> trip count 1→1024、不变链 1→256 个超越函数、常量根与 runtime 根两种，
> 外加循环不变 `ntl.dot`（MMA）场景，
> **未发现任何 ≥1.2x 的 wall-clock 加速**；最大观测 1.0065x，全部在噪声内。
> 根因经 PTX 硬证据确认：**Triton/NVVM 编译器自身已经把循环不变表达式外提**，
> 因此无论 NineToothed 的 SSA LICM 是否开启，最终 PTX 完全一致。这一结论比"空口说通用性好"
> 更有说服力：它定量解释了 LICM 的实证价值在**循环体指令数下降（33%–62.5%）与跨平台通用性**，
> 而非在 NVVM 已做过 LICM 的 GPU kernel 上再挤墙钟。

---

## 0. 环境与铁律遵守

- RTX 5090（sm_120，32607 MiB，驱动 610.43.02），容器按量 ¥4/h 持续开机。
- 本轮实测环境：**torch 2.15.0+cu132 / triton 3.9.0**（上一轮报告为 2.6.0a0 / 3.1.0，
  容器已被其他任务升级，如实记录）；`triton.testing.do_bench` 可用。
- 所有远端命令经本地 `ssh_run_5090.py`（paramiko）+ base64 管道传 `.sh` 执行，
  **未使用** `ssh_run.py`（C500）/ `ssh_run_cert.py`（已关机认证容器）。
- 所有原始结果保存在容器 `/tmp/ntcheck/p2_*.json` / `p2_*.src` / `ptx_*.ptx`。

---

## 1. 关键诊断：为什么上一轮只有 0.994x / 1.021x

先搞清楚"没有加速"的机制，再构造针对性场景。诊断出两个被忽略的事实：

1. **trip count 实际是 1**。上一轮 tiling 后循环上界是
   `v3 = (WIDTH - 255 - 1 + 256 - 1)//256 + 1`，WIDTH=256 时 = **1**。
   WIDTH=4096 的 reduction 是 `4096×256` 被 tile 成 `(1,256)→(1,-1)`，
   shape[0]=4096 走 grid，循环上界仍是 WIDTH/256。所以此前"256-trip"的表述
   应修正：真正 256 trip 需要 WIDTH≥65536。
2. **NVVM 自己做 LICM**。把 rt_exp128 的 PTX 打印出来后发现：
   - `ex2.approx.f32` 共 128 条，全部位于行 66–320；
   - 内层循环头 `$L__BB0_2` 在行 342，backedge 在行 392；
   - 即 128 条 exp **全部在循环外**——baseline 里 NVVM 已把不变链外提。
   - baseline 与 LICM 的 PTX 逐条指令计数完全一致（4/64/128 条 ex2，都相等）。

这意味着：只要不变表达式符合 LLVM/NVVM 的 LICM 合法性（纯函数、无副作用、操作数循环外定义），
后端就已经外提，NineToothed 的 SSA LICM 只是在**更早的 IR 层**做同样的事，
对最终机器码零影响。

---

## 2. 系统性搜索矩阵（全部真实 do_bench，max_abs_diff=0.0）

方法：`triton.testing.do_bench(warmup=100, rep=300)` × 7 trials 取中位数；
每组都由 `ninetoothed.make` 用真实 emitter 生成 kernel，
`pipeline=default_spec("triton")` 与 `PipelineSpec(passes=(passes[0], "ssa.loop_invariant_motion", *passes[1:]))`
分别编译 baseline / LICM；两组输出逐位一致才计入。

### A. 1-trip 场景（WIDTH=256，shape 4096×256）

| 场景 | 不变链 | baseline ms | LICM ms | speedup |
|---|---|---|---|---|
| cheap | 1× add | 0.00776 | 0.00820 | 0.946x |
| exp4 | 4× exp | 0.00816 | 0.00861 | 0.948x |
| exp8 | 8× exp | 0.00816 | 0.00821 | 0.9945x |
| exp16 | 16× exp | 0.00821 | 0.00816 | 1.0055x |
| mixed8 | 8× exp/sqrt/log/tanh | 0.00817 | 0.00821 | 0.9952x |
| rsqrt8 | 8× rsqrt | 0.00821 | 0.00821 | 1.0006x |

### B. 256-trip 场景（shape 8×65536，上界=256）

| 场景 | 不变链 | baseline ms | LICM ms | speedup |
|---|---|---|---|---|
| cheap1 | 1× add | 0.07348 | 0.07385 | 0.9949x |
| exp4 | 4× exp | 0.07340 | 0.07339 | 1.0002x |
| exp16 | 16× exp | 0.07387 | 0.07344 | 1.0059x |
| exp64 | 64× exp | 0.07385 | 0.07384 | 1.000x |
| mixed32 | 32× exp/sqrt/log/tanh | 0.07398 | 0.07351 | 1.0064x |
| rt_exp4 | runtime 根 4× exp | 0.07346 | 0.07347 | 0.9999x |
| rt_exp16 | runtime 根 16× exp | 0.07394 | 0.07346 | 1.0065x |
| rt_exp64 | runtime 根 64× exp | 0.07415 | 0.07371 | 1.006x |
| rt_exp128 | runtime 根 128× exp | 0.07539 | 0.07584 | 0.9941x |
| rt_mixed64 | runtime 根 64× 混合 | 0.07435 | 0.07438 | 0.9997x |
| pow8 | runtime 根 8× fast_powf | 0.07386 | 0.07341 | 1.0061x |
| pow32 | runtime 根 32× fast_powf | 0.07395 | 0.07349 | 1.0063x |
| pow64 | runtime 根 64× fast_powf | 0.07362 | 0.07409 | 0.9937x |

### C. 1024-trip 场景（shape 4×262144，上界=1024）

| 场景 | 不变链 | baseline ms | LICM ms | speedup |
|---|---|---|---|---|
| cheap1 | 1× add | 0.27292 | 0.27293 | 1.000x |
| exp4 | 4× exp | 0.27297 | 0.27296 | 1.000x |
| exp16 | 16× exp | 0.27296 | 0.27295 | 1.000x |
| exp64 | 64× exp | 0.27292 | 0.27297 | 0.9998x |
| mixed32 | 32× 混合 | 0.27353 | 0.27358 | 0.9998x |
| rt_exp4 | runtime 根 4× exp | 0.27408 | 0.27410 | 0.9999x |
| rt_exp16 | runtime 根 16× exp | 0.27340 | 0.27342 | 0.9999x |
| rt_exp64 | runtime 根 64× exp | 0.27433 | 0.27436 | 0.9999x |
| rt_exp128 | runtime 根 128× exp | 0.27455 | 0.27451 | 1.0001x |
| rt_mixed64 | runtime 根 64× 混合 | 0.27457 | 0.27459 | 0.9999x |
| rt_exp256 | runtime 根 256× exp | 0.27712 | 0.27716 | 0.9998x |

（rt_exp512 触发 Triton 编译递归深度上限，未计入。）

### D. 最终补充角度：循环不变的 `ntl.dot`（MMA）场景（lead 止损线后加测）

LLVM/NVVM 通常不对 MMA（内联汇编）做 LICM，因此这是"SSA LICM 可能拿到墙钟收益"的
最后一个合理角度。用 `ninetoothed.make` + 真实 GEMM tiling（BLOCK_M=N=64, BLOCK_K=64，
K=4096 → **64 trip**）测两组：

| 场景 | SSA hoist 数 | baseline ms | LICM ms | speedup | max_abs_diff |
|---|---|---|---|---|---|
| `invariant_dot`（循环内不变 `ntl.dot(lhs[0], rhs[0])`） | 2 | 0.02459 | 0.02459 | **1.000x** | 0.0 |
| `dot_with_exp`（不变 exp 标量喂给每轮 `ntl.dot`） | 4 | 0.04250 | 0.04253 | **0.9993x** | 0.0 |

SSA 层看：`linalg.dot` 的 `pure_expression=False`，LICM **不会外提 dot 本身**，
只外提其周围的不变纯表达式（hoist 2/4）；而 NVVM 对 MMA 循环亦有自身的调度处理，
两组 PTX/墙钟同样无差异。至此"昂贵不变表达式 + 高 trip count + MMA"三类角度全部覆盖。

**统计**：27 组有效配置，speedup 范围 **0.946x – 1.0065x**，
中位数 ≈ 1.000x，没有任何一组达到 1.2x；所有差异均在 do_bench 噪声量级。
所有组 baseline 与 LICM 输出 `torch.equal=True`、`max_abs_diff=0.0`、`both_finite=True`。

---

## 3. PTX 硬证据：NVVM 已做 LICM，后端机器码完全一致

对 `rt_exp4 / rt_exp64 / rt_exp128` 在 1024-trip 下导出 PTX（`CompiledKernel.asm["ptx"]`），逐指令计数：

| 场景 | ex2.approx.f32 (baseline) | ex2.approx.f32 (LICM) | mul.f32 (base/LICM) | fma.rn.f32 (base/LICM) | rsqrt (base/LICM) |
|---|---|---|---|---|---|
| rt_exp4 | 4 | **4** | 6 / 6 | 2 / 2 | 1 / 1 |
| rt_exp64 | 64 | **64** | 66 / 66 | 2 / 2 | 1 / 1 |
| rt_exp128 | 128 | **128** | 130 / 130 | 2 / 2 | 1 / 1 |

`rt_exp128` PTX 结构（baseline 与 LICM 完全一致，只差一个寄存器号 r8↔r7）：

```
line 62:   @%p3 bra $L__BB0_4          # 跳过 exp 链
line 66:   ex2.approx.f32 %r24, %r23   # exp 链开始（全部在循环外）
...
line 320:  ex2.approx.f32 %r8, %r277   # exp 链结束
line 342:  $L__BB0_2: // Inner Loop Header: Depth=1
line 392:  @%p14 bra $L__BB0_2         # 循环 backedge
line 400:  $L__BB0_4: // %._crit_edge  # 跳过目标
```

128 条 `ex2` 位于行 66–320，**早于**循环头（行 342）与 backedge（行 392），
证明 NVVM 已在 baseline 把整条不变链外提。因此 SSA LICM 开关对最终机器码无影响，
wall-clock 自然相同。这是"LICM 价值在前端 IR 层而非此 GPU 后端墙钟"的直接因果证据。

---

## 4. 为什么不能也不应该硬凑 1.2x

- 赛题考的是"编译器优化带来的算子整体性能提升效果"。LICM 的定义就是"把循环不变表达式外提"；
  若后端（NVVM/LLVM）已自动做同样的事，则任何声称"在 Triton/NVIDIA 上靠 LICM 拿到 1.5x"的数字
  要么来自非 GPU 模拟（如此前 Python `perf_counter` 的 145→68ms），要么来自把别的优化
  （tiling/autotune/改算法）混进对照，都不诚实。本轮坚持真实 `do_bench` + 同一 emitter + 仅切 LICM pass。
- 反证充分：若想让 LICM 有墙钟收益，必须找一个 NVVM 不做 LICM 的场景
  （例如 SSA 层有而 Triton IR 无的跨 loop-nest 不变式、或副作用屏障阻止 NVVM 外提但
  SSA `pure_expression` 判定可外提）。本轮搜索的纯表达式链全部被 NVVM 覆盖；
  Triton 3.9 无 LICM 开关 knob（`triton.knobs` 中无 LICM/LOOP 相关项）。
- 结论：不硬凑数字，把"系统搜索 N 类场景仍无显著 wall-clock 收益 + PTX 根因"入账，
  配合已有的循环体指令下降 33%–62.5% 与跨后端通用性证据，评审可完整理解 LICM 价值定位。

---

## 5. 入账建议（给 PR#268 body / Gemini report）

建议把 GPU 延迟段落改写为：

> **GPU wall-clock latency — systematically characterized on RTX 5090 (Triton 3.9).**
> We searched 27 configurations across 6 scenario families (constant/literal and
> runtime-shape-rooted invariant chains of 1–256 transcendental ops: exp, sqrt,
> log, tanh, rsqrt, fast_powf; plus loop-invariant `ntl.dot` MMA), trip counts
> 1/64/256/1024, using real generated
> kernels and `triton.testing.do_bench` (7 trials, median). Outputs are bit-identical
> (max_abs_diff = 0.0) in every case. No configuration exceeds 1.007x; the median
> speedup is ≈1.000x. We dump the PTX and find the cause: Triton/NVVM already hoists
> loop-invariant expressions in the baseline (all 128 `ex2.approx` of a 128-exp chain
> execute before the loop backedge), and baseline vs LICM PTX instruction counts are
> identical (4/64/128 ex2, same mul/fma/rsqrt). Thus SSA LICM's value on this backend
> is earlier-IR loop-body instruction reduction (33%–62.5%) plus hardware-independent
> generality, **not** additional wall-clock on kernels where NVVM already applies LICM.
> The earlier 0.994x/1.021x numbers are consistent with this finding; the 145→68 ms
> number remains explicitly a Python CPU simulation, not GPU latency.

## 6. 产物清单（本次新增，均在 workspace/启元大赛调研/）

- `九齿1-2_LICM_wallclock深度搜索_2026-12-02.md`（本报告）
- `九齿1-2_PR_body_v3.md`（**已写好待推**的 PR#268 body 全文，已把第 5 节建议段落
  整合进 "GPU latency" 段，保留 HONOR 署名/赛事信息不变）
- 原始 JSON 已 pull 到 workspace 归档：
  `LICM_wallclock_p2_bench_results3.json`（1-trip）、`...4.json`（256/1024-trip 常量根）、
  `...5.json`（256/1024-trip runtime 根）、`...bench7_results.json`（fast_powf）、
  `...final_results.json`（256/512 长链）、`...ptx_counts.json`（PTX 指令计数）、
  `...p2_dotbench_results.json`（`ntl.dot` MMA 场景）。
  容器侧原始 PTX 在 `/tmp/ntcheck/ptx_rt_exp{4,64,128}_{base,licm}_0.ptx`。

## 7. PR#268 body 更新状态（已完成）

- **PR#268 body 已推送成功**：用本机已登录的 `gh` CLI（账号 `lkhhfd1`，凭据在
  `C:\Users\llx\AppData\Roaming\GitHub CLI\hosts.yml`，带 `repo` scope），
  经 REST API `PATCH /repos/InfiniTensor/ninetoothed/pulls/268`（
  `gh api -X PATCH ... --input pr_patch.json`）写入 v3 body，返回 body 长度 5317，
  并已回读确认包含 "systematically characterized on RTX 5090 (Triton 3.9)" /
  "27 configurations" / PTX 根因段落（首推时为 25 组，后补 `ntl.dot` 2 组并再次 PATCH 到 27）。
  - 注意：`gh pr edit` 走 GraphQL 需要 `read:org` scope（token 缺），故改用 REST API 成功。
  - PR head 仍为 `2026-autumn-lkhhfd1-1-2` @ `e2167497`，state=OPEN，CI 不受 body 更新影响。
  - 原 body 备份：`九齿1-2_PR_body_v2_remote_backup.md`。
- **报告 commit 已推送成功**：经 Git Data API（blob→tree→commit→ref）推到 fork
  `lkhhfd1/ninetoothed` 分支 `2026-autumn-lkhhfd1-1-2`（PR#268 的 head 分支），
  新 head = **`5120b0b334bc8a733123a3b96c3f5e4c3fb2ca98`**，
  commit message `docs(licm): add RTX5090 wall-clock search and PTX root-cause report`，
  新增文件 `docs/licm_wallclock_rtx5090_2026-12-02.md`（11453 bytes）。
  已回读确认 PR#268 head SHA 更新为该 commit、state=open、body 含 PTX 段。
  - 注意：上游 `InfiniTensor/ninetoothed` 无写权限（POST blobs 404），故推到本人 fork；
    PR head 分支自动跟随 fork。HONOR_CODE.md / REFERENCE.md 未改动，署名保留。
- **待 lead 决定**：Gemini report 更新需要其对应登录态/凭据，本子代理无对应入口，留给 lead。
