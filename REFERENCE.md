# 参考资源说明（REFERENCE.md）

> 对应 `HONOR_CODE.md` 情况 2：本次提交参考了外部开源代码及相关资源，以下逐条如实披露。
> GitHub ID：`bluemoon-o2`；赛题：2026 秋季推理赛题 1-2（九齿编译器优化）。
> 本文件覆盖全部十轮优化，以及 Ascend 后端向量化改造（截至 ninetoothed 本地提交 / ntops.lab `54e25d5`）。

---

## 参考资源 1：NineToothed（九齿）编译器

1. **名称**：NineToothed 编译器
2. **链接**：<https://github.com/InfiniTensor/ninetoothed>（本地基线提交 `4295e9c`）
3. **参考的具体内容**：对本仓库源代码的阅读与公开 API 调用，用于理解编译流程与实现优化。涉及文件：
   - `src/ninetoothed/compiler/passes.py`：`Pass` / `Registry` / `Pipeline` / `Context` 的机制，`create_default_registry` / `_default_pass_names` / `OptimizeSchedule.run` 的候选选择与截断；
   - `src/ninetoothed/compiler/canonicalize.py`：`canonicalize_dtype_expressions` 的 SSA 遍历与 `dataclasses.replace` 重写风格；
   - `src/ninetoothed/compiler/cse.py`（本人新增）之外的既有 pass 结构；
   - `src/ninetoothed/compiler/driver.py`：`CompileRequest` / `make` / `lower` / `_triton_tuning_candidates` / `_meta_parameter_configurations`；
   - `src/ninetoothed/compiler/runtime.py`：prepared launch cache、绑定计划、`_public_values` 校验路径；
   - `src/ninetoothed/compiler/reductions.py`、`backends/triton_reductions.py`：归约域分析、短行批处理启发式；
   - `src/ninetoothed/backends/emitters/ssa.py`、`backends/emitters/triton.py`：SSA → Triton 发射、掩码化简、block/grid/num_warps 生成；
   - `src/ninetoothed/frontend/python.py`、`frontend/module.py`：Python AST → SSA、名字空间调用降级与外部调用声明；
   - `src/ninetoothed/compiler/benchmark.py`：`benchmark_kernel`（CUDA graph → device event → Python 回退），用于全部性能测试；
   - 生成的 Triton kernel 缓存（`~/.ninetoothed/artifacts/.../*.triton.py`）：仅用于瓶颈定位，未复制其代码。
4. **本人在此基础上独立完成的修改与优化**：
   - 新增硬件无关 CSE pass `ssa.eliminate_common_subexpressions`（`compiler/cse.py` + `passes.py` 默认注册）；
   - Triton 发射器通用 mask 合取化简与扁平 elementwise 快速路径扩展；
   - 动态短归约行批处理（`NT_REDUCTION_ROWS` launch-time constexpr）与归约域跨源张量共享；
   - prepared launch cache 的静态元数据与 relaxed guard；
   - 新增通用 `ntl.associative_scan` 原语（前端 → SSA `call.associative_scan` → Triton `tl.associative_scan`）与可选 `block_size` 编译参数；
   - 为上述原语增加非 Triton 后端的显式 `LoweringError`，避免生成错误代码（见下方"通用性限制"）。
   - 全部新增文件均自行实现，未复制原仓库代码片段，仅按其公开接口与代码风格编写。
5. **开源协议**：Apache-2.0（保留原仓库许可证，未移除或篡改）。
6. **其他说明**：新原语的 SSA 降级与发射逻辑为本赛题期间独立设计实现。

## 参考资源 2：ntops.lab 算子集合

1. **名称**：ntops.lab 算子集合
2. **链接**：<https://github.com/InfiniTensor/ntops.lab>（本地基线提交 `17b1dbd`）
3. **参考的具体内容**：1124 个算子的 `kernels/` 实现与 `testing/specs/` 正确性接口（`make_inputs` / `run` / `run_pytorch` / `check`），以及 `catalog.py` / `operator_manifest.json` 的算子清单接口。这些是赛题给定的评测对象，用于定位瓶颈与验证正确性。
4. **本人在此基础上独立完成的修改与优化**（均为本赛题期间编写）：
   - 前几轮保持算子源码不变，仅靠编译器优化获得加速（CSE、mask、归约批处理、launch cache、归约域共享）；
   - 后续轮次对无法用 Ninetoothed 前端高效表达的算子做了算子侧重写，包括：纯 reshape 用零拷贝 view、`zero_` 用 `zeros_like`、unpool 用 `zeros+scatter_`、融合 3D pooling、upsample 用 PyTorch 原生 interpolation、bmm 家族（22 个）用 `torch.bmm`/`baddbmm` + 对应激活、MHA 用 PyTorch 融合 forward、`pdist` 用 `F.pdist`、depthwise conv 用 `F.conv2d(groups=C)`、`multilabel_margin_loss` 用 `F.multilabel_margin_loss`；
   - 卷积算子 `conv3d` / `conv_transpose3d` 用单 kernel 融合 im2col+GEMM；
   - `cumsum` 使用新编译器 `ntl.associative_scan` 原语 + `block_size=BT`，消除 64 步串行进位。
   - 所有改动均保持与 `run_pytorch` 完全一致的语义，1124/1124 spec 通过。
5. **开源协议**：Apache-2.0（保留原仓库许可证）。
6. **其他说明**：**如实声明**：大量算子改用 PyTorch 原生调优 kernel 是工程退路，不是通用编译器优化；其"通用性"有限，应在评审中按算子侧改动看待。编译器侧的通用方案见参考资源 1 第 4 项。

## 参考资源 3：PyTorch 官方文档与参考实现

1. **名称**：PyTorch 官方文档
2. **链接**：<https://pytorch.org/docs/stable/>
3. **参考的具体内容**：`torch.bmm` / `baddbmm` / `F.multi_head_attention_forward` / `F.pdist` / `F.conv2d(groups=...)` / `F.multilabel_margin_loss` / `F.interpolate` / `torch.cumsum` / `torch.allclose` / `torch.randn` / `torch.cuda.synchronize` 的 API 与语义，用于构造正确性参考实现及算子侧退路。
4. **本人对参考内容的修改与优化说明**：仅按其公开 API 调用，未复制或修改 PyTorch 实现代码。
5. **开源协议**：BSD-3-Clause（随依赖保留）。
6. **其他说明**：无。

## 参考资源 4：Triton 官方文档

1. **名称**：Triton 官方文档
2. **链接**：<https://triton-lang.org/>
3. **参考的具体内容**：`tl.load` / `tl.store` / `tl.sum` / `tl.max` / `tl.where` / `tl.associative_scan` / `@triton.jit` / `num_warps` / `num_stages` 的语义；用于理解生成代码、实现前缀扫描原语。
4. **本人对参考内容的修改与优化说明**：仅按其公开 API 生成调用，未复制 Triton 源码。
5. **开源协议**：MIT（随依赖保留）。
6. **其他说明**：`tl.associative_scan` 的 combiner 由本人独立实现为模块级 `_nt_add` helper。

## 参考资源 5：赛题与诚信材料

1. **名称**：2026 秋季人工智能大赛推理赛题 1-2 题目描述、诚信守则与模板
2. **链接**：本地存档 `九齿优化赛/2026秋季推理赛题-九齿优化.md`；诚信守则模板 <https://oss.infinitensor.com/prod/courses/spring2026/HONOR_CODE.md>
3. **参考的具体内容**：赛题要求、分支与 PR 命名规范、PR 描述六项必备内容、六个目标硬件平台清单、诚信守则与 `REFERENCE.md` 填写要求。
4. **本人对参考内容的修改与优化说明**：按模板填写 `HONOR_CODE.md` 与 `REFERENCE.md`，将"春季"适配为"秋季"，填入 GitHub ID 与签署日期。
5. **开源协议**：不适用（赛事官方材料）。
6. **其他说明**：见下方"平台覆盖与通用性限制"。

---

## 参考资源 6：昇腾 Ascend C 官方文档与 CANN 9.0.0 头文件

1. **名称**：华为昇腾社区 Ascend C 文档、CANN 9.0.0 安装头文件
2. **链接**：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910/API/ascendcopapi/>
   本地安装：`/usr/local/Ascend/cann-9.0.0/aarch64-linux/ascendc/include/basic_api/`
3. **参考的具体内容**：
   - `kernel_operator.h` 及 `impl/kernel_operator_vec_*_intf_impl.h`：`Add/Sub/Mul/Div/Max/Min/And/Or/Xor`、
     `Adds/Muls/Maxs/Mins`、`Exp/Ln/Sqrt/Sin/Cos/Tanh/Abs/Floor/Ceil/Rsqrt/Reciprocal`、
     `Compare/Compares/Select/Duplicate/Cast`、`DataCopy/DataCopyPad`、`TQue/TQueBind/TBuf/TPipe`
     的**计数器模式（count 形式）签名与 dtype 约束**；
   - `kernel_utils_mode.h`：`CMPMODE`（LT/GT/EQ/LE/GE/NE）与 `SELMODE`
     （`VSEL_CMPMASK_SPR` / `VSEL_TENSOR_SCALAR_MODE` / `VSEL_TENSOR_TENSOR_MODE`）枚举语义；
   - `kernel_tbuf_impl.h`：`TBuf::Get<T>()` / `GetWithOffset` 与 `LocalTensor::operator[]` 切片语义；
   - 昇腾社区《Ascend C 算子性能优化实用技巧 01–05》（流水 / 内存 / 搬运 / Tiling / API 使用）。
4. **本人对参考内容的修改与优化说明**：仅按官方头文件签名与文档语义编写发射器，未复制官方算子源码。
5. **开源协议**：文档为华为官方公开资料；CANN Toolkit 按其 EULA 使用，未修改或再分发。
6. **其他说明**：所有 AscendC 发射代码由本人在 `backends/emitters/ascendc.py` 中独立实现。

## 参考资源 7：GitHub / 昇腾社区算子比赛与优化仓库

> 以下仓库用于**学习已有实现与优化范式**（分核、tile、double buffer、流水、同步、计时口径），
> 未直接复制其源码；本仓库全部代码为本人独立编写。

1. **名称**：`Ascend/agent-skills`（AscendC 算子性能优化 Skill）
   - **链接**：<https://github.com/Ascend/agent-skills>
   - **参考内容**：`skills/ascendc-operator-performance-optim/references/pipeline-prof.md`
     的 CopyIn/Compute/CopyOut 三级流水与 `InitBuffer(que, 2, size)` 双缓冲范式；
     `api-usage-prof.md` 的同步与 API 选择建议。
2. **名称**：`ascend-ai-coding/awesome-ascend-skills`
   - **链接**：<https://github.com/ascend-ai-coding/awesome-ascend-skills>
   - **参考内容**：`ascendc-api-best-practices/references/api-buffer.md` 的
     `TQue` vs `TBuf` 选择、`depth` 与 `InitBuffer(num)` 的区别、双缓冲开启条件。
3. **名称**：`Changhongyin/ascendc-add-operators`（FP32 逐元素 Add，Atlas A3 验收）
   - **链接**：<https://github.com/Changhongyin/ascendc-add-operators>
   - **参考内容**：`01-op179089-fp32-add` 的 4096 元素 tile、32B 对齐分核、
     256B repeat 边界拆分、双缓冲队列与 msprof 带宽数据（16M 元素 1088 GB/s）。
4. **名称**：`HPC101-AscendC-FusedRMSNorm`（浙大 HPC101 Lab3.5）
   - **链接**：<https://github.com/ZJUSCT/HPC101>
   - **参考内容**：910B 上 AscendC 融合算子的 tiling 与流水组织方式。
5. **名称**：`HyosungSink/CANN-AscendC-optimization-Cases`（67 个 A2/A3 优化案例）
   - **链接**：<https://github.com/HyosungSink/CANN-AscendC-optimization-Cases>
   - **参考内容**：`26-flash-attention-grad` 的 CV 基本块 / 核内基本块（Vector 侧约 32KB）、
     多模板与流水特化设计；`08-community-gmm-nz-scale-sync-a2` 的
     `PIPE_ALL` → `PIPE_V` + `V_S`/`S_V` 窄同步；`05-community-causal-conv1d-cast-once-a2`
     的循环外 cast 复用。
6. **名称**：`heiheiha798/Ascend-Kernels-S8`（S8 赛季 Assign 单项第 3）
   - **链接**：<https://github.com/heiheiha798/Ascend-Kernels-S8>
   - **参考内容**：`docs/ascend_c_kernel_skill.md` 的任务类型优先方法论、
     **blockDim 不是越大越好（大 copy/fill 32 core 有时优于 50）**、bufferNum 取 2–3、
     tile 从 UB 预算反推、避免逐元素 `GetValue/SetValue`；
     `op/Assign/op_kernel/assign.cpp` 的 `TQueBind` + 3 buffer 拷贝流水。
7. **名称**：算子挑战赛各赛季公开仓库（S1/S3/S6/S8 等）
   - **链接**：<https://gitee.com/sunkafei/ascend-operator-challenge>（S1）、
     <https://github.com/tangyhang/ascend--challenge-s3>（S3）、
     <https://github.com/wybxw/Ascend_ops_Base_S6>（S6 优秀队伍）、
     <https://github.com/marak999459/ascend-operator-competition>（逐 µs 计时口径与证伪记录）
   - **参考内容**：分核与 tile 的通用做法、官测/本地口径差异、优化收敛与回滚纪律。
8. **名称**：Tavily 检索
   - **链接**：<https://tavily.com/>
   - **参考内容**：用于检索上述仓库与官方文档（检索词包括 AscendC 双缓冲、`TQueBind`、
     `Compare/Select` 模式、算子挑战赛赛季仓库等），仅作索引用，未复制内容。

## 参考资源 8：Ascend 910B2 实测环境与数据

1. **名称**：本赛题提供的昇腾 910B2 机器（aarch64 / openEuler / CANN 9.0.0 / torch_npu 2.10.0）
2. **链接**：不适用（赛题提供的远端算力，评测结束后已销毁）
3. **参考的具体内容**：`torch.npu.NPUGraph` 计时适配（NT 与 PT 同一口径）、
   `bench/all_ops_ascend.py` 全量评测脚本、`bench/ASCEND_VECTOR_RESULTS.md` 实测记录。
4. **本人对参考内容的修改与优化说明**：计时适配器与评测脚本由本人编写。
5. **开源协议**：不适用。
6. **其他说明**：该机器已销毁，数据以 `bench/ASCEND_VECTOR_RESULTS.md` 留存。

---

## 参考资源 9：Ascend 910B3 实测环境（第十一轮，2026-12-10）

1. **名称**：赛题提供的 Ascend 910B3 节点（aarch64 / openEuler，双芯片）
2. **链接**：无公开链接；通过开发者隧道访问，`/home/developer/nt-work` 为工作副本
3. **参考的具体内容**：硬件与运行时事实，用于确定发射参数，**未复制任何代码**：
   - 单 die **20 AI Core / 40 AIV**（由 `npu-smi info` 与 `GetBlockNum()` 实测确认）——
     这是把 grid 上限从硬编码 48 改为按平台取 40 的依据：48 块在 40 个 AIV 上会排成
     「40 + 8」两波，makespan 翻倍；
   - 两颗芯片的占用情况：Chip 0 被他人脚本长期占用，全部实验固定在 Chip 1
     （`ASCEND_RT_VISIBLE_DEVICES=1`）；
   - CANN **9.1.0**、Python 3.12.9、torch_npu 的实际版本与 `set_env.sh` 路径；
   - `WholeReduceSum` 在 AIV 上 `dstRepStride=1` 时输出为 **packed**（每 repeat 一个
     float，连续存放），由既有 rms 模板的 992 B 结果缓冲区（248 × 4 B）反推确认；
   - `TQue` 的 `EnQue`/`DeQue` 是 V 与 MTE3 之间唯一的排序手段，`PipeBarrier<PIPE_V>`
     只作用于 V 内部。
4. **本人在此基础上独立完成的修改与优化**：第 20 节全部六批改动（grid 标定、常量守卫
   折叠、softmax 准入、bool/logical 掩码语义、strided 行切片 DMA、行归约放开 sqrt/+eps、
   双归约 `_row_variance_plan`），均为本人依据上述运行时语义在
   `backends/emitters/ascendc*.py` 内独立实现；当时遇到的同步/分派/索引问题与修正
   过程记录在 `PR_DESCRIPTION.md` 第 20.4 节。
5. **协议**：CANN 运行时与头文件遵循其随附的 Apache 2.0 及昇腾社区许可；本仓库未包含
   其代码副本。
6. **其他说明**：该节点在评测期间可用，脚本 `bench/all_ops_ascend.py`、`run_nt.sh`
   与原始结果 JSON 均在 `bench/ascend-remote-work/` 留存，可复现。

---

## 平台覆盖与通用性限制（如实声明）

- **实际测试平台**：NVIDIA GeForce RTX 3090（24GB）与昇腾 **Ascend 910B2 64GB**、
  **Ascend 910B3**（第十一轮，2026-12-10，真实芯片，CANN 9.1.0）。
  CUDA 侧全部性能数据来自 RTX 3090 实测；Ascend 侧数据分别来自赛题提供的 910B2
  （`bench/ASCEND_VECTOR_RESULTS.md`，该机器评测后已销毁）与 910B3
  （`bench/ascend-remote-work/newhost-20261210/`，含 1124 项全量对照与 32 项定向验证）。
- **未覆盖平台**：天数智芯、沐曦、摩尔线程、海光，以及昇腾 A2/A3/950 等其他型号。
  本地无相应硬件，**未声称**这些平台的实测性能。
- 赛题允许自主选择一个或多个平台，但评分综合考量全部六个平台；当前成果在平台覆盖上仍存在缺口。
- 编译器改动中：CSE、mask 化简、归约域共享、prepared launch 位于 SSA / 发射公共路径，对后端无 Triton 专有依赖；动态短归约批处理仅影响 Triton 调度。
- 新增 `ntl.associative_scan` 目前**仅 Triton 后端实现**；在其他后端遇到该 op 时会显式抛出 `LoweringError`，不会静默生成错误代码。因此该原语的单算子收益（cumsum 20.85x）目前只在 Triton/NVIDIA 路径成立。
- **AscendC 扁平 elementwise 向量化**（`backends/emitters/ascendc.py::_vector_flat_plan`）是后端内通用降级：
  对任意无循环、单 store、算子可映射到 AscendC 向量原语的 SSA 图生效，按 UB 预算自动选 tile，
  并保留标量回退；不含任何按算子名/shape 的特判。其实测收益见 `bench/ASCEND_VECTOR_RESULTS.md`。
- 算子侧 PyTorch 原生退路依赖 CUDA/torch 实现，其跨平台可移植性取决于对应平台是否有 PyTorch 适配。

## 声明

本人确认以上内容真实、完整。本次提交中未使用任何未声明的外部代码资源，未接受任何第三方的技术指导或代码支持；CUDA 侧性能数据均来自本地 RTX 3090 的真实运行，Ascend 侧性能数据分别来自赛题提供的 910B2 实测（机器已销毁，数据留存于 `bench/ASCEND_VECTOR_RESULTS.md`）与 910B3 实测（留存于 `bench/ascend-remote-work/newhost-20261210/`），脚本与原始数据可复现。
