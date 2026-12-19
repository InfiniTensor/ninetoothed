# 参考资源说明（REFERENCE.md）

赛题：九齿开发赛道 · 赛题 1-2（九齿 NineToothed 编译器优化）
参赛形式：个人参赛
姓名：牟鹏程（GitHub ID：mpc20061227）

本文件按诚信守则“情况 2”填写，逐项列出本次实现过程中参考的外部资源、参考的具体内容与本人独立完成的修改工作。

---

## 参考资源 1：NineTooTouched 仓库（编译器与运行时源码）

1. **资源名称**：InfiniTensor/ninetoothed
2. **资源链接**：https://github.com/InfiniTensor/ninetoothed （基线提交：`4295e9c`）
3. **参考的具体内容**：
   - `src/ninetoothed/compiler/runtime.py`：编译器生成的运行时启动器（launcher）与 prepared-call 缓存机制，包括 `Handle`、`_runtime_wrapper`、`_verified_runtime_launch`、`_PreparedRuntimeLaunch`、`_VerifiedRuntimeCall`、`_RuntimeValueContract`、`_runtime_call_identity`、`_two_tensor_call_identity`、`_arm_prepared_runtime_launch` 及 weakref 驱逐逻辑；
   - `src/ninetoothed/compiler/reductions.py`：归约域分析与调度契约，包括 `ReductionDomain`、`analyze_reductions`、`_domain`、`_consumer_contract`、`_reachable_stores`、`_program_contract`、`_schedule_contract`，以及 `row-vector` 与 `scalar-fallback` 两种调度模式的判定与元数据格式；
   - `src/ninetoothed/backends/materializers/triton.py`：Triton JIT 物化与运行时启动路径，包括 `_materialize`、`_candidate_launch`、`_tuned_runtime_launch`、`_triton_prepare_invocation`、`build_direct_invocation`、`_runtime_vector_validator`、`_runtime_binding_validator`；
   - `src/ninetoothed/compiler/cache.py` 中 `NINETOOTHED_CACHE_DIR` 缓存目录约定，用于基线/优化版隔离复现实验。
4. **本人对参考内容的修改与优化**（均在 `src/` 下新增或修改，详细 diff 见补丁）：
   - **优化一：归约消费者契约与调度扩展**（`compiler/reductions.py`、`backends/materializers/triton.py`）
     - 定位到 `softmax`/`log_softmax` 等算子的 `reduce.max`/`reduce.sum` 结果经广播回写到与输入同形状的 store 时，`_consumer_contract` 直接比较符号形状字符串（输入符号 `...tensor_0_size_1` 与输出符号 `...tensor_1_size_1` 不同）而拒绝 `row-vector` 调度，退回 `scalar-fallback` 标量串行循环 codegen；
     - 扩展 `_consumer_contract`：当 stored value 与 store target 形状同 rank 且不同维度均为符号表达式（非静态值冲突）时允许该广播回写模式，并收集 `(stored_dim, target_dim)` 约束为 `store_shape_constraints`；
     - 在 `ReductionDomain`/`analyze_reductions`/`_schedule_contract` 中携带该约束（并纳入共享调度 key 一致性判断）；
     - 在 Triton 运行时校验器 `_runtime_vector_validator` 中解析 `shape_equal_constraints`，运行时检查两侧 extent 实际相等，不相等时抛出 `ValueError`，保证放松静态符号比较后的运行期安全性（已用输出宽度不匹配的负例验证会被拒绝）。
   - **优化二：编译器生成式启动器的布局结构缓存**（`compiler/runtime.py`、`backends/materializers/triton.py`）
     - 定位到 prepared invocation 缓存键 `_runtime_call_identity` 基于 tensor 对象 `id` 与 weakref 驱逐；ntops.lab 等封装每次调用都会新分配输出张量，导致每次调用都缓存未命中，重复执行 `_public_values` 校验、binding plan、dry-launch，甚至重复 `compile()` 生成 direct invocation，带来约 100–250 μs/次 Python 开销；
     - 在 `runtime.py` 新增 `_structural_tensor_key` / `_structural_value_key` / `_structural_call_identity` / `_structural_alias_key`，以张量类型、shape、stride、dtype、device、storage_offset、标量字面值以及参数间存储别名分区作为结构签名；
     - 为 `_PreparedRuntimeLaunch` 增加 `structural_reusable` 标志（仅当 invocation plan 为静态 direct invocation、无 jagged owner、无重绑定 tensor 时才允许跨新张量对象复用），在 `_verified_runtime_launch` 增加有界布局缓存（LRU 32），命中时直接将新鲜张量参数经生成的 direct invocation 传给底层 launch，保留 alias 相关的候选选择语义；
     - 在 `triton.py` 的 `_tuned_runtime_launch`（多候选自动调优路径）中实现同样的布局缓存，缓存 `(selected candidate, prepared plan)`，使自动调优路径与新输出张量场景同样不再重复 prepare/compile；
     - 同时在 `_runtime_vector_validator` 中保持/加强运行时形状约束校验。
   - 修改统计：3 个文件，+321 / -21 行；未修改 ntops.lab 任何文件。
5. **开源协议类型**：Apache-2.0
6. **补充说明**：无。

---

## 参考资源 2：ntops.lab 仓库（算子集合与验证/基准测试框架）

1. **资源名称**：InfiniTensor/ntops.lab
2. **资源链接**：https://github.com/InfiniTensor/ntops.lab （基线提交：`17b1dbd`）
3. **参考的具体内容**：
   - `src/ntops_lab/operator_manifest.json` 与 `catalog.py`：1124 个 runnable 算子清单与类别划分（pointwise 457、fused/general 283、reduction 177、linear 98、layout 91、creation 11、normalization 6、fused/fla 1）；
   - `src/ntops_lab/kernels/**` 与 `src/ntops_lab/testing/specs/**`：各算子的 NineToothed kernel 写法、输入生成规格与 PyTorch 参考实现（作为正确性与性能对比基准）；
   - `tests/test_operator_gpu_validation.py`：GPU 算子正确性验证入口（`NTOPS_RUN_OPERATOR_VALIDATION=1`）；
   - `README.md` 与 `docs/`：算子实验室说明与缓存/测试方式。
4. **本人对参考内容的修改与优化**：未修改 ntops.lab 任何文件；仅将其作为赛题要求的算子集合、正确性验证与性能基准测试对象。使用其 `testing/specs` 中的 `make_inputs`、`run`、`run_pytorch` 编写了基线/优化版统一基准脚本（`bench_report.py`、`reduction_probe.py`）以及边界测试脚本（`edge_tests.py`）。
5. **开源协议类型**：MIT
6. **补充说明**：无。

---

## 参考资源 3：PyTorch / Triton / CUDA（运行与编译依赖）

1. **资源名称**：PyTorch 2.6.0a0、Triton 3.9.0、NVIDIA CUDA 12.8
2. **资源链接**：
   - https://pytorch.org/
   - https://github.com/triton-lang/triton
   - https://developer.nvidia.com/cuda-toolkit
3. **参考的具体内容**：作为 NineToothed 生成 Triton kernel 的编译/运行环境以及 ntops.lab 正确性验证中的 PyTorch reference；未参考或复制其内部实现代码。
4. **本人对参考内容的修改与优化**：未修改上述任何项目；所有编译器优化均在 NineToothed 仓内独立实现。
5. **开源协议类型**：PyTorch BSD-3-Clause；Triton MIT；CUDA 为 NVIDIA 专有软件（CUDA Toolkit EULA）。
6. **补充说明**：无。

---

## 参考资源 4：AI 编程助手

1. **资源名称**：AI 编程助手（Trae 内置模型）
2. **资源链接**：不适用（工具类资源）
3. **使用方式与范围**：
   - 辅助阅读 NineTooTouched 编译器源码（runtime / reductions / triton materializer）与 ntops.lab 测试框架，梳理 prepared-call 缓存与归约调度流程；
   - 辅助分析性能瓶颈（输出分配导致 prepared cache 失效、broadcast-back 归约拒绝原因）、讨论优化方案与排查编译/运行错误；
   - 辅助编写与修改补丁、基准测试/正确性验证脚本及文档；
   - 辅助在本人租用的 RTX 5090 云端实例上执行编译、基准测试、全量算子验证与日志整理（算力实例由本人租用并提供）。
4. **本人的修改与优化**：
   - 所有提交代码均经本人逐文件审阅确认；设计取舍（仅对静态 direct invocation 启用结构缓存、保留 alias 分区、归约符号约束加运行时校验等）由本人确认后实施；
   - 实验数据（42 算子基线/优化版 A/B、归约隔离对比、全量/边界正确性验证）均由本人在 RTX 5090 实机复现确认后采纳；
   - 实现过程中发现并修正的问题（含 shape 约束在运行时校验、缓存仅对可安全复用的 prepared plan 生效等）由本人核对与确认。
5. **开源协议类型**：不适用
6. **补充说明**：若组委会对 AI 辅助编程的披露口径另有要求，以组委会解释为准。

---

## 未参考的说明

- 未参考其他参赛队伍的代码或成果；
- 未参考 NineTooTouched / ntops.lab 之外的其他编译器框架实现（如 TVM、MLIR 等）的代码片段；
- 未复制任何外部开源项目与本赛题无关的实现代码。
