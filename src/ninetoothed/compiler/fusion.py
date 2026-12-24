"""Cost-model-driven fusion planning for pointwise operator groups.

This is the decision layer between the graph/operator descriptions and the
fusion recipes (chain, batch, or none).  It deliberately does not fuse
reductions/linear operators: those are vendor-kernel territory.

The planner is side-effect free and testable without a GPU; callers can feed
it operator descriptions and use the resulting groups to select
``build_chain`` / ``build_batch`` / the ordinary per-operator path.

## 落地：``make_chain``

``plan_fusion`` 只做决策；把决策变成**一个** kernel 由 ``make_chain`` 完成：
它按 ``NINETOOTHED_FUSION=chain`` 开关，把链上各 ``application`` 的函数体用
AST 拼成一个 ``application``（形参改名、中间值变成局部变量），再用现有的
``CompileRequest`` / materialize 通道编成单核。``make()`` 本身完全不变。
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import linecache
import os
import re
import textwrap
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ninetoothed.compiler.cost_model import CostModel, load, total_launch_us

POINTWISE = "pointwise"
HEAVY = frozenset({"reduction", "linear", "normalization", "layout"})

#: Fusion is only proposed when the estimated gain clears this bar.
MIN_SPEEDUP = 1.05

#: 融合开关：``"0"``（默认，关闭）/ ``"chain"``（启用单核链融合）/ ``"batch"``（只做规划）。
FUSION_ENV = "NINETOOTHED_FUSION"
FUSION_OFF = "0"
FUSION_CHAIN = "chain"
FUSION_BATCH = "batch"
FUSION_MODES = (FUSION_OFF, FUSION_CHAIN, FUSION_BATCH)

#: 单链最多拼多少个算子。链越长单核收益越大，但编译时间与寄存器压力线性增长；
#: 典型链长 2~8（与 planner 的 batch 上限一致），上限放宽到 32 以便实验。
MAX_CHAIN = 32


@dataclass(frozen=True)
class OpSpec:
    """One operator as seen by the fusion planner."""

    name: str
    kind: str = POINTWISE
    elements: int = 0
    dtype: str = "float32"
    shape: tuple[Any, ...] = ()
    depends_on: tuple[int, ...] = ()


@dataclass(frozen=True)
class FusionPlan:
    """Groups of operator indices and the reason for the decision."""

    mode: str
    groups: tuple[tuple[int, ...], ...] = ()
    reason: str = ""
    estimated_speedup: float = 1.0
    estimated_saved_us: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _dtype_bytes(dtype: str) -> int:
    lower = str(dtype).lower()
    if "64" in lower:
        return 8
    if "16" in lower:
        return 2
    if "8" in lower:
        return 1
    return 4


def _chain_ok(operations: Sequence[OpSpec]) -> bool:
    if len(operations) < 2:
        return False

    first = operations[0]
    for index, operation in enumerate(operations):
        if operation.kind != POINTWISE:
            return False
        if operation.shape != first.shape or operation.dtype != first.dtype:
            return False
        if index and operation.depends_on != (index - 1,):
            return False

    return True


def _independent_ok(operations: Sequence[OpSpec], max_batch: int) -> bool:
    if not 2 <= len(operations) <= max_batch:
        return False

    first = operations[0]
    for operation in operations:
        if operation.kind != POINTWISE:
            return False
        if operation.shape != first.shape or operation.dtype != first.dtype:
            return False
        if operation.depends_on:
            return False

    return True


def _estimate_chain(operations: Sequence[OpSpec], model: CostModel, bandwidth_gbps: float) -> tuple[float, float]:
    count = len(operations)
    elements = max(operation.elements for operation in operations)
    dtype_bytes = _dtype_bytes(operations[0].dtype)
    bytes_per_pass = elements * dtype_bytes
    bandwidth_bytes_per_us = bandwidth_gbps * 1_000.0  # 1 GB/s == 1000 bytes/us
    memory_us = 2 * bytes_per_pass / max(bandwidth_bytes_per_us, 1.0)
    launch = total_launch_us(model, 2, fetch_stream=True)

    separate = count * launch + count * memory_us
    fused = launch + memory_us
    saved = separate - fused

    return (separate / fused if fused else 1.0), saved


def _estimate_batch(operations: Sequence[OpSpec], model: CostModel) -> tuple[float, float]:
    count = len(operations)
    launch = total_launch_us(model, 2, fetch_stream=True)
    separate = count * launch
    batched = launch
    saved = separate - batched

    return (separate / batched if batched else 1.0), saved


def plan_fusion(
    operations: Sequence[OpSpec],
    *,
    model: CostModel | None = None,
    bandwidth_gbps: float = 1_000.0,
    max_batch: int = 8,
) -> FusionPlan:
    """Choose chain / batch / none for a sequence of operator descriptions.

    - A dependent pointwise chain with the same shape/dtype -> ``chain``.
    - Independent pointwise operators with the same signature -> ``batch``.
    - Reductions/linear/layout or mixed shapes -> ``none`` (vendor boundary).
    """
    if not operations:
        return FusionPlan(mode="none", reason="no operations")

    if any(operation.kind != POINTWISE for operation in operations):
        return FusionPlan(mode="none", reason="heavy operators are not fused")

    resolved = model if model is not None else load()

    if _chain_ok(operations):
        speedup, saved = _estimate_chain(operations, resolved, bandwidth_gbps)

        if speedup >= MIN_SPEEDUP:
            return FusionPlan(
                mode="chain",
                groups=(tuple(range(len(operations))),),
                reason="dependent pointwise chain: one launch and one memory pass",
                estimated_speedup=speedup,
                estimated_saved_us=saved,
                metadata={"bandwidth_gbps": bandwidth_gbps, "elements": operations[0].elements},
            )

        return FusionPlan(mode="none", reason="chain gain is below the threshold")

    if _independent_ok(operations, max_batch):
        speedup, saved = _estimate_batch(operations, resolved)

        if speedup >= MIN_SPEEDUP:
            return FusionPlan(
                mode="batch",
                groups=(tuple(range(len(operations))),),
                reason="independent same-signature pointwise operators: one launch",
                estimated_speedup=speedup,
                estimated_saved_us=saved,
                metadata={"max_batch": max_batch},
            )

        return FusionPlan(mode="none", reason="batch gain is below the threshold")

    return FusionPlan(mode="none", reason="operators are not a chain or a homogeneous batch")


# ---------------------------------------------------------------------------
# 落地：make_chain —— 把逐算子 application 拼成单 application，编译成单核
# ---------------------------------------------------------------------------

#: application 里出现这些调用名，就说明它不是纯逐元素算子（规划器会拒绝融合）。
_HEAVY_CALLS = {
    "sum": "reduction",
    "max": "reduction",
    "min": "reduction",
    "mean": "reduction",
    "prod": "reduction",
    "any": "reduction",
    "all": "reduction",
    "argmax": "reduction",
    "argmin": "reduction",
    "cumsum": "reduction",
    "cumprod": "reduction",
    "amax": "reduction",
    "amin": "reduction",
    "var": "reduction",
    "std": "reduction",
    "matmul": "linear",
    "dot": "linear",
    "mm": "linear",
    "bmm": "linear",
    "addmm": "linear",
    "softmax": "normalization",
    "log_softmax": "normalization",
    "layer_norm": "normalization",
    "rms_norm": "normalization",
    "batch_norm": "normalization",
    "permute": "layout",
    "transpose": "layout",
    "reshape": "layout",
    "view": "layout",
    "pad": "layout",
    "gather": "layout",
    "scatter": "layout",
    "interpolate": "layout",
}

_SPACE = re.compile(r"\s+")
_TENSOR_SIZE = re.compile(r"[A-Za-z0-9_]*tensor_\d+_size_\d+")
_BLOCK_SYMBOL = re.compile(r"[A-Za-z0-9_]*BLOCK_SIZE_\d+")


def fusion_mode() -> str:
    """读取融合开关；未设置等价于 ``"0"``。"""
    return (os.environ.get(FUSION_ENV, FUSION_OFF) or FUSION_OFF).strip().lower()


def _log(message: str) -> None:
    print(f"[ninetoothed.fusion] {message}")


class _Renamer(ast.NodeTransformer):
    """按映射把 ``Name`` 改成新名字；未映射的名字（如 ``ntl``）保持原样。"""

    def __init__(self, mapping: Mapping[str, str]):
        self.mapping = mapping

    def visit_Name(self, node):
        replacement = self.mapping.get(node.id)

        if replacement is None:
            return node
        return ast.copy_location(ast.Name(id=replacement, ctx=node.ctx), node)


def _application_source(application) -> str:
    try:
        return textwrap.dedent(inspect.getsource(application))
    except (OSError, TypeError) as error:
        raise ValueError(
            f"无法读取 application {getattr(application, '__name__', application)!r} 的源码："
            f"需要是真实文件里定义过的函数（{error}）"
        ) from error


def _function_node(application) -> ast.FunctionDef:
    tree = ast.parse(_application_source(application))
    node = next((item for item in tree.body if isinstance(item, ast.FunctionDef)), None)

    if node is None:
        raise ValueError(
            f"application {getattr(application, '__name__', application)!r} 的源码里没有函数定义"
        )
    return node


def _parameters(node: ast.FunctionDef) -> tuple[str, ...]:
    arguments = node.args

    if arguments.kwonlyargs or arguments.vararg or arguments.kwarg:
        raise ValueError("make_chain 不支持带 *args/**kwargs/仅关键字参数的 application")

    return tuple(argument.arg for argument in (*arguments.posonlyargs, *arguments.args))


def classify_application(application) -> str:
    """按 application 源码里的调用名判断算子类别（默认视为逐元素）。"""
    for node in ast.walk(_function_node(application)):
        if not isinstance(node, ast.Call):
            continue

        if isinstance(node.func, ast.Attribute):
            name = node.func.attr
        elif isinstance(node.func, ast.Name):
            name = node.func.id
        else:
            continue

        kind = _HEAVY_CALLS.get(name)

        if kind is not None:
            return kind
    return POINTWISE


def _unpack_item(item, index):
    if not isinstance(item, (tuple, list)) or len(item) != 2:
        raise ValueError(f"chain[{index}] 必须是 (arrangement, application) 二元组")

    arrangement, application = item

    if not callable(arrangement) or not callable(application):
        raise ValueError(f"chain[{index}] 的 arrangement/application 都必须是可调用对象")

    return arrangement, application


def _chain_parameters(chain) -> tuple[tuple[str, ...], ...]:
    parameters = []

    for index, item in enumerate(chain):
        _, application = _unpack_item(item, index)
        names = _parameters(_function_node(application))

        if len(names) < 2:
            raise ValueError(
                f"chain[{index}] 的 application 只有 {len(names)} 个形参；"
                "约定最后一个形参是输出，至少需要 1 入 1 出"
            )

        parameters.append(names)
    return tuple(parameters)


def _chain_wiring(parameters: Sequence[Sequence[str]]):
    """推导每个算子消费哪些链级外部输入。

    约定：
    * 第 0 个算子的输入全部是链级外部输入；
    * 第 i(>0) 个算子的第 0 个输入接上一个算子的输出（不是外部输入）；
    * 其余输入是链级外部输入，**按形参名去重**——同名视为同一个张量，
      所以 ``add(x, b)`` 与 ``mul(x, b)`` 复用同一个 ``b``，不会重复占位。
    """
    externals: list[str] = []
    wiring = []

    for index, names in enumerate(parameters):
        inputs = names[:-1]

        if index:
            inputs = inputs[1:]

        slots = []

        for name in inputs:
            if name not in externals:
                externals.append(name)
            slots.append(externals.index(name))

        wiring.append((index > 0, tuple(slots)))

    return tuple(wiring), tuple(externals)


def _assigns(application_output: str, node: ast.FunctionDef) -> bool:
    for statement in ast.walk(node):
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
            targets = (statement.target,)
        else:
            continue

        for target in targets:
            if isinstance(target, ast.Name) and target.id == application_output:
                return True

    return False


def _locals_of(node: ast.FunctionDef) -> set[str]:
    names = set()

    for item in ast.walk(node):
        if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store):
            names.add(item.id)

    return names


@dataclass(frozen=True)
class SplicedChain:
    """拼接结果：单 application + 它的源码与参数布局。"""

    application: Any
    source: str
    externals: tuple[str, ...]
    output: str
    steps: tuple[str, ...]
    arities: tuple[int, ...]


def _splice_chain(chain, parameters, wiring, kernel_name: str) -> SplicedChain:
    """把链上各 application 的函数体按顺序拼成一个 application 源码并 exec 出来。"""
    _, externals_source = _chain_wiring(parameters)
    externals = tuple(f"in{index}" for index in range(len(externals_source)))
    output = "out"
    arities = tuple(len(names) - 1 for names in parameters)
    body: list[str] = []
    steps: list[str] = []
    namespace: dict[str, Any] = {}

    for index, ((_, application), names, (uses_previous, slots)) in enumerate(
        zip(chain, parameters, wiring)
    ):
        node = _function_node(application)
        output_parameter = names[-1]

        if not _assigns(output_parameter, node):
            raise ValueError(
                f"chain[{index}] 的 application 没有给输出形参 `{output_parameter}` 赋值，无法拼接"
            )

        mapping: dict[str, str] = {}

        if uses_previous:
            mapping[names[0]] = f"v{index - 1}"

        offset = 1 if uses_previous else 0

        for position, slot in enumerate(slots):
            mapping[names[position + offset]] = externals[slot]

        step = output if index == len(chain) - 1 else f"v{index}"
        mapping[output_parameter] = step

        for name in _locals_of(node):
            mapping.setdefault(name, f"t{index}_{name}")

        transformer = _Renamer(mapping)

        for statement in node.body:
            body.append("    " + ast.unparse(transformer.visit(statement)))

        steps.append(step)
        namespace.update(
            {
                name: value
                for name, value in getattr(application, "__globals__", {}).items()
                if not name.startswith("__")
            }
        )

    source = f"def {kernel_name}({', '.join((*externals, output))}):\n" + "\n".join(body) + "\n"
    filename = (
        "<ninetoothed.fusion.chain:"
        f"{kernel_name}:{hashlib.sha256(source.encode('utf-8')).hexdigest()[:12]}>"
    )
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)

    import ninetoothed.language as ntl

    namespace.setdefault("ntl", ntl)
    exec(compile(source, filename, "exec"), namespace)
    application = namespace[kernel_name]
    application.__name__ = kernel_name
    application.__qualname__ = kernel_name

    return SplicedChain(
        application=application,
        source=source,
        externals=externals,
        output=output,
        steps=tuple(steps),
        arities=arities,
    )


def _normalized_tile_shape(tile) -> str:
    """把 tile 形状规范化：符号名（BLOCK/size）不同但结构相同即视为同一个 tile。"""
    text = str(getattr(tile, "shape", tile))
    text = _TENSOR_SIZE.sub("SIZE", text)
    text = _BLOCK_SYMBOL.sub("BLOCK", text)
    return _SPACE.sub("", text)


def _fused_arrangement(chain, arities: Sequence[int], wiring):
    """合成单个 arrangement：逐算子调用它自己的 arrangement 求 tile，并统一成一类 tile。

    为什么要统一：每个 arrangement 通常用到自己模块的 ``BLOCK_SIZE`` 符号；若各算子
    的符号不同，产物会给每个张量生成独立的 BLOCK 启动参数，绑定不一致时逐元素掩码
    会错。这里以第 0 个 arrangement 的第一个输入 tile 为规范 tile，其余张量复用它的
    深拷贝，因此整个融合核只有**一个** BLOCK 符号。
    """

    def arrangement(*specs):
        if len(specs) < 2:
            raise ValueError("融合 arrangement 至少需要 1 个输入张量与 1 个输出张量")

        externals, output = specs[:-1], specs[-1]
        canonical = None
        shapes: list[str] = []

        for index, ((per_operator, _), (uses_previous, slots)) in enumerate(
            zip(chain, wiring)
        ):
            arguments = []

            if uses_previous:
                arguments.append(copy.deepcopy(output))

            arguments.extend(copy.deepcopy(externals[slot]) for slot in slots)
            arguments.append(copy.deepcopy(output))

            arranged = per_operator(*arguments)
            arranged = arranged if isinstance(arranged, tuple) else (arranged,)

            if len(arranged) != arities[index] + 1:
                raise ValueError(
                    f"chain[{index}] 的 arrangement 返回 {len(arranged)} 项，"
                    f"但 application 需要 {arities[index] + 1} 个参数"
                )

            produced = arranged if index == 0 else arranged[1:]
            shapes.extend(_normalized_tile_shape(tile) for tile in produced)

            if canonical is None:
                canonical = produced[0]

        distinct = sorted(set(shapes))

        if len(distinct) > 1:
            raise ValueError(
                "链上 arrangement 的 tile 形状不一致，无法融合成单核："
                f"{distinct[:2]}；请让所有 arrangement 使用同一 tile 形状"
            )

        return tuple(copy.deepcopy(canonical) for _ in specs)

    return arrangement


def _operations(chain, arities, *, elements: int) -> list[OpSpec]:
    shape = (elements,) if elements else ()
    operations = []

    for index, ((_, application), _arity) in enumerate(zip(chain, arities)):
        operations.append(
            OpSpec(
                name=getattr(application, "__name__", f"op{index}"),
                kind=classify_application(application),
                elements=elements,
                dtype="float32",
                shape=shape,
                depends_on=((index - 1,) if index else ()),
            )
        )

    return operations


def _request(
    arrangement,
    application,
    tensors,
    *,
    backend,
    platform,
    compute_arch,
    caller,
    kernel_name,
    backend_options,
    num_warps=None,
    num_stages=None,
    max_num_configs=None,
    pipeline=None,
    pass_options=None,
):
    from ninetoothed.compiler.driver import CompileRequest

    return CompileRequest(
        arrangement=arrangement,
        application=application,
        tensors=tuple(tensors),
        backend=backend,
        platform=platform,
        compute_arch=compute_arch,
        caller=caller,
        kernel_name=kernel_name,
        num_warps=num_warps,
        num_stages=num_stages,
        max_num_configs=max_num_configs,
        pipeline=pipeline,
        pass_options=pass_options,
        backend_options=dict(backend_options) if backend_options else None,
    )


def _materialize(compilation, *, caller, output_dir):
    """与 ``make()`` 一致：torch caller 走 jit，其余走 aot（需要 output_dir）。"""
    from ninetoothed.compiler.driver import DEFAULT_COMPILER

    mode = "jit" if caller == "torch" else "aot"

    if mode == "aot" and output_dir is None:
        raise ValueError("caller != 'torch' 时 make_chain 需要 output_dir（AOT 物化）")

    return DEFAULT_COMPILER.materialize(compilation, output_dir=output_dir, mode=mode)


class ChainKernel:
    """``make_chain`` 的返回值：可像普通 kernel 一样调用，也带产物信息便于审计。

    * ``mode``：``"chain"``（单核）或 ``"fallback"``（planner 拒绝后逐算子编译）；
    * ``plan``：``FusionPlan``，可打印 ``mode/reason/estimated_speedup``；
    * ``application_source``：拼出来的单 application 源码（fallback 时为空）；
    * ``source`` / ``launchers`` / ``kernel_entries``：产物级证据（launcher 数、核入口数）。

    ``dry_run=True`` 时只编译不物化，``__call__`` 会给出明确错误。
    """

    def __init__(
        self,
        *,
        mode: str,
        plan: FusionPlan,
        kernel_name: str,
        arities: Sequence[int],
        wiring: Sequence[Any],
        application_source: str = "",
        compilations: Sequence[Any] = (),
        handle=None,
        steps: Sequence[Any] = (),
        externals: Sequence[str] = (),
        reason: str = "",
    ):
        self.mode = mode
        self.plan = plan
        self.kernel_name = kernel_name
        self.arities = tuple(arities)
        self.wiring = tuple(wiring)
        self.application_source = application_source
        self.compilations = tuple(compilations)
        self._handle = handle
        self._steps = tuple(steps)
        self.externals = tuple(externals)
        self.reason = reason

    @property
    def source(self) -> str:
        return "\n".join(compilation.artifact.primary_source for compilation in self.compilations)

    @property
    def launchers(self) -> int:
        """launcher 数：CUDA/AscendC 数 ``extern "C" int launch_``，Triton 数 launcher 定义。"""
        source = self.source
        return source.count('extern "C" int launch_') + source.count("def launch_")

    @property
    def kernel_entries(self) -> int:
        """核入口数：CUDA/AscendC 的 ``__global__`` 与 Triton 的 ``@triton.jit``。"""
        source = self.source
        return source.count("__global__") + source.count("@triton.jit")

    def __call__(self, *args, **kwargs):
        if kwargs:
            raise TypeError("ChainKernel 只接受位置参数（与 kernel(x, b, out) 一致）")

        if self.mode == FUSION_CHAIN:
            if self._handle is None:
                raise RuntimeError("dry_run=True 的 ChainKernel 不可执行；去掉 dry_run 再编译一次。")
            return self._handle(*args)

        if not self._steps or any(step is None for step in self._steps):
            raise RuntimeError("dry_run=True 的 ChainKernel 不可执行；去掉 dry_run 再编译一次。")

        return self._call_fallback(args)

    def _call_fallback(self, args):
        externals, output = args[:-1], args[-1]
        expected = max((slot for _, slots in self.wiring for slot in slots), default=-1) + 1

        if len(externals) != expected:
            raise TypeError(
                f"链需要 {expected + 1} 个张量（{expected} 个外部输入 + 输出），实际 {len(args)} 个"
            )

        value = None

        for index, (uses_previous, slots) in enumerate(self.wiring):
            inputs = []

            if uses_previous:
                inputs.append(value)

            inputs.extend(externals[slot] for slot in slots)

            target = output if index == len(self._steps) - 1 else output.new_empty(output.shape)
            self._steps[index](*inputs, target)
            value = target

        return output

    def __repr__(self) -> str:
        return (
            f"ChainKernel(mode={self.mode!r}, kernel_name={self.kernel_name!r}, "
            f"kernels={len(self.compilations)}, launchers={self.launchers})"
        )


def _make_fused_chain(
    chain,
    tensors,
    parameters,
    wiring,
    arities,
    plan,
    *,
    name,
    backend,
    platform,
    compute_arch,
    caller,
    dry_run,
    output_dir,
    tuning,
    backend_options,
):
    from ninetoothed.compiler.driver import DEFAULT_COMPILER

    spliced = _splice_chain(chain, parameters, wiring, name)
    expected = len(spliced.externals) + 1

    if len(tensors) != expected:
        raise ValueError(
            f"tensors 数量与链不匹配：需要 {expected} 个（{len(spliced.externals)} 个外部输入 + 1 个输出），"
            f"实际 {len(tensors)} 个"
        )

    request = _request(
        _fused_arrangement(chain, arities, wiring),
        spliced.application,
        tensors,
        backend=backend,
        platform=platform,
        compute_arch=compute_arch,
        caller=caller,
        kernel_name=name,
        backend_options=backend_options,
        **tuning,
    )
    compilation = DEFAULT_COMPILER.compile(request)
    handle = None if dry_run else _materialize(compilation, caller=caller, output_dir=output_dir)

    return ChainKernel(
        mode=FUSION_CHAIN,
        plan=plan,
        kernel_name=name,
        arities=arities,
        wiring=wiring,
        application_source=spliced.source,
        compilations=(compilation,),
        handle=handle,
        externals=spliced.externals,
    )


def _fallback_specs(tensors, wiring):
    expected = max((slot for _, slots in wiring for slot in slots), default=-1) + 1
    externals, output = tensors[:-1], tensors[-1]

    if len(externals) != expected:
        raise ValueError(
            f"tensors 数量与链不匹配：需要 {expected + 1} 个，实际 {len(tensors)} 个"
        )

    specs = []

    for uses_previous, slots in wiring:
        arguments = []

        if uses_previous:
            arguments.append(copy.deepcopy(output))

        arguments.extend(copy.deepcopy(externals[slot]) for slot in slots)
        arguments.append(copy.deepcopy(output))
        specs.append(tuple(arguments))

    return tuple(specs)


def _make_fallback_chain(
    chain,
    tensors,
    parameters,
    wiring,
    arities,
    plan,
    *,
    name,
    backend,
    platform,
    compute_arch,
    caller,
    dry_run,
    output_dir,
    tuning,
    backend_options,
):
    from ninetoothed.compiler.driver import DEFAULT_COMPILER

    compilations = []
    steps = []

    for index, ((arrangement, application), app_tensors) in enumerate(
        zip(chain, _fallback_specs(tensors, wiring))
    ):
        request = _request(
            arrangement,
            application,
            app_tensors,
            backend=backend,
            platform=platform,
            compute_arch=compute_arch,
            caller=caller,
            kernel_name=f"{name}_step{index}",
            backend_options=backend_options,
            **tuning,
        )
        compilation = DEFAULT_COMPILER.compile(request)
        compilations.append(compilation)
        steps.append(
            None if dry_run else _materialize(compilation, caller=caller, output_dir=output_dir)
        )

    return ChainKernel(
        mode="fallback",
        plan=plan,
        kernel_name=name,
        arities=arities,
        wiring=wiring,
        compilations=tuple(compilations),
        steps=tuple(steps),
        reason=plan.reason,
    )


def make_chain(
    chain,
    tensors,
    *,
    backend=None,
    platform=None,
    compute_arch=None,
    kernel_name=None,
    caller="torch",
    elements=None,
    dry_run=False,
    output_dir=None,
    num_warps=None,
    num_stages=None,
    max_num_configs=None,
    pipeline=None,
    pass_options=None,
    **backend_options,
):
    """把 ``[(arrangement, application), ...]`` 编成**一个** kernel。

    开关 ``NINETOOTHED_FUSION``：

    * ``"0"``（默认）：直接报错，提示需要 ``NINETOOTHED_FUSION=chain``；
    * ``"chain"``：先用 :func:`plan_fusion` 判模式，``chain`` 时拼接成单 application 单核；
      planner 判 ``none``（含 reduction/linear 等重算子）时回落为逐算子编译并打印原因；
    * ``"batch"``：只做规划，抛 ``NotImplementedError`` 并附 ``FusionPlan``。

    参数约定：每个 ``application`` 的**最后一个形参是输出**，其余是输入；第 0 个算子的
    输入全部是链级外部输入，第 i(>0) 个算子的第 0 个输入接上一个算子的输出，其余输入按
    **形参名去重**后追加为链的外部输入（同名 = 同一个张量）。``tensors`` 的顺序因此是
    ``(外部输入..., 输出)``，例如 ``abs(x) -> add(x, b) -> relu`` 是 ``(x, b, out)``。

    ``dry_run=True`` 只编译到源码（不调用厂商编译器），返回的 :class:`ChainKernel` 不可调用。
    """
    switch = fusion_mode()

    if switch == FUSION_OFF:
        raise RuntimeError(
            "make_chain 已关闭：需要 NINETOOTHED_FUSION=chain"
            f"（当前 NINETOOTHED_FUSION={os.environ.get(FUSION_ENV, FUSION_OFF)!r}）。"
            "默认路径 make() 行为不变。"
        )

    if switch not in FUSION_MODES:
        raise ValueError(
            f"未知的 NINETOOTHED_FUSION={switch!r}；可用值：{', '.join(FUSION_MODES)}"
        )

    chain = tuple(chain)

    if not 2 <= len(chain) <= MAX_CHAIN:
        raise ValueError(f"chain 长度必须在 2~{MAX_CHAIN} 之间，实际 {len(chain)}")

    tensors = tuple(tensors)
    parameters = _chain_parameters(chain)
    wiring, external_names = _chain_wiring(parameters)
    arities = tuple(len(names) - 1 for names in parameters)
    plan = plan_fusion(_operations(chain, arities, elements=elements or 0))
    tuning = {
        "num_warps": num_warps,
        "num_stages": num_stages,
        "max_num_configs": max_num_configs,
        "pipeline": pipeline,
        "pass_options": pass_options,
    }

    name = kernel_name or f"fused_chain_{len(chain)}"

    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"kernel_name 必须是合法标识符，实际 {name!r}")

    if switch == FUSION_BATCH:
        raise NotImplementedError(
            "batch 融合当前只做规划、尚未落地："
            f"plan.mode={plan.mode!r}, groups={plan.groups}, reason={plan.reason!r}"
        )

    if plan.mode != FUSION_CHAIN:
        _log(f"planner 拒绝融合，回落为逐算子编译：mode={plan.mode!r}（{plan.reason}）")
        return _make_fallback_chain(
            chain,
            tensors,
            parameters,
            wiring,
            arities,
            plan,
            name=name,
            backend=backend,
            platform=platform,
            compute_arch=compute_arch,
            caller=caller,
            dry_run=dry_run,
            output_dir=output_dir,
            tuning=tuning,
            backend_options=backend_options,
        )

    _log(
        "planner 判定 chain："
        f"{len(chain)} 个算子 → 1 个 kernel（外部输入 {list(external_names)}，"
        f"estimated {plan.estimated_speedup:.2f}x）"
    )
    return _make_fused_chain(
        chain,
        tensors,
        parameters,
        wiring,
        arities,
        plan,
        name=name,
        backend=backend,
        platform=platform,
        compute_arch=compute_arch,
        caller=caller,
        dry_run=dry_run,
        output_dir=output_dir,
        tuning=tuning,
        backend_options=backend_options,
    )
