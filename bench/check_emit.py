"""产物自检：不连设备，渲染 AscendC 源码并检查"发射层"的硬约束。

用途（上机前先跑这个，比在设备上等 bisheng 报错便宜）：

    cd /data/ntpack
    python bench/check_emit.py

检查项：
1. cube-epilogue：``<kernel>_cube_epilogue_kernel`` 的定义名与 launch 名必须一致
   （2026-12-11 真机 29–30 个 ``addmm_*`` / ``bmm_*`` 编译失败就是这里少了 ``_kernel``）；
2. ROWNORM_GENERIC（若本机有 ntops.lab）：generic 模板被命中，且 ``__vector__`` 核内
   不出现 ``std::`` / ``numeric_limits`` / ``infinity`` / ``hidden`` 等宿主机符号；
3. 语法：tree-sitter（若安装）对两份产物报 0 个 ERROR 节点。
4. 四类编译前闸门（``emitters/ascendc_gate.py``）：launch 与定义对得上、形参与顶层局部
   不同名、模板占位符已替换、花括号配平——12-11 / 12-12 两次真机编译事故的静态版本。

退出码 0 = 全部通过；1 = 有检查失败。
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACK / "src"))

os.environ.setdefault("NINETOOTHED_ASCENDC_MATMUL", "1")
os.environ.setdefault("NINETOOTHED_ASCENDC_MATMUL_DTYPE_WIDE", "1")
os.environ.setdefault("NINETOOTHED_CATLASS_INCLUDE", "/usr/local/Ascend/catlass/include")
os.environ.setdefault("NINETOOTHED_CACHE_DIR", str(PACK / ".check-emit-cache"))

import ninetoothed  # noqa: E402
import ninetoothed.language as ntl  # noqa: E402
from ninetoothed import Tensor  # noqa: E402
from ninetoothed.compiler import lower  # noqa: E402

FAILURES: list[str] = []


def fail(message: str) -> None:
    FAILURES.append(message)
    print(f"[FAIL] {message}")


def cube_arrangement(a, b, out):
    out_arr = out.tile((64, 64))
    a_arr = a.tile((64, 64)).tile((1, -1)).expand((-1, out_arr.shape[1]))
    a_arr.dtype = a_arr.dtype.squeeze(0)
    b_arr = b.tile((64, 64)).tile((-1, 1)).expand((out_arr.shape[0], -1))
    b_arr.dtype = b_arr.dtype.squeeze(1)
    return a_arr, b_arr, out_arr


def cube_epilogue_application(a, b, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for k in range(a.shape[0]):
        acc += ntl.dot(a[k], b[k])
    out = ntl.where(acc < 0.0, 0.0 - acc, acc).to(ntl.float16)  # noqa: F841


def check_cube_epilogue() -> None:
    artifact = lower(
        cube_arrangement,
        cube_epilogue_application,
        tuple(Tensor(shape=(128, 128), dtype=ninetoothed.float16) for _ in range(3)),
        backend="ascendc",
        platform="ascend-910b2c",
        kernel_name="emit_check",
    )
    source = artifact.primary_source
    _launch_check(source, "cube-epilogue")
    _gate_check(source, "cube-epilogue")

    if "// nt-cube-recipe:" not in source:
        fail("cube recipe 未发射（检查 NINETOOTHED_ASCENDC_MATMUL / CATLASS_INCLUDE）")
        return

    origin = "emit_check_cube_epilogue_kernel"
    definitions = re.findall(r'__global__\s+__vector__\s+void\s+(\w+)\s*\(', source)
    launches = re.findall(r"(\w+_cube_epilogue\w*)\s*<<<", source)

    if origin not in definitions:
        fail(f"收尾 kernel 定义名不是 {origin}：{definitions}")
    if origin not in launches:
        fail(f"收尾 kernel launch 名不是 {origin}：{launches}")
    if definitions and launches and definitions[-1] != launches[0]:
        fail(f"定义名 {definitions[-1]} != launch 名 {launches[0]}")

    body = _vector_body(source, origin)
    if body is None:
        fail(f"找不到 {origin} 的函数体")
        return
    for token in ("std::", "numeric_limits", "infinity", "hidden", "c10::"):
        if token in body:
            fail(f"收尾核内出现宿主机符号 {token!r}")

    _syntax_check(source, "cube-epilogue")
    print(f"[ok] cube-epilogue: {len(source)} B, {origin}")


def _launch_check(source: str, tag: str) -> None:
    """每个 ``<<< >>>`` 启动的内核都必须在同一份源码里有 ``__global__`` 定义。"""
    definitions = set(
        re.findall(r'__global__[^;{]*?\bvoid\s+(\w+)\s*\(', source, re.S)
    )
    launches = set(re.findall(r"\b(\w+)\s*<<<", source))
    missing = sorted(launches - definitions)
    if missing:
        fail(f"{tag} 启动了未定义的内核：{missing}")


def _gate_check(source: str, tag: str) -> None:
    """编译前静态闸门的本地自检（与 materializer 里的是同一个函数）。"""
    from ninetoothed.backends.emitters.ascendc_gate import check_source, format_findings

    findings = [item for item in check_source(source) if item.severity == "error"]
    if findings:
        fail(f"{tag} 代码生成闸门 {len(findings)} 项：\n{format_findings(findings)}")
        return
    print(f"[ok] {tag} 代码生成闸门通过（launch/遮蔽/占位符/花括号）")


def _vector_body(source: str, name: str) -> str | None:
    match = re.search(rf"void\s+{re.escape(name)}\s*\([^)]*\)\s*\{{", source, re.S)
    if match is None:
        return None
    start = match.end()
    depth = 1
    index = start
    while index < len(source) and depth:
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
        index += 1
    return source[start:index] if depth == 0 else None


def _syntax_check(source: str, tag: str) -> None:
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_cpp
    except ImportError:
        print("[skip] tree-sitter 未安装，跳过语法检查")
        return

    normal = re.sub(r"<<<[^;]*?>>>", "", source)
    normal = re.sub(r"\b(?:__gm__|__ubuf__|__aicore__|__global__|__vector__|__simd__|__local__)\b", "", normal)
    parser = Parser(Language(tree_sitter_cpp.language()))
    payload = normal.encode("utf-8")
    tree = parser.parse(payload)
    problems = []

    def walk(node):
        if node.type == "ERROR" or node.is_missing:
            snippet = payload[node.start_byte : node.end_byte].decode("utf-8", "replace")
            problems.append(f"{node.type}@L{node.start_point[0] + 1}: " + " ".join(snippet.split())[:70])
            return
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    if problems:
        fail(f"{tag} 语法检查 {len(problems)} 个 ERROR：{problems[:3]}")


def check_rownorm_generic() -> None:
    repo = Path(os.environ.get("NTOPS_REPO", "")) if os.environ.get("NTOPS_REPO") else None
    if repo is not None and (repo / "src").exists():
        repo = repo / "src"
    if repo is None:
        candidate = PACK.parents[2] / "_nf-repos" / "ntops.lab" / "src"
        repo = candidate if candidate.exists() else None
    if repo is None or not repo.exists():
        print("[skip] 没有 ntops.lab，跳过 ROWNORM_GENERIC 检查")
        return

    sys.path.insert(0, str(repo))
    os.environ["NINETOOTHED_ASCENDC_ROWNORM"] = "1"
    os.environ["NINETOOTHED_ASCENDC_ROWNORM_GENERIC"] = "1"

    import importlib

    captured: list[tuple] = []

    class Stub:
        def __call__(self, *args, **kwargs):
            return None

    real_make = ninetoothed.make
    ninetoothed.make = lambda arrangement, application, tensors, **kw: (
        captured.append((arrangement, application)) or Stub()
    )
    try:
        module = importlib.import_module("ntops_lab.kernels.fused.general.add_layer_norm_abs")
        try:
            import torch

            hidden = 256
            module.run(
                torch.randn(64, hidden),
                torch.randn(64, hidden),
                torch.randn(hidden),
                torch.randn(hidden),
            )
        except Exception as error:  # noqa: BLE001
            print(f"[skip] 调用 add_layer_norm_abs 失败：{type(error).__name__}: {error}")
    finally:
        ninetoothed.make = real_make

    if not captured:
        print("[skip] ntops.lab 未提供 add_layer_norm_abs")
        return

    arrangement, application = captured[-1]
    artifact = lower(
        arrangement,
        application,
        (
            Tensor(shape=(64, 256), dtype=ninetoothed.float32),
            Tensor(shape=(64, 256), dtype=ninetoothed.float32),
            Tensor(shape=(256,), dtype=ninetoothed.float32),
            Tensor(shape=(256,), dtype=ninetoothed.float32),
            Tensor(shape=(64, 256), dtype=ninetoothed.float32),
            Tensor(0, constexpr=True, value=256, name="hidden"),
        ),
        backend="ascendc",
        platform="ascend-910b2c",
        kernel_name="emit_check_rownorm",
    )
    source = artifact.primary_source
    _launch_check(source, "rownorm-generic")
    _gate_check(source, "rownorm-generic")

    if "nt-row-norm-recipe" not in source:
        fail("ROWNORM_GENERIC 未命中 generic 模板")
        return
    name = "emit_check_rownorm_rownorm_kernel"
    body = _vector_body(source, name)
    if body is None:
        fail(f"找不到 {name} 的函数体")
        return
    for token in ("std::", "numeric_limits", "infinity", "hidden", "c10::"):
        if token in body:
            fail(f"row-norm 核内出现宿主机符号 {token!r}")

    _syntax_check(source, "rownorm-generic")
    print(f"[ok] rownorm-generic: {len(source)} B, {name}")


def _ntops_src() -> Path | None:
    repo = Path(os.environ.get("NTOPS_REPO", "")) if os.environ.get("NTOPS_REPO") else None
    if repo is not None and (repo / "src").exists():
        repo = repo / "src"
    if repo is None:
        candidate = PACK.parents[2] / "_nf-repos" / "ntops.lab" / "src"
        repo = candidate if candidate.exists() else None
    if repo is None or not repo.exists():
        return None
    return repo


def check_rowreduce_safe_softmax() -> None:
    """``_safe_softmax``：outrow 模板必须用位模式判 -inf，且核内无宿主机符号。"""
    repo = _ntops_src()
    if repo is None:
        print("[skip] 没有 ntops.lab，跳过 _safe_softmax 检查")
        return

    sys.path.insert(0, str(repo))
    os.environ["NINETOOTHED_ASCENDC_ROWREDUCE"] = "1"
    os.environ["NINETOOTHED_ASCENDC_ROWREDUCE_OUTROW"] = "1"

    import importlib

    captured: list[tuple] = []

    class Stub:
        def __call__(self, *args, **kwargs):
            return None

    real_make = ninetoothed.make
    ninetoothed.make = lambda arrangement, application, tensors, **kw: (
        captured.append((arrangement, application)) or Stub()
    )
    try:
        import torch

        module = importlib.import_module("ntops_lab.kernels.reduction.safe_softmax")
        module.run(torch.randn(64, 64))
    except Exception as error:  # noqa: BLE001
        print(f"[skip] 调用 _safe_softmax 失败：{type(error).__name__}: {error}")
    finally:
        ninetoothed.make = real_make

    if not captured:
        print("[skip] ntops.lab 未提供 _safe_softmax")
        return

    arrangement, application = captured[-1]
    artifact = lower(
        arrangement,
        application,
        (
            Tensor(shape=(64, 64), dtype=ninetoothed.float32),
            Tensor(shape=(64, 64), dtype=ninetoothed.float32),
        ),
        backend="ascendc",
        platform="ascend-910b2c",
        kernel_name="emit_check_safe_softmax",
    )
    source = artifact.primary_source
    _launch_check(source, "rowreduce-safe-softmax")
    _gate_check(source, "rowreduce-safe-softmax")
    name = "emit_check_safe_softmax_rowreduce_kernel"
    body = _vector_body(source, name)
    if body is None:
        fail(f"找不到 {name} 的函数体（_safe_softmax 未命中 outrow 模板）")
        return
    for token in ("std::", "numeric_limits", "infinity", "scalars", "hidden"):
        if token in body:
            fail(f"_safe_softmax 核内出现宿主机符号 {token!r}")
    if "0xFF800000u" not in body:
        fail("_safe_softmax 核内没有位模式 0xFF800000u（-inf 判定可能又回到 std::numeric_limits）")

    _syntax_check(source, "rowreduce-safe-softmax")
    print(f"[ok] rowreduce-safe-softmax: {len(source)} B, {name}")


def main() -> int:
    check_cube_epilogue()
    check_rownorm_generic()
    check_rowreduce_safe_softmax()
    if FAILURES:
        print(f"\n{len(FAILURES)} 项失败")
        return 1
    print("\n全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
