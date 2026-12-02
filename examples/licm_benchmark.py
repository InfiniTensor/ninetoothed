"""Quantify loop-invariant code motion (LICM) in NineToothed.

This example compares the SSA and generated Triton source of a kernel that
recomputes a loop-invariant scalar expression on every iteration.  Run it with::

    python examples/licm_benchmark.py

It reports three independent measurements, each clearly labelled with what it
does and does not measure:

1. SSA operation counts before/after ``ssa.loop_invariant_motion`` and a
   structured-SSA verification of the transformed program.
2. Generated Triton kernel node counts before/after enabling LICM in the pass
   pipeline.  "Nodes" are assignment statements in the emitted kernel body,
   split into those before the loop and those inside it.
3. A pure-Python ``perf_counter`` microbenchmark of recomputing versus
   hoisting an equivalent invariant expression.  **This is a CPU simulation of
   the instruction pattern, not a GPU kernel latency measurement.**  No GPU
   ``do_bench`` timing is reported here; the host cannot run Triton.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any

from ninetoothed import Tensor
from ninetoothed.compiler.driver import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.loop_invariant import LoopInvariantMotion
from ninetoothed.compiler.passes import PipelineSpec, default_spec
from ninetoothed.frontend.python import from_source
from ninetoothed.ir import TensorSpec, ssa

LICM = "ssa.loop_invariant_motion"


def arrangement(x, out):
    """Tile a 2-D tensor the same way as the tiled-reduction tests."""
    return x.tile((1, 256)).tile((1, -1)), out.tile((1, 256)).tile((1, -1))


def application(x, out):
    """Kernel with a cross-iteration-invariant scalar expression."""
    for i in range(x.shape[0]):
        scale = x.shape[1] + 2
        out[i] = x[i] + scale


def _source_program():
    src = "\ndef apply(x, out):\n    for i in range(x.shape[0]):\n        s = x.shape[1] + 2\n        out[i] = x[i] + s\n"
    tensors = (
        TensorSpec(ndim=2, shape=("m", "k"), dtype="float32", name="x"),
        TensorSpec(ndim=2, shape=("m", "k"), dtype="float32", name="out"),
    )
    return from_source(src, tensors, kind="licm_benchmark")


def _iter_loop_ops(program: ssa.Program) -> int:
    count = 0

    def walk(block):
        nonlocal count
        for op in block.operations:
            if op.opcode == "scf.for":
                for region in op.regions:
                    count += sum(
                        1 for inner in region.operations if inner.opcode != "scf.yield"
                    )
                    for inner in region.operations:
                        for region in inner.regions:
                            walk(region)
            for region in op.regions:
                if op.opcode != "scf.for":
                    walk(region)

    for block in program.blocks:
        walk(block)
    return count


@dataclass(frozen=True)
class SsaEvidence:
    loop_ops_before: int
    loop_ops_after: int
    hoisted: int
    verified: bool


@dataclass(frozen=True)
class SourceEvidence:
    assignments_before_loop: int
    assignments_inside_loop: int
    kernel_lines: int


@dataclass(frozen=True)
class CpuEvidence:
    iterations: int
    trials: int
    recomputed_ms: float
    hoisted_ms: float
    speedup: float


def ssa_evidence() -> SsaEvidence:
    program = _source_program()
    moved = LoopInvariantMotion().run(program, None)
    ssa.verify_program(moved)
    return SsaEvidence(
        loop_ops_before=_iter_loop_ops(program),
        loop_ops_after=_iter_loop_ops(moved),
        hoisted=int(moved.metadata["loop_invariant_motion"]["hoisted"]),
        verified=True,
    )


def _kernel_body(source: str) -> str:
    match = re.search(
        r"def application_kernel\(.*?\n\)(.*?)(?=\ndef |\Z)", source, re.DOTALL
    )
    return match.group(1) if match else source


def _count_assignments(text: str) -> int:
    return len(re.findall(r"^\s+\w+\s*=", text, re.MULTILINE))


def source_evidence(*, licm: bool) -> SourceEvidence:
    passes = list(default_spec("triton").passes)
    pipeline = None
    if licm:
        pipeline = PipelineSpec(
            passes=(passes[0], LICM, *passes[1:]),
            mode="custom",
            reason="quantify LICM",
        )
    request = CompileRequest(
        arrangement=arrangement,
        application=application,
        tensors=(Tensor(2, other=0), Tensor(2)),
        backend="triton",
        pipeline=pipeline,
    )
    compilation = DEFAULT_COMPILER.compile(request)
    body = _kernel_body(compilation.artifact.primary_source)
    before_loop, sep, inside_loop = body.partition("for loop_i")
    return SourceEvidence(
        assignments_before_loop=_count_assignments(before_loop),
        assignments_inside_loop=_count_assignments(inside_loop) if sep else 0,
        kernel_lines=len(body.splitlines()),
    )


def _shape_dim(n: int) -> int:
    return n + 1


def _recompute_in_loop(n: int, iterations: int) -> int:
    total = 0
    for i in range(iterations):
        scale = _shape_dim(n) + 2
        total += scale + i
    return total


def _hoisted(n: int, iterations: int) -> int:
    total = 0
    scale = _shape_dim(n) + 2
    for i in range(iterations):
        total += scale + i
    return total


def cpu_evidence(iterations: int = 2_000_000, trials: int = 7) -> CpuEvidence:
    """Pure-Python timing; NOT a GPU kernel benchmark."""

    def median_ms(fn) -> float:
        samples = []
        for _ in range(trials):
            start = time.perf_counter()
            fn(256, iterations)
            samples.append((time.perf_counter() - start) * 1000)
        samples.sort()
        return samples[len(samples) // 2]

    recomputed = median_ms(_recompute_in_loop)
    hoisted = median_ms(_hoisted)
    return CpuEvidence(
        iterations=iterations,
        trials=trials,
        recomputed_ms=round(recomputed, 3),
        hoisted_ms=round(hoisted, 3),
        speedup=round(recomputed / hoisted, 2),
    )


def collect() -> dict[str, Any]:
    ssa_result = ssa_evidence()
    base = source_evidence(licm=False)
    licm = source_evidence(licm=True)
    return {
        "ssa": asdict(ssa_result),
        "triton_source": {
            "without_licm": asdict(base),
            "with_licm": asdict(licm),
            "in_loop_reduction": base.assignments_inside_loop
            - licm.assignments_inside_loop,
        },
        "cpu_simulation": {
            "note": (
                "Pure-Python perf_counter microbenchmark of an equivalent "
                "instruction pattern; NOT GPU latency and NOT do_bench."
            ),
            **asdict(cpu_evidence()),
        },
        "gpu_do_bench": "not measured: no Triton-capable GPU runtime on this host",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON report")
    args = parser.parse_args()
    report = collect()
    if args.json:
        print(json.dumps(report, indent=2))
        return
    ssa = report["ssa"]
    base = report["triton_source"]["without_licm"]
    licm = report["triton_source"]["with_licm"]
    cpu = report["cpu_simulation"]
    print("LICM benchmark (2026 autumn contest, task 1-2)")
    print(
        f"SSA loop ops: {ssa['loop_ops_before']} -> {ssa['loop_ops_after']} "
        f"(hoisted={ssa['hoisted']}, verify={ssa['verified']})"
    )
    print("Triton kernel assignments:")
    print(
        f"  without LICM: {base['assignments_before_loop']} before / "
        f"{base['assignments_inside_loop']} inside loop"
    )
    print(
        f"  with LICM:    {licm['assignments_before_loop']} before / "
        f"{licm['assignments_inside_loop']} inside loop"
    )
    print(f"  in-loop reduction: {report['triton_source']['in_loop_reduction']}")
    print("CPU simulation (NOT GPU latency):")
    print(
        f"  recomputed {cpu['recomputed_ms']} ms vs hoisted "
        f"{cpu['hoisted_ms']} ms ({cpu['speedup']}x)"
    )
    print(report["gpu_do_bench"])


if __name__ == "__main__":
    main()
