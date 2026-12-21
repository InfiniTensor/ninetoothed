"""Triton backend implementation.

The backend lowerer is intentionally SSA-first.  It does not classify kernels
by operator family before emitting code; it delegates to the unified SSA
emitter, whose dispatch unit is a single SSA operation.
"""

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Mapping

from ninetoothed.backends.core import (
    Artifact,
    Backend,
    Capability,
    Target,
)
from ninetoothed.backends.emitters.triton import emit
from ninetoothed.compiler.effects import is_pointwise_expression
from ninetoothed.compiler.layout import LayoutTransfer
from ninetoothed.compiler.passes import (
    Context,
    OptimizeSchedule,
    ScheduleCandidate,
)
from ninetoothed.ir import Kernel

if TYPE_CHECKING:
    from ninetoothed.compiler.passes import Registry


DEFAULT_ROW_VECTOR_WARPS = (4, 8, 1)
CUDA_WARP_SIZE = 32


def default_cuda_row_vector_extent(metadata, requested_warps):
    """Return the extent of a CUDA row vector using the compiler's warp search."""
    if requested_warps is not None or not metadata.get("program_mode", {}).get(
        "vector"
    ):
        return None

    profile = metadata["target"]["profile"]

    if profile["name"] != "generic" and profile["accelerator_vendor"] != "nvidia":
        return None

    schedule = metadata["ssa_schedule"]

    if schedule.get("num_warps") != DEFAULT_ROW_VECTOR_WARPS:
        return None

    reduction = schedule["reduction"]

    if reduction["mode"] == "row-vector":
        return reduction["extent"]

    return None


class TritonBackend(Backend):
    name = Target.TRITON
    capability = Capability(
        name=name,
        emits_source=True,
        can_execute=True,
        requires_external_compiler=True,
        notes=(
            "Unified SSA backend; Triton source is generated from SSA operations.",
            "No source passthrough or kernel-specialized fallback is used.",
        ),
    )

    def emit(self, kernel: Kernel) -> Artifact:
        return emit(kernel)


class TritonOptimizeSchedule(OptimizeSchedule):
    name = "ssa.triton.optimize_schedule"
    supported_backends = (Target.TRITON,)

    def run(self, program, context):
        program = super().run(program, context)
        schedule = dict(program.metadata["schedule"])
        rows = independent_rows_per_program(program, schedule, context)

        if rows == 1:
            return program

        schedule["rows_per_program"] = rows

        if schedule.get("num_warps") == DEFAULT_ROW_VECTOR_WARPS:
            schedule["num_warps"] = 4
        return replace(
            program, metadata=dict(program.metadata) | {"schedule": schedule}
        )

    def lower_row_group(self, program, schedule, context):
        from ninetoothed.backends.triton_reductions import analyze_block_reductions

        return analyze_block_reductions(program, context, allow_row_vector=True) | {
            "mapping": "block-vector"
        }

    def schedule_candidates(
        self,
        analysis: Mapping[str, Any],
        schedule: Mapping[str, Any],
        context: Context,
    ) -> tuple[ScheduleCandidate, ...]:
        if schedule.get("granularity") == "layout-transfer":
            transfer = schedule.get("layout_transfer")

            if not isinstance(transfer, LayoutTransfer) or not transfer.requires_tiling:
                return ()
            return (
                ScheduleCandidate(
                    name="transpose-16x16",
                    schedule={
                        "tile": {"block_m": 16, "block_n": 16},
                        "num_warps": 4,
                        "num_stages": 1,
                    },
                    tags=("layout-transfer", "default"),
                ),
                ScheduleCandidate(
                    name="transpose-32x32",
                    schedule={
                        "tile": {"block_m": 32, "block_n": 32},
                        "num_warps": 8,
                        "num_stages": 1,
                    },
                    tags=("layout-transfer", "throughput"),
                ),
            )

        del analysis, context

        if schedule.get("granularity") != "blocked-linalg":
            return ()
        return (
            ScheduleCandidate(
                name="balanced",
                schedule={
                    "tile": {"block_m": 32, "block_n": 32, "block_k": 32},
                    "num_warps": 4,
                    "num_stages": 3,
                },
                tags=("default", "tensor-core"),
            ),
            ScheduleCandidate(
                name="small",
                schedule={
                    "tile": {"block_m": 16, "block_n": 16, "block_k": 32},
                    "num_warps": 4,
                    "num_stages": 2,
                },
                constraints={"max_m": 128, "max_n": 128, "max_k": 128},
                tags=("small-problem",),
            ),
            ScheduleCandidate(
                name="wide",
                schedule={
                    "tile": {"block_m": 64, "block_n": 64, "block_k": 32},
                    "num_warps": 8,
                    "num_stages": 3,
                },
                tags=("throughput",),
            ),
        )

    def optimization_policy(
        self,
        backend: Target,
        analysis: Mapping[str, Any],
        schedule: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        del backend
        granularity = str(schedule.get("granularity", "elementwise-grid"))

        if granularity == "exp-reduction-dot-region":
            return {
                "schedule": {"num_warps": 4, "num_stages": 2},
            }

        if granularity == "layout-transfer":
            defaults = {}

            if "num_warps" not in schedule:
                defaults["num_warps"] = 4

            if "num_stages" not in schedule:
                defaults["num_stages"] = 1

            return {"preserve_linalg": True, "schedule": defaults}

        if granularity == "blocked-linalg":
            preserve_linalg = bool(
                analysis.get("dot_supports_low_precision_intrinsic", False)
            )

            return {
                "preserve_linalg": preserve_linalg,
            }

        if granularity == "parallel-reduction":
            reduction = schedule.get("reduction", {})

            if reduction.get("mode") == "row-vector":
                return {
                    "schedule": {"num_warps": DEFAULT_ROW_VECTOR_WARPS, "num_stages": 1}
                }
            return {"schedule": {"num_warps": 4}}
        return {"schedule": {"num_warps": 4}}


def independent_rows_per_program(program, schedule, context):
    """Pack narrow independent reductions, not whole-row outputs or effects."""
    reduction = schedule.get("reduction", {})
    extent = str(reduction.get("extent", ""))
    profile = context.resolved_target.platform

    if (
        context.kernel_metadata.get("caller") != "torch"
        or (profile.name != "generic" and profile.accelerator_vendor != "nvidia")
        or schedule.get("row_group", {}).get("enabled")
        or reduction.get("mode") != "row-vector"
        or not extent.isdecimal()
        or not 1 <= int(extent) <= 256
        or len(reduction["reductions"]) != 1
    ):
        return 1

    operations = program.blocks[0].operations
    store = operations[-1]

    if (
        store.opcode != "mem.store"
        or set(store.attrs) - {"target", "target_shape"}
        or any(
            not is_pointwise_expression(op)
            and (
                op.regions
                or op.opcode
                not in {
                    "dtype.constant",
                    "dtype.of",
                    "index.offset",
                    "shape.dim",
                    "reduce.sum",
                    "reduce.min",
                    "reduce.max",
                }
            )
            for op in operations[:-1]
        )
        or any(tensor.jagged_dim is not None for tensor in context.tensors)
    ):
        return 1

    result = reduction["reductions"][0]
    shape = tuple(reduction["result_shape"])
    inputs = {value.name: value.type.shape for value in program.inputs}

    if inputs.get(store.operands[1]) != shape:
        return 1

    # The epilogue must consume the reduced rows, never reindex the input tile.
    available = {name for name, dims in inputs.items() if not dims}

    for op in operations[:-1]:
        if op.results and op.results[0].name == result:
            available.add(result)
        elif op.opcode in {"shape.dim", "dtype.constant", "dtype.of"} or (
            is_pointwise_expression(op)
            and all(name in available for name in op.operands)
        ):
            if all(value.type.shape in {(), shape} for value in op.results):
                available.update(value.name for value in op.results)

    if store.operands[0] not in available:
        return 1

    # Use a bounded power-of-two rectangle; one CTA can share layout decoding
    # and launch overhead across many independent rows.
    lanes = 1 << (int(extent) - 1).bit_length()

    return min(128, 1024 // lanes)


def register_ssa_passes(registry: "Registry") -> None:
    from ninetoothed.backends.registry import register_pass_bundle
    from ninetoothed.backends.triton_reductions import TritonBlockReductions
    from ninetoothed.backends.triton_singleton_dot import TritonSingletonDot

    register_pass_bundle(
        registry,
        backend=Target.TRITON,
        optimize_schedule=TritonOptimizeSchedule,
    )
    registry.register(TritonSingletonDot, tags=("optimization", "triton", "linalg"))
    registry.register(
        TritonBlockReductions, tags=("optimization", "triton", "reduction")
    )
