"""Triton backend implementation.

The backend lowerer is intentionally SSA-first.  It does not classify kernels
by operator family before emitting code; it delegates to the unified SSA
emitter, whose dispatch unit is a single SSA operation.
"""

from typing import TYPE_CHECKING, Any, Mapping

from ninetoothed.backends.core import (
    Artifact,
    Backend,
    Capability,
    Target,
)
from ninetoothed.backends.emitters.triton import emit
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
