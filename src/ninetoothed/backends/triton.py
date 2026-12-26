"""Triton backend implementation.

The backend lowerer is intentionally SSA-first.  It does not classify kernels
by operator family before emitting code; it delegates to the unified SSA
emitter, whose dispatch unit is a single SSA operation.
"""

import os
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


TINY_TILE_MAX_ELEMENTS = int(os.environ.get("NINETOOTHED_TINY_TILE_MAX_ELEMENTS", "64"))
TINY_TILE_WARPS = int(os.environ.get("NINETOOTHED_TINY_TILE_WARPS", "1"))


def _static_int(value: Any) -> int | None:
    """Return an int only when the value is a statically known positive integer."""
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, int):
        return value if value > 0 else None

    text = str(value).strip()

    return int(text) if text.isdigit() else None


def _tiny_row_warps(extent: Any) -> int | None:
    """Warp count for row-vector reductions whose whole program covers a tiny row.

    For `schedule["reduction"]["extent"]` <= TINY_TILE_MAX_ELEMENTS the per-program
    tile is a single narrow row, while the Triton default block is num_warps=4
    (128 threads) and `max_num_configs=1` truncates the `(4, 8, 1)` candidate list to
    4 - so the single-warp variant this backend already proposes is never selected.
    Returns the warp count to pin, or None when the extent is not statically known,
    in which case the caller keeps the original behaviour unchanged.
    """
    elements = _static_int(extent)

    if elements is None or elements > TINY_TILE_MAX_ELEMENTS:
        return None

    return max(1, TINY_TILE_WARPS)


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
                tiny_warps = _tiny_row_warps(reduction.get("extent"))

                if tiny_warps is not None:
                    return {"schedule": {"num_warps": tiny_warps, "num_stages": 1}}

                return {"schedule": {"num_warps": (4, 8, 1), "num_stages": 1}}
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
