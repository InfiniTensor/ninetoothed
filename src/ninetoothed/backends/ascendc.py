"""AscendC baseline: native serial SSA task execution."""

from ninetoothed.backends.core import Backend, Capability, Target
from ninetoothed.backends.emitters.ascendc import emit
from ninetoothed.backends.toolchain import normalize_ascendc_arch
from ninetoothed.compiler.passes import OptimizeSchedule


class AscendCBackend(Backend):
    name = Target.ASCENDC
    supported_options = frozenset({"arch"})
    capability = Capability(
        name=name,
        emits_source=True,
        can_execute=True,
        requires_external_compiler=True,
        notes=(
            "Scalar SSA tasks compiled by local CCEC and launched on the current NPU stream; one scalar executor; atomic updates are rejected.",
        ),
    )

    def normalize_options(self, options):
        result = dict(super().normalize_options(options))
        result["arch"] = normalize_ascendc_arch(result.get("arch", "native"))

        return result

    def emit(self, kernel):
        return emit(kernel)


class AscendCOptimizeSchedule(OptimizeSchedule):
    name = "ssa.ascendc.optimize_schedule"
    supported_backends = (Target.ASCENDC,)

    def lower_row_group(self, program, schedule, context):
        """Grouped rows lower to the shared SSA ``scalar-tile`` mapping.

        Mirrors upstream #247: the common ``GroupReductionRows`` intent is
        backend-neutral; AscendC's scalar emitter already understands
        ``scalar-tile``.  The pass stays opt-in, so default codegen is unchanged.
        """
        return {"mapping": "scalar-tile"}

    def optimization_policy(self, backend, analysis, schedule):
        return {}


def register_ssa_passes(registry):
    from ninetoothed.backends.registry import register_pass_bundle

    register_pass_bundle(
        registry, backend=Target.ASCENDC, optimize_schedule=AscendCOptimizeSchedule
    )
