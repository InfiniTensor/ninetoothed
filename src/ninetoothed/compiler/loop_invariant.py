"""Loop-invariant code motion (LICM) for the generic SSA dialect.

This pass lifts pure expressions out of ``scf.for`` regions when every operand
is defined outside the loop.  It is deliberately conservative: operations with
regions, memory effects, reductions, or unknown opcodes are never moved.  The
transform is a ``hardware_independent`` pass and composes with (rather than
duplicates) block-local CSE and loop fusion.
"""

from dataclasses import replace

from ninetoothed.compiler.effects import pure_expression
from ninetoothed.compiler.passes import HARDWARE_INDEPENDENT, Pass


class LoopInvariantMotion(Pass):
    """Hoist loop-invariant pure expressions out of ``scf.for`` bodies."""

    name = "ssa.loop_invariant_motion"
    category = HARDWARE_INDEPENDENT
    phase = "optimization"
    default_enabled = False

    # Some entries in the generic pure whitelist encode per-iteration tensor
    # traffic or layout work whose meaning is tied to induction variables.
    _NEVER_HOIST = frozenset(
        {
            "tensor.extract",
            "tensor.view",
            "tensor.zeros",
            "tensor.full",
            "reduce.sum",
            "reduce.max",
            "reduce.min",
        }
    )

    def run(self, program, context):
        del context

        lifted = 0
        hoisted_values: list[str] = []
        visible = {value.name for value in program.inputs}

        def rewrite_block(block, visible):
            nonlocal lifted

            operations = []

            for operation in block.operations:
                if not operation.regions:
                    operations.append(operation)

                    for result in operation.results:
                        visible.add(result.name)

                    continue

                # Only values defined *before* this loop dominate the hoisted
                # code.  Later definitions in the block are not visible yet.
                new_regions = []
                hoisted = []

                for region in operation.regions:
                    body, moved = self._hoist_from_region(region, visible)
                    new_regions.append(body)
                    hoisted.extend(moved)

                lifted += len(hoisted)
                hoisted_values.extend(
                    result.name for op in hoisted for result in op.results
                )

                operations.extend(hoisted)

                for op in hoisted:
                    for result in op.results:
                        visible.add(result.name)

                operations.append(replace(operation, regions=tuple(new_regions)))

                for result in operation.results:
                    visible.add(result.name)

            return replace(block, operations=tuple(operations))

        blocks = []

        for block in program.blocks:
            blocks.append(rewrite_block(block, visible))

        metadata = dict(program.metadata)
        metadata["loop_invariant_motion"] = {
            "hoisted": lifted,
            "values": tuple(hoisted_values),
        }

        return replace(program, blocks=tuple(blocks), metadata=metadata)

    def _hoist_from_region(self, region, visible):
        """Split a loop body into (invariant prefix, remaining body).

        ``visible`` are names defined before the loop; ``region.args`` (the
        induction variable and iter_args) are excluded from invariance.
        """
        loop_args = {arg.name for arg in region.args}
        # Values defined in the loop body are local to each iteration and may
        # change; they are never valid operands for a hoisted expression.
        invariant_names = set(visible) - loop_args
        hoisted = []
        remaining = []

        for operation in region.operations:
            if self._is_hoistable(operation, invariant_names):
                hoisted.append(operation)

                for result in operation.results:
                    invariant_names.add(result.name)

                continue

            remaining.append(operation)
            # A kept (non-hoisted) op runs inside the loop; its results must
            # not be treated as invariant operands for anything that follows.

            for result in operation.results:
                invariant_names.discard(result.name)

        if not hoisted:
            return replace(region, operations=tuple(region.operations)), []

        return replace(region, operations=tuple(remaining)), hoisted

    def _is_hoistable(self, operation, invariant_names):
        if operation.opcode in self._NEVER_HOIST:
            return False

        if not pure_expression(operation):
            return False

        if operation.regions:
            return False
        return all(operand in invariant_names for operand in operation.operands)
