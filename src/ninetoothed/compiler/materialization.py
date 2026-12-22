"""Partition pure SSA graphs at reused expensive tensor producers."""

import math
from collections import Counter
from dataclasses import dataclass, replace
from functools import cache

from ninetoothed.compiler.effects import (
    is_full_tile,
    is_pointwise_expression,
    operation_value_references,
    pure_expression,
)
from ninetoothed.compiler.ssa_values import (
    program_structure,
    rewrite_references,
    rewrite_value,
)
from ninetoothed.dtype import normalize_dtype
from ninetoothed.ir import TensorSpec, ssa


@dataclass(frozen=True, kw_only=True)
class MaterializationPolicy:
    """Per-launch savings and per-call temporary storage limits."""

    min_saved_work: int = 0
    auto_scratch_floor: int = 0
    max_scratch_bytes: int | None = None

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == "max_scratch_bytes" and value is None:
                continue
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")


_DTYPE_BYTES = {"float16": 2, "float32": 4}


@dataclass(frozen=True)
class ScratchTensor:
    value: str
    name: str
    shape: tuple[str, str]
    dtype: str

    @property
    def nbytes(self):
        return math.prod(map(int, self.shape)) * _DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class MaterializationStage:
    program: ssa.Program
    scratch_inputs: tuple[ScratchTensor, ...]
    scratch_output: ScratchTensor | None


@dataclass(frozen=True)
class MaterializationPlan:
    stages: tuple[MaterializationStage, ...]
    scratch: tuple[ScratchTensor, ...]
    input_snapshot: tuple = ()
    bound_snapshot: tuple = ()
    estimated_saved_work: int = 0

    def bind(self, program):
        return replace(self, bound_snapshot=program_structure(program))

    def metadata(self):
        return {
            "cuts": tuple(tensor.value for tensor in self.scratch),
            "scratch_bytes": sum(tensor.nbytes for tensor in self.scratch),
            "stages": tuple(
                {
                    "kind": stage.program.kind,
                    "inputs": tuple(value.name for value in stage.program.inputs),
                    "output": stage.program.outputs[0].name,
                    "operations": tuple(
                        op.opcode for op in stage.program.blocks[0].operations
                    ),
                }
                for stage in self.stages
            ),
            "lifetime": "per-call-same-stream",
            "reassociation": False,
            "estimated_saved_work": self.estimated_saved_work,
        }


def retain_bound_plan(program):
    """Reject stale logical stages before specialization or emission can use them."""
    plan = program.plans.get("materialization")

    if plan is None or plan.bound_snapshot == program_structure(program):
        return program

    diagnostic = program.metadata.get("materialization", {})

    if diagnostic.get("explicitly_enabled"):
        raise ValueError(
            "Explicit materialization plan no longer matches its SSA input."
        )
    return replace(
        program,
        plans={
            name: value
            for name, value in program.plans.items()
            if name != "materialization"
        },
        metadata={
            **program.metadata,
            "materialization": {
                "enabled": False,
                "selected": False,
                "reason": "stale SSA stage plan",
            },
        },
    )


def dense_scratch_spec(tensor):
    """Represent an internal buffer through the existing tensor/access ABI."""
    rows, columns = tensor.shape
    strides = (f"{tensor.name}_stride_0", f"{tensor.name}_stride_1")
    offsets = (
        f"outer_index * {rows} + value_0",
        f"outer_index % 1 * {columns} + value_1",
    )
    attrs = {
        "ndim": 2,
        "source_ndim": 2,
        "source_name": tensor.name,
        "source_shape": tensor.shape,
        "source_dtype": tensor.dtype,
        "source_strides": strides,
        "dtype_level": 0,
        "view_shape": ("1", "1"),
        "view_ndim": 2,
        "application_shape": tensor.shape,
        "application_ndim": 2,
        "dtype_shapes": (tensor.shape,),
        "dtype_target_dims": (("0", "1"),),
        "target_dims": ("0", "1"),
        "other": 0,
        "access_templates": (
            {
                "level": 0,
                "shape": tensor.shape,
                "offsets": offsets,
                "linear_offset": f"({offsets[0]}) * {strides[0]} + ({offsets[1]}) * {strides[1]}",
                "mask": f"(outer_index >= 0) & (outer_index < 1) & (value_0 >= 0) & (value_0 < {rows}) & (value_1 >= 0) & (value_1 < {columns})",
            },
        ),
    }

    return TensorSpec(
        name=tensor.name, ndim=2, shape=("1", "1"), dtype=tensor.dtype, attrs=attrs
    )


def _static_matrix(type_):
    if type_.kind != "tensor" or len(type_.shape) != 2:
        return False

    try:
        return all(int(dim) > 0 for dim in type_.shape)
    except (TypeError, ValueError):
        return False


def plan_materialization(program, *, max_scratch_bytes=None, min_saved_work=0):
    """Return a plan without the backend selection diagnostics."""
    policy = MaterializationPolicy(
        max_scratch_bytes=max_scratch_bytes, min_saved_work=min_saved_work
    )
    return select_materialization(program, policy)[0]


def select_materialization(program, policy):
    """Select static full-domain, effect-free graphs containing dependent dots.

    Cuts depend on def-use and expensive producer ancestry. The pass preserves
    every operation's arithmetic order, dtype, source access attributes and
    original store. It introduces only explicit storage boundaries.
    """
    from ninetoothed.compiler.canonicalize import canonicalize_dtype_expressions

    snapshot = program_structure(program)
    program = canonicalize_dtype_expressions(program)

    if len(program.blocks) != 1:
        return None, {"reason": "multiple blocks"}

    ops = program.blocks[0].operations
    stores = [op for op in ops if op.opcode == "mem.store"]

    if len(stores) != 1 or ops[-1] is not stores[0] or len(stores[0].operands) != 2:
        return None, {"reason": "requires a single final store"}

    store = stores[0]

    if set(store.attrs) - {"target", "target_shape"}:
        return None, {"reason": "indexed or nonstandard store"}

    # A cut preserves values, not the producer's storage layout or reduction order.
    if any(
        op.regions
        or (
            op is not store
            and not (is_pointwise_expression(op) and pure_expression(op))
            and op.opcode not in {"linalg.dot", "linalg.matmul", "linalg.transpose"}
        )
        for op in ops
    ):
        return None, {"reason": "unsupported operation or control flow"}

    if any(len(op.results) != 1 for op in ops if op is not store):
        return None, {"reason": "requires single-result operations"}

    inputs = {value.name: value for value in program.inputs}
    defs = {op.results[0].name: op for op in ops if op.results}
    types = {
        **{name: value.type for name, value in inputs.items()},
        **{name: op.results[0].type for name, op in defs.items()},
    }

    # Scratch storage represents a single full tile without layout transforms.
    if any(
        not _static_matrix(value.type)
        or not is_full_tile(value.type)
        or normalize_dtype(value.type.dtype) not in {"float16", "float32"}
        for value in program.inputs
    ):
        return None, {"reason": "requires static full matrix tiles in FP16 or FP32"}

    output = inputs.get(store.operands[1])

    if output is None or tuple(map(str, output.type.shape)) != tuple(
        map(str, store.attrs.get("target_shape", output.type.shape))
    ):
        return None, {"reason": "partial output store"}

    if any(output.name in operation_value_references(op) for op in ops[:-1]):
        return None, {"reason": "output is read"}

    physical = tuple(map(str, output.type.attrs.get("source_shape", output.type.shape)))

    if (
        physical != tuple(map(str, output.type.shape))
        or tuple(map(str, types[store.operands[0]].shape)) != physical
    ):
        return None, {"reason": "incompatible output layout"}

    dots = [op for op in ops if op.opcode in {"linalg.dot", "linalg.matmul"}]

    if len(dots) < 2 or any(not _static_matrix(op.results[0].type) for op in dots):
        return None, {"reason": "requires dependent static matrix products"}

    uses = Counter((store.operands[0],))

    for op in reversed(ops[:-1]):
        if uses[op.results[0].name]:
            uses.update(operation_value_references(op))

    dot_values = {op.results[0].name for op in dots}

    @cache
    def producers(name):
        # Account for reuse at the nearest dot boundary only. An intervening
        # materialized product does not repeat its own inputs downstream.
        if name in dot_values:
            return frozenset((name,))

        op = defs.get(name)

        if op is None:
            return frozenset()

        return frozenset().union(
            *(producers(operand) for operand in operation_value_references(op))
        )

    consumers = Counter()

    for dot in dots:
        if not uses[dot.results[0].name]:
            continue

        # A left-hand value is reused across columns, a right-hand one across rows.
        rows, columns = map(int, dot.results[0].type.shape)

        for operand, repeats in zip(dot.operands, (columns, rows)):
            for value in producers(operand):
                if uses[value] > 1:
                    consumers[value] += repeats

    # Each cut adds its own launch and scratch buffer. A profitable producer
    # must not pay for unrelated cuts in the same graph.
    savings = {}

    for value, repeats in consumers.items():
        extent = types[defs[value].operands[0]].shape[-1]

        try:
            work = math.prod(map(int, types[value].shape)) * int(extent)
        except (TypeError, ValueError):
            return None, {"reason": "dynamic reduction extent"}

        saved = work * (repeats - 1)

        if saved >= policy.min_saved_work:
            savings[value] = saved

    if not savings:
        reason = "insufficient saved work" if consumers else "no reused matrix product"
        return None, {"reason": reason}

    ordered = [op.results[0].name for op in dots if op.results[0].name in savings]
    used_names = (
        set(inputs)
        | set(defs)
        | {
            str(stride)
            for value in program.inputs
            for stride in value.type.attrs.get("source_strides", ())
        }
        | set(program.metadata.get("symbols", ()))
    )
    scratch = []

    for index, value in enumerate(ordered):
        type_ = types[value]
        dtype = normalize_dtype(type_.dtype)

        if not _static_matrix(type_) or dtype not in {"float16", "float32"}:
            return None, {"reason": "unsupported intermediate type"}

        name = f"nt_materialized_{index}"

        if name in used_names or any(
            f"{name}_stride_{axis}" in used_names for axis in range(2)
        ):
            return None, {"reason": "scratch name collision"}

        scratch.append(ScratchTensor(value, name, tuple(map(str, type_.shape)), dtype))

    # Use static, logical sizes to keep the automatic budget cacheable.
    limit = policy.max_scratch_bytes
    if limit is None:
        footprint = sum(
            math.prod(map(int, value.type.shape))
            * _DTYPE_BYTES[normalize_dtype(value.type.dtype)]
            for value in program.inputs
        )
        limit = max(policy.auto_scratch_floor, footprint)
    required = sum(tensor.nbytes for tensor in scratch)
    budget = {"max_scratch_bytes": limit, "required_scratch_bytes": required}
    if required > limit:
        return None, {**budget, "reason": "scratch budget exceeded"}

    available = {}
    stages = []

    def stage(result_name, scratch_output):
        needed = set()

        def visit(name):
            if name in needed:
                return

            needed.add(name)

            if name in available:
                return

            op = defs.get(name)

            if op is not None:
                for operand in operation_value_references(op):
                    visit(operand)

        visit(result_name)
        mapping = {
            name: tensor.name for name, tensor in available.items() if name in needed
        }

        def rewrite(value):
            return rewrite_references(value, mapping)

        selected = [
            replace(
                op,
                operands=tuple(rewrite(name) for name in op.operands),
                attrs=rewrite(op.attrs),
                results=tuple(rewrite_value(value, mapping) for value in op.results),
            )
            for op in ops
            if op.results
            and op.results[0].name in needed
            and op.results[0].name not in available
        ]
        stage_inputs = [value for name, value in inputs.items() if name in needed]
        scratch_inputs = tuple(
            tensor for name, tensor in available.items() if name in needed
        )

        for tensor in scratch_inputs:
            spec = dense_scratch_spec(tensor)
            stage_inputs.append(
                ssa.Value(
                    name=tensor.name,
                    type=ssa.Type(
                        kind="tensor",
                        shape=tensor.shape,
                        dtype=spec.dtype,
                        attrs=spec.attrs,
                    ),
                )
            )

        if scratch_output is not None:
            spec = dense_scratch_spec(scratch_output)
            out_value = ssa.Value(
                name=spec.name,
                type=ssa.Type(
                    kind="tensor",
                    shape=scratch_output.shape,
                    dtype=spec.dtype,
                    attrs=spec.attrs,
                ),
            )
            stage_inputs.append(out_value)
            terminal = ssa.Operation(
                opcode="mem.store",
                operands=(rewrite(result_name), spec.name),
                attrs={"target": spec.name, "target_shape": scratch_output.shape},
            )
        else:
            out_value = output

            if output.name not in {value.name for value in stage_inputs}:
                stage_inputs.append(output)

            terminal = replace(store, operands=(rewrite(result_name), output.name))

        selected.append(terminal)
        result = ssa.Program(
            kind=f"{program.kind}_materialization_{len(stages)}",
            inputs=tuple(stage_inputs),
            outputs=(out_value,),
            blocks=(ssa.Block(operations=tuple(selected)),),
            metadata={
                "source": "ssa-materialization",
                "parent": program.kind,
                "stage": len(stages),
            },
        )
        ssa.verify_program(result)

        return MaterializationStage(result, scratch_inputs, scratch_output)

    for tensor in scratch:
        stages.append(stage(tensor.value, tensor))
        available[tensor.value] = tensor

    stages.append(stage(store.operands[0], None))

    plan = MaterializationPlan(
        tuple(stages), tuple(scratch), snapshot, snapshot, sum(savings.values())
    )
    return plan, budget


__all__ = [
    "MaterializationPlan",
    "MaterializationPolicy",
    "MaterializationStage",
    "ScratchTensor",
    "dense_scratch_spec",
    "plan_materialization",
    "select_materialization",
]
