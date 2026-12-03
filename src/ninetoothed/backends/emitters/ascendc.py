"""AscendC scalar lowering through the shared typed SSA emitter."""

import math
import re
from dataclasses import dataclass, replace
from typing import Any

from ninetoothed.backends.core import Target
from ninetoothed.backends.emitters import ssa as common
from ninetoothed.backends.emitters.analysis import walk_ops as _walk_ops
from ninetoothed.backends.emitters.ascendc_math import render_math_support
from ninetoothed.backends.emitters.base import EmitterTarget, ModuleRenderContext
from ninetoothed.backends.emitters.c_types import (
    CScalarArithmeticMixin,
    render_c_type_support,
    render_int32_cast_support,
)
from ninetoothed.backends.emitters.expressions import c_integer_expr
from ninetoothed.backends.emitters.memory_guard import dense_staging_memory_guard
from ninetoothed.backends.emitters.task_launch import allocate_private_symbol
from ninetoothed.ir import Kernel, ssa

_normalize_dtype = common.normalize_dtype


def _is_flat_row_major_output(context, info):
    """Prove that a scalar task index maps to the dense output's same index."""
    attrs = info.attrs or {}
    shape = tuple(map(str, info.source_shape))
    axes = tuple(map(str, context.axes))
    templates = attrs.get("access_templates", ())
    if (
        not shape
        or len(axes) != 1
        or any(str(axis) != "1" for axis in context.outer_axes[1:])
        or len(templates) != 1
        or attrs.get("custom_tiling")
        or set(attrs.get("layout_operations", ())) - {"tile", "ravel", "flatten", "squeeze"}
    ):
        return False
    offsets = tuple(map(str, templates[0].get("offsets", ())))
    if len(offsets) != len(shape):
        return False
    try:
        import sympy

        names = set(re.findall(r"[A-Za-z_]\w*", " ".join((*shape, *axes, *offsets))))
        symbols = {name: sympy.Symbol(name, integer=True, nonnegative=True) for name in names}
        symbols.setdefault("outer_index", sympy.Symbol("outer_index", integer=True, nonnegative=True))
        symbols.setdefault("value_0", sympy.Symbol("value_0", integer=True, nonnegative=True))
        dims = [sympy.sympify(dim, locals=symbols) for dim in shape]
        linear = symbols["outer_index"] * sympy.sympify(axes[0], locals=symbols) + symbols["value_0"]
        remaining = linear
        for axis, offset in enumerate(offsets):
            trailing = sympy.prod(dims[axis + 1 :])
            expected = remaining // trailing if axis + 1 < len(dims) else remaining
            if sympy.simplify(sympy.sympify(offset, locals=symbols) - expected) != 0:
                return False
            if axis + 1 < len(dims):
                remaining = sympy.Mod(remaining, trailing)
    except (TypeError, ValueError, SyntaxError, ZeroDivisionError):
        return False
    return True


# AscendC vector primitives for the flat elementwise lowering.  Counter-mode
# overloads (dst, src..., count) are used throughout so each call maps to one
# vector instruction sequence over a UB tile.  Signatures verified against the
# CANN 9.0 `kernel_operator.h` headers on the 910B target.
_VECTOR_BINARY = {
    "arith.add": "Add",
    "arith.sub": "Sub",
    "arith.mul": "Mul",
    "arith.div": "Div",
    "arith.truediv": "Div",
    "arith.maximum": "Max",
    "arith.minimum": "Min",
    "arith.bitwise_and": "And",
    "arith.bitwise_or": "Or",
    "arith.bitwise_xor": "Xor",
}
_VECTOR_UNARY = {
    "math.sqrt": "Sqrt",
    "math.exp": "Exp",
    "math.log": "Ln",
    "math.sin": "Sin",
    "math.cos": "Cos",
    "math.tanh": "Tanh",
    "math.abs": "Abs",
    "math.fabs": "Abs",
    "math.floor": "Floor",
    "math.ceil": "Ceil",
    "math.rsqrt": "Rsqrt",
    "math.reciprocal": "Reciprocal",
    "math.neg": "Neg",
    "arith.neg": "Neg",
}
# Scalar-right variants avoid materialising a constant tile.  Constant-left
# operands are swapped for the commutative ops and duplicated otherwise.
_VECTOR_SCALAR = {
    "arith.add": "Adds",
    "arith.mul": "Muls",
    "arith.maximum": "Maxs",
    "arith.minimum": "Mins",
}
_VECTOR_COMMUTATIVE = {"arith.add", "arith.mul", "arith.maximum", "arith.minimum",
                       "arith.bitwise_and", "arith.bitwise_or", "arith.bitwise_xor"}

# Compare produces a bit mask; Select consumes it.  Mode 2 selects src0 when
# the corresponding mask bit is 1 and src1 otherwise (CANN 9 mode-2 semantics).
_VECTOR_CMP = {
    "cmp.lt": "CMPMODE::LT",
    "cmp.gt": "CMPMODE::GT",
    "cmp.eq": "CMPMODE::EQ",
    "cmp.le": "CMPMODE::LE",
    "cmp.ge": "CMPMODE::GE",
    "cmp.ne": "CMPMODE::NE",
}


@dataclass(frozen=True, kw_only=True)
class AscendCTarget(CScalarArithmeticMixin, EmitterTarget):
    backend: Target = Target.ASCENDC
    language: str = "ascendc/c++"
    suffix: str = "ascendc"
    source_route: str = "ssa-unified-ascendc-emitter"
    c_style_syntax: bool = True

    def index_cast(self, value: str) -> str:
        return f"(int64_t)({value})"

    def assign_scalar(self, name: str, value: str, *, mutable: bool) -> str:
        del mutable

        return f"{name} = {value};"

    def literal(self, value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"

        if value == "nan" or (isinstance(value, float) and math.isnan(value)):
            return f"{self.global_helper('nt_nan')}()"

        if isinstance(value, float) and math.isinf(value):
            function = self.global_helper("nt_inf")

            return f"{function}()" if value > 0 else f"-{function}()"

        if value == "inf":
            return f"{self.global_helper('nt_inf')}()"

        if value == "-inf":
            return f"-{self.global_helper('nt_inf')}()"

        if isinstance(value, float):
            # Ccec treats unsuffixed float literals as double, which is not
            # supported in aicore functions.
            return f"{value}f"

        if isinstance(value, int):
            if value == -(1 << 63):
                # A bare decimal 2^63 has unsigned type before unary minus.
                # In a masked term it would promote signed comparisons.
                return "(-9223372036854775807LL - 1LL)"

            return repr(value)

        return repr(value)

    def cast(self, dtype, value):
        normalized = _normalize_dtype(dtype)

        if normalized == "int32":
            return f"{self.global_helper('nt_cast_int32')}({value})"

        if normalized == "float16":
            return f"((half)(float)({value}))"

        if normalized == "bfloat16":
            return f"NtBFloat16((float)({value}))"

        if normalized in {"uint32", "uint64"}:
            return f"(({self.type_name(dtype)})(int64_t)({value}))"

        if normalized == "float32":
            return f"{self.global_helper('nt_to_float')}({value})"

        return f"(({self.type_name(dtype)})({value}))"

    def type_name(self, dtype, kind=None):
        return _ascendc_type(dtype, kind)

    def where(self, cond, yes, no):
        no = _ascendc_float_suffix(no)

        return f"nt_scalar_where({cond}, {yes}, {no})"

    def call(self, name, args):
        if name == "where":
            return self.where(args[0], args[1], args[2])

        if name == "load" and args:
            return f"nt_scalar_load({args[0]}, 0)"

        if name in {"block_dot", "dot"} and len(args) == 2:
            return f"(({args[0]}) * ({args[1]}))"

        if name == "rand" and len(args) >= 2:
            return f"{self.global_helper('ninetoothed_rand_uniform')}(({args[0]}), ({args[1]}))"

        if name == "sqrt" and len(args) == 1:
            return f"sqrt(({args[0]}))"

        function = _ASCENDC_CALL_FUNCS.get(name, name)

        if name in _ASCENDC_CALL_FUNCS and function.startswith("nt_"):
            function = self.global_helper(function)

        return f"{function}({', '.join(args)})"

    def program_id(self, axis=0):
        if axis != 0:
            raise ValueError("AscendC kernels use a one-dimensional block grid.")
        return "(int64_t)GetBlockIdx()"

    def loop_header(self, var, lower, upper, step):
        return f"for (int64_t {var} = {lower}; {var} < {upper}; {var} += {step}) {{"

    def reduce_update(self, operator, acc, term):
        if operator == "sum":
            return f"{acc} + {term}"

        function = "max" if operator == "max" else "min"

        return f"{function}({acc}, {term})"

    def reduce_update_typed(self, operator, acc, term, dtype):
        if dtype is None:
            return super().reduce_update_typed(operator, acc, term, dtype)

        term = self.cast(dtype, term)

        return _ascendc_reduction_update(
            operator,
            acc,
            term,
            target=self,
        )

    def reduction_compute_type(self, result_type):
        if result_type.dtype in {"float16", "bfloat16"}:
            return replace(result_type, dtype="float32")
        return result_type

    def reduction_result(self, value, result_type):
        if result_type.dtype in {"float16", "bfloat16"}:
            return self.cast(result_type.dtype, value)
        return value

    def arithmetic_result_type(self, operation, context) -> ssa.Type:
        if operation.opcode in {"call.isnan", "call.isfinite"}:
            return replace(operation.results[0].type, dtype="bool")
        return operation.results[0].type

    def check_numeric_result(self, operation, value, context):
        if operation.opcode == "select.where" and operation.results[0].type.dtype:
            return self.cast(operation.results[0].type.dtype, value)
        return super().check_numeric_result(operation, value, context)

    def store(self, tensor, index, value, *, mask=None):
        statement = f"nt_scalar_store({self.tensor_ref(tensor)}, {index}, {value});"

        return statement if mask is None else f"if ({mask}) {{\n    {statement}\n}}"

    def load(self, tensor, index, *, mask=None, other=0.0):
        return f"nt_scalar_load({self.tensor_ref(tensor)}, {index})"

    def schedule_context(self, context):
        from ninetoothed.backends.emitters.memory_guard import (
            dense_staging_memory_guard,
        )
        from ninetoothed.backends.emitters.scalar_tiles import plan_scalar_tiles

        arena = []
        arena_bytes = []

        def storage(slots):
            declarations, size = _ascendc_scalar_tile_storage(slots)
            arena.extend(declarations)
            arena_bytes.append(size)

            return ()

        try:
            plan = plan_scalar_tiles(
                context,
                self,
                storage=storage,
                budget=184 * 1024,
                inline_elementwise=True,
            )
        except ValueError as error:
            context.lowering_plans["scalar_tile_rejection"] = str(error)
            plan = None

        if plan is not None:
            guard = c_integer_expr(
                dense_staging_memory_guard(
                    context, context.variables, context.outputs, dense_inputs=False
                )
            )

            if guard != "false":
                context.lowering_plans["scalar_tiles"] = (plan, guard, tuple(arena))
                context.scheduled_metadata["ascendc_scalar_tile_storage"] = {
                    "bytes": arena_bytes[0],
                    "estimated_storage_bytes": plan.scratch_bytes,
                    "logical_tasks": plan.tasks,
                    "budget": 184 * 1024,
                    "nonoverlap_guard": guard,
                }

        context.scheduled_metadata["ascendc_execution"] = {
            "physical_blocks": 64,
            "scalar_executor": "block-striped",
            "parallel_scalar_stores": True,
        }

        return context

    @staticmethod
    def _vector_flat_plan(context, gm, total):
        """Vectorize a flat, single-store elementwise SSA graph.

        Generic counterpart of the original binary-only plan.  Loop-free graphs whose
        operations map to AscendC vector primitives are lowered as one
        CopyIn / Compute / CopyOut pipeline over contiguous tiles.  Compare and
        Select use mode-2 bit masks; liveness based slot reuse bounds the UB
        footprint even for large polynomial approximations.  Returns None for
        graphs this plan cannot handle; the scalar fallback then applies.
        """
        program = context.kernel.ssa

        if program is None or len(program.blocks) != 1:
            return None

        operations = program.blocks[0].operations
        stores = [op for op in operations if op.opcode == "mem.store"]

        if len(stores) != 1 or operations[-1] is not stores[0]:
            return None

        store = stores[0]
        target = str(store.operands[1])

        if target != store.attrs.get("target") or target not in gm:
            return None

        tensor_infos = dict(context.tensors)
        named = {str(value.name) for op in operations for value in op.results}

        for op in operations[:-1]:
            if op.opcode in {"arith.constant", "mem.data_ptr"}:
                continue
            if op.opcode not in _VECTOR_BINARY and op.opcode not in _VECTOR_UNARY \
                    and op.opcode not in _VECTOR_CMP and op.opcode != "select.where":
                return None
            if op.regions:
                return None

        inputs = {}
        scalar_params = {}

        # The stored value is an operand of the store itself, so a pure copy
        # graph (no compute op at all) still contributes its input here.
        for op in operations:
            for ref in op.operands:
                name = str(ref)

                if name == target:
                    continue
                if name in gm:
                    inputs[name] = _normalize_dtype(
                        tensor_infos[name].dtype if name in tensor_infos else None
                    )
                elif name not in named and name in tensor_infos:
                    scalar_params[name] = _normalize_dtype(tensor_infos[name].dtype)

        if len(inputs) + 1 > 4:
            # At most four TQue when double buffering on dav-2201 / 910B.
            return None

        stored = str(store.operands[0])
        # A fill graph stores a literal (or a computed value) and reads nothing.
        const_names = {
            str(op.results[0].name)
            for op in operations
            if op.opcode == "arith.constant"
        }
        fill_only = not inputs and stored in const_names

        if not inputs and not fill_only:
            return None

        dtype = _normalize_dtype(tensor_infos[target].dtype)

        if dtype not in {"float16", "float32"}:
            return None

        if any(value != dtype for value in (*inputs.values(), *scalar_params.values())):
            return None

        # Bulk DMA requires dense, disjoint storage and identical logical
        # domains; otherwise retain the general scalar access maps.
        output_info = tensor_infos[target]
        output_shape = output_info.source_shape or output_info.shape
        shape_guards = []
        for name in inputs:
            input_info = tensor_infos[name]
            input_shape = input_info.source_shape or input_info.shape
            if len(input_shape) != len(output_shape):
                return None
            shape_guards.extend(
                f"(({a}) == ({b}))" for a, b in zip(input_shape, output_shape)
            )
        layout_guard = dense_staging_memory_guard(context, tuple(inputs), (target,))
        if shape_guards:
            layout_guard += " && " + " && ".join(shape_guards)

        type_name = _ascendc_type(dtype)
        tile = 1024
        value_bytes = tile * 4
        mask_bytes = tile // 8
        uses = {}

        for index, op in enumerate(operations[:-1]):
            for ref in op.operands:
                uses.setdefault(str(ref), []).append(index)

        last_use = {name: max(indices) for name, indices in uses.items()}
        constants = {}
        const_slots = {}
        slot_of = {}
        slot_kind = {}
        slot_owner = {}
        free_slots = {"value": [], "mask": []}
        next_offset = 0

        def alloc_slot(kind):
            nonlocal next_offset
            free = free_slots[kind]
            if free:
                return free.pop(0)
            offset = next_offset
            next_offset += value_bytes if kind == "value" else mask_bytes
            return offset

        def literal_text(value):
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(number):
                return None
            return f"({type_name})({number!r}f)"

        for op in operations[:-1]:
            if op.opcode == "arith.constant":
                text = literal_text(op.attrs.get("value"))
                if text is None:
                    return None
                name = str(op.results[0].name)
                constants[name] = text
                const_slots[name] = alloc_slot("value")
                slot_of[name] = const_slots[name]
                slot_kind[name] = "value"
                slot_owner[const_slots[name]] = name

        for name in scalar_params:
            const_slots[name] = alloc_slot("value")
            slot_of[name] = const_slots[name]
            slot_kind[name] = "value"
            slot_owner[const_slots[name]] = name

        # Assign one scratch slot per computed value, recycling a slot of the
        # same kind once its producer's last consumer has executed.
        for index, op in enumerate(operations[:-1]):
            if op.opcode == "arith.constant":
                continue
            result = str(op.results[0].name)

            if op.opcode in _VECTOR_CMP:
                kind = "mask"
            elif op.opcode == "select.where":
                kind = "value"
            else:
                known = [
                    slot_kind[str(ref)]
                    for ref in op.operands
                    if str(ref) in slot_kind
                ]
                kind = "mask" if known and all(k == "mask" for k in known) else "value"
            slot_of[result] = alloc_slot(kind)
            slot_kind[result] = kind
            slot_owner[slot_of[result]] = result
            expired = [
                (slot_of[name], slot_kind[name])
                for name, expiry in last_use.items()
                if name in slot_of and expiry < index
                and slot_owner.get(slot_of[name]) == name
                and slot_of[name] not in const_slots.values()
            ]
            for slot_id, slot_type in sorted(set(expired)):
                if slot_id not in free_slots[slot_type]:
                    free_slots[slot_type].append(slot_id)
                slot_owner.pop(slot_id, None)

        # Account for the entire UB allocation, including two buffers for
        # every input and output queue, before selecting the tile.  Reserving
        # 16 KiB leaves space for runtime bookkeeping on a 192 KiB 910B UB.
        # The output queue is included even for copy-only graphs, which is a
        # conservative bound because those graphs do not allocate one.
        element_bytes = 2 if dtype == "float16" else 4
        arena_per_unit = max(1024 * 4, next_offset)
        queues_per_unit = 2 * (len(inputs) + 1) * 1024 * element_bytes
        scale = min(4, (176 * 1024) // (arena_per_unit + queues_per_unit))

        if scale < 1:
            return None
        scale = 1 << (scale.bit_length() - 1)

        if scale > 1:
            slot_of = {name: offset * scale for name, offset in slot_of.items()}
            const_slots = {name: offset * scale for name, offset in const_slots.items()}
            slot_owner = {offset * scale: owner for offset, owner in slot_owner.items()}
            next_offset *= scale

        tile = 1024 * scale
        # Always keep at least one value tile so Get<T>() is well formed.
        arena_bytes = max(tile * 4, next_offset)

        def operand(name, index):
            if name in inputs or name in gm:
                return f"nt_l_{name}"
            if name in slot_of:
                prefix = "nt_m" if slot_kind[name] == "mask" else "nt_s"
                return f"{prefix}{slot_of[name]}"
            return None

        final_value = str(store.operands[0])
        lines = []

        for index, op in enumerate(operations[:-1]):
            if op.opcode == "arith.constant":
                continue
            result = str(op.results[0].name)
            prefix = "nt_m" if slot_kind[result] == "mask" else "nt_s"
            dst = "nt_out" if result == final_value else f"{prefix}{slot_of[result]}"
            refs = [str(ref) for ref in op.operands]

            if op.opcode in _VECTOR_CMP:
                mode = _VECTOR_CMP[op.opcode]
                lhs, rhs = refs
                a = operand(lhs, index)
                b = operand(rhs, index)

                if a is None:
                    return None
                if rhs in constants or rhs in scalar_params:
                    text = constants.get(rhs, f"({type_name})({rhs})")
                    lines.append(
                        f"AscendC::Compares({dst}, {a}, {text}, {mode}, nt_n);"
                    )
                elif lhs in constants or lhs in scalar_params:
                    text = constants.get(lhs, f"({type_name})({lhs})")
                    # Compares accepts the vector first; swapping operands also
                    # reverses ordered comparisons (equality is symmetric).
                    mode = {
                        "CMPMODE::LT": "CMPMODE::GT",
                        "CMPMODE::LE": "CMPMODE::GE",
                        "CMPMODE::GT": "CMPMODE::LT",
                        "CMPMODE::GE": "CMPMODE::LE",
                    }.get(mode, mode)
                    lines.append(
                        f"AscendC::Compares({dst}, {b}, {text}, {mode}, nt_n);"
                    )
                elif b is not None:
                    lines.append(f"AscendC::Compare({dst}, {a}, {b}, {mode}, nt_n);")
                else:
                    return None
                continue

            if op.opcode == "select.where":
                cond, yes, no = refs
                mask = operand(cond, index)
                lhs, rhs = operand(yes, index), operand(no, index)

                if mask is None or lhs is None or rhs is None:
                    return None
                lines.append(
                    f"AscendC::Select({dst}, {mask}, {lhs}, {rhs}, "
                    f"AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, nt_n);"
                )
                continue

            if len(refs) == 1:
                src = operand(refs[0], index)

                if src is None:
                    return None
                if op.opcode in {"arith.neg", "math.neg"}:
                    lines.append(
                        f"AscendC::Muls({dst}, {src}, ({type_name})(-1), nt_n);"
                    )
                    continue
                fn = _VECTOR_UNARY.get(op.opcode)

                if fn is None:
                    return None
                lines.append(f"AscendC::{fn}({dst}, {src}, nt_n);")
                continue

            if len(refs) != 2:
                return None

            fn = _VECTOR_BINARY.get(op.opcode)

            if fn is None:
                return None
            lhs, rhs = refs
            scalar_name = _VECTOR_SCALAR.get(op.opcode)
            src = None
            text = None

            if rhs in constants:
                src, text = lhs, constants[rhs]
            elif lhs in constants and op.opcode in _VECTOR_COMMUTATIVE:
                src, text = rhs, constants[lhs]

            if src is not None and scalar_name is not None:
                vector_src = operand(src, index)

                if vector_src is None:
                    return None
                lines.append(
                    f"AscendC::{scalar_name}({dst}, {vector_src}, {text}, nt_n);"
                )
                continue

            a, b = operand(lhs, index), operand(rhs, index)

            if a is None or b is None:
                return None
            count = "nt_n / 8" if slot_kind.get(result) == "mask" else "nt_n"
            lines.append(f"AscendC::{fn}({dst}, {a}, {b}, {count});")

        copy_only = not lines

        if copy_only:
            # Only a direct pass-through of the single input is a copy; a fill
            # or a computed value must take the compute path below.
            if len(inputs) == 1 and stored == next(iter(inputs)):
                # VECIN's dequeue synchronizes MTE2 with the vector pipe,
                # not with MTE3. Route through VECOUT to establish both
                # dependencies before the input queue buffer is recycled.
                lanes = 128 if dtype == "float16" else 64
                lines.append(
                    f"AscendC::Copy(nt_out, nt_l_{stored}, (uint64_t){lanes}, "
                    f"(uint8_t)(nt_n / {lanes}), AscendC::CopyRepeatParams(1, 1, 8, 8));"
                )
                copy_only = False
            elif fill_only:
                lines.append(
                    f"AscendC::Duplicate(nt_out, {constants[stored]}, nt_n);"
                )
                copy_only = False
            else:
                return None

        def slot_decl(name, offset):
            if slot_kind[name] == "mask":
                return f"    auto nt_m{offset} = nt_arena_mask[{offset}];"
            return f"    auto nt_s{offset} = nt_arena_value[{offset // 4}];"

        decls = sorted(
            {slot_decl(name, offset) for name, offset in slot_of.items()}
        )
        slot_decls = "\n".join(decls)
        const_init = "\n".join(
            f"    AscendC::Duplicate(nt_s{offset}, {constants.get(name, f'({type_name})({name})')}, {tile});"
            for name, offset in const_slots.items()
        )
        input_decls = "\n".join(
            f"    AscendC::TQue<AscendC::TPosition::VECIN, 1> nt_qe_{name};" for name in inputs
        )
        global_decls = "\n".join(
            f"    AscendC::GlobalTensor<{type_name}> nt_gi_{name};"
            f"    nt_gi_{name}.SetGlobalBuffer((__gm__ {type_name}*)({gm[name]}) + nt_begin, nt_chunk);"
            for name in inputs
        )
        output_decl = (
            f"    AscendC::GlobalTensor<{type_name}> nt_go;\n"
            f"    nt_go.SetGlobalBuffer((__gm__ {type_name}*)({gm[target]}) + nt_begin, nt_chunk);"
        )
        input_init = "\n".join(
            f"    pipe.InitBuffer(nt_qe_{name}, 2, {tile} * sizeof({type_name}));"
            for name in inputs
        )
        input_copy = "\n".join(
            f"        auto nt_l_{name} = nt_qe_{name}.AllocTensor<{type_name}>();\n"
            f"        AscendC::DataCopy(nt_l_{name}, nt_gi_{name}[nt_base - nt_begin], nt_n);\n"
            f"        nt_qe_{name}.EnQue(nt_l_{name});\n"
            f"        nt_l_{name} = nt_qe_{name}.DeQue<{type_name}>();"
            for name in inputs
        )
        input_free = "\n".join(
            f"        nt_qe_{name}.FreeTensor(nt_l_{name});" for name in inputs
        )
        math_body = "\n".join(f"        {line}" for line in lines)

        if copy_only:
            only_input = next(iter(inputs))
            out_decls = ""
            out_init = ""
            out_alloc = ""
            out_copy = (
                f"        AscendC::DataCopy(nt_go[nt_base - nt_begin], "
                f"nt_l_{only_input}, nt_n);"
            )
        else:
            out_decls = "    AscendC::TQue<AscendC::TPosition::VECOUT, 1> nt_qe_out;"
            out_init = f"    pipe.InitBuffer(nt_qe_out, 2, {tile} * sizeof({type_name}));"
            out_alloc = f"        auto nt_out = nt_qe_out.AllocTensor<{type_name}>();"
            out_copy = (
                f"        nt_qe_out.EnQue<{type_name}>(nt_out);\n"
                f"        nt_out = nt_qe_out.DeQue<{type_name}>();\n"
                f"        AscendC::DataCopy(nt_go[nt_base - nt_begin], nt_out, nt_n);\n"
                f"        nt_qe_out.FreeTensor(nt_out);"
            )

        return f"""const int64_t nt_block_total = (int64_t)GetBlockNum();
const int64_t nt_chunk = (({total}) + nt_block_total - 1) / nt_block_total;
const int64_t nt_begin = (int64_t)GetBlockIdx() * nt_chunk;
const int64_t nt_end = nt_begin + nt_chunk < ({total}) ? nt_begin + nt_chunk : ({total});
if (({layout_guard}) && nt_chunk % {tile} == 0 && ({total}) % {tile} == 0) {{
    AscendC::TPipe pipe;
{input_decls}
{out_decls}
{input_init}
{out_init}
{global_decls}
{output_decl}
    AscendC::TBuf<AscendC::TPosition::VECCALC> nt_arena;
    pipe.InitBuffer(nt_arena, {arena_bytes});
    auto nt_arena_value = nt_arena.Get<{type_name}>();
    auto nt_arena_mask = nt_arena.Get<uint8_t>();
{slot_decls}
{const_init}
    for (int64_t nt_base = nt_begin; nt_base < nt_end; nt_base += {tile}) {{
        int64_t nt_n = nt_base + {tile} < nt_end ? {tile} : nt_end - nt_base;
        if (nt_n != {tile}) {{ break; }}
{input_copy}
{out_alloc}
{math_body}
{out_copy}
{input_free}
    }}
}} else {{
SCALAR_BODY_PLACEHOLDER
}}"""

    def render_module(self, context: ModuleRenderContext) -> str:
        body = c_integer_expr(context.body)
        total = c_integer_expr(context.total)
        names = (*context.variables, *context.outputs, *context.shape_params)
        gm = {}

        for name in (*context.variables, *context.outputs):
            if context.tensors[name].ndim:
                gm[name] = allocate_private_symbol(
                    f"nt_gm_{name}", body, *names, *gm.values()
                )

        half_storage = {}

        for name in names:
            info = context.tensors.get(name)

            if (
                info is not None
                and info.ndim == 0
                and _normalize_dtype(info.dtype) == "float16"
            ):
                half_storage[name] = allocate_private_symbol(
                    f"nt_half_bits_{name}",
                    body,
                    *names,
                    *gm.values(),
                    *half_storage.values(),
                )

        parameters = [
            f"GM_ADDR {gm[name]}"
            if name in gm
            else _auxiliary_param(name, context.tensors)
            for name in names
        ]
        host_parameters = [
            _auxiliary_param(name, context.tensors, half_storage) for name in names
        ]
        stream = allocate_private_symbol(
            "nt_stream", body, *parameters, *host_parameters
        )
        host_parameters.append(f"aclrtStream {stream}")

        if half_storage:
            context.scheduled_metadata["ascendc_host_scalar_abi"] = {
                "version": "uint16-half-v1",
                "half_storage_bindings": tuple(half_storage),
            }

        decode = "\n".join(
            f"    half {name};\n    ::memcpy(&{name}, &{bits}, sizeof({name}));"
            for name, bits in half_storage.items()
        )
        casts = "\n".join(
            f"    __gm__ {self.type_name(context.tensors[name].dtype)}* {name} = (__gm__ {self.type_name(context.tensors[name].dtype)}*){pointer};"
            for name, pointer in gm.items()
        )
        # Follow the CANN champion-kernel pattern: each AIV sub-block owns one
        # contiguous chunk of the flat task domain.  GetBlockIdx() enumerates
        # sub-blocks and GetBlockNum() is their total, so chunking has no gaps
        # or overlaps (a strided loop broke correctness on 910B).
        fallback = (
            f"const int64_t nt_block_total = (int64_t)GetBlockNum();\n"
            f"const int64_t nt_chunk = (({total}) + nt_block_total - 1) / nt_block_total;\n"
            f"const int64_t nt_begin = (int64_t)GetBlockIdx() * nt_chunk;\n"
            f"const int64_t nt_end = nt_begin + nt_chunk < ({total}) ? nt_begin + nt_chunk : ({total});\n"
            f"for (int64_t {self.index_name}=nt_begin; {self.index_name}<nt_end; ++{self.index_name}) {{\n"
            f"{common.indent_block(body, '    ')}\n}}"
        )
        # Scalar stores to distinct words in one 32-byte GM transaction may
        # still clobber one another across AIVs.  For a proven flat row-major
        # output, partition on 32-element boundaries; serialize if the runtime
        # storage is not dense, disjoint and aligned.
        if len(context.outputs) == 1:
            output = context.outputs[0]
            info = context.tensors[output]
            strides = info.source_strides or (info.attrs or {}).get("source_strides", ())
            if (info.ndim == 1 and len(strides) == 1) or _is_flat_row_major_output(context, info):
                storage_guard = dense_staging_memory_guard(context, context.variables, context.outputs)
                safe = f"(({storage_guard}) && ((uintptr_t){output} % 32ULL) == 0)"
                fallback = (
                    f"const int64_t nt_block_total = (int64_t)GetBlockNum();\n"
                    f"const int64_t nt_units = (({total}) + 31) / 32;\n"
                    f"const int64_t nt_chunk = ((nt_units + nt_block_total - 1) / nt_block_total) * 32;\n"
                    f"const bool nt_parallel = {safe};\n"
                    f"const int64_t nt_begin = nt_parallel ? (int64_t)GetBlockIdx() * nt_chunk : 0;\n"
                    f"const int64_t nt_end = nt_parallel ? (nt_begin + nt_chunk < ({total}) ? nt_begin + nt_chunk : ({total})) : ((int64_t)GetBlockIdx() == 0 ? ({total}) : 0);\n"
                    f"for (int64_t {self.index_name}=nt_begin; {self.index_name}<nt_end; ++{self.index_name}) {{\n"
                    f"{common.indent_block(body, '    ')}\n}}"
                )
        selected = context.lowering_plans.get("scalar_tiles")
        task_body = fallback
        vector_body = self._vector_flat_plan(context, gm, total)

        if vector_body is not None:
            task_body = vector_body.replace("SCALAR_BODY_PLACEHOLDER", fallback)

        if selected is not None:
            plan, guard, arena = selected
            logical = allocate_private_symbol("nt_scalar_task", body, *names)
            tiled = plan.body.replace("GetBlockIdx()", logical)
            # Only distribute row-major tasks whose output is a plain tile of
            # complete rows. Other access maps can interleave physical writes
            # even when the underlying storage is dense.
            row_partition = len(context.outputs) == 1 and all(
                str(axis) == "1" for axis in context.outer_axes[1:]
            )
            if row_partition:
                output_info = context.tensors[context.outputs[0]]
                attrs = output_info.attrs or {}
                source_shape = tuple(map(str, output_info.source_shape))
                app_shape = tuple(map(str, attrs.get("application_shape", ())))
                templates = attrs.get("access_templates", ())
                offsets = tuple(map(str, templates[0].get("offsets", ()))) if len(templates) == 1 else ()
                try:
                    import sympy

                    symbols = {
                        name: sympy.Symbol(name, integer=True)
                        for name in ("outer_index", "value_0", "value_1")
                    }
                    expected = (symbols["outer_index"] + symbols["value_0"], symbols["value_1"])
                    canonical_offsets = all(
                        sympy.simplify(sympy.sympify(offset, locals=symbols) - expected[axis]) == 0
                        for axis, offset in enumerate(offsets)
                    )
                except (TypeError, ValueError, SyntaxError, IndexError):
                    canonical_offsets = False
                row_partition = (
                    len(source_shape) in (1, 2)
                    and len(app_shape) == len(source_shape)
                    and app_shape[0] == "1"
                    and app_shape[1:] == source_shape[1:]
                    and tuple(attrs.get("layout_operations", ())) == ("tile",)
                    and not attrs.get("custom_tiling")
                    and len(offsets) == len(source_shape)
                    and canonical_offsets
                )
            aligned = (
                f"(((uintptr_t){context.outputs[0]} % 32ULL) == 0)"
                if row_partition else "false"
            )
            task_body = (
                f"if ({guard}) {{\n"
                + common.indent_block("\n".join(arena), "    ")
                + f"\n    const bool nt_task_parallel = {aligned};\n"
                + f"    const int64_t nt_task_units = (({plan.tasks}) + 31) / 32;\n"
                + "    const int64_t nt_task_chunk = ((nt_task_units + (int64_t)GetBlockNum() - 1) / (int64_t)GetBlockNum()) * 32;\n"
                + "    const int64_t nt_task_begin = nt_task_parallel ? (int64_t)GetBlockIdx() * nt_task_chunk : 0;\n"
                + f"    const int64_t nt_task_end = nt_task_parallel ? (nt_task_begin + nt_task_chunk < ({plan.tasks}) ? nt_task_begin + nt_task_chunk : ({plan.tasks})) : ((int64_t)GetBlockIdx() == 0 ? ({plan.tasks}) : 0);\n"
                + f"    for (int64_t {logical}=nt_task_begin; {logical}<nt_task_end; ++{logical}) {{\n"
                + common.indent_block(tiled, "        ")
                + "\n    }\n} else {\n"
                + common.indent_block(fallback, "    ")
                + "\n}"
            )

        support = "\n\n".join(
            (
                _ascendc_support(context, task_body),
                render_int32_cast_support("__aicore__ inline"),
                render_c_type_support(
                    task_body,
                    "__aicore__ inline",
                    cast_conversions={"float": "nt_to_float(value)"},
                ),
            )
        )
        arguments = [
            f"(GM_ADDR)(uintptr_t){name}" if name in gm else name for name in names
        ]
        kernel_name = context.kernel.kernel_name

        return f"""// Generated by NineToothed's AscendC SSA backend.
#include "kernel_operator.h"
#include "acl/acl.h"
#include <type_traits>
#include <limits>
#include <string.h>
using namespace AscendC;
{support}
extern "C" __global__ __aicore__ void {kernel_name}_kernel(
{_render_signature_params(parameters)}
) {{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_CUBE__
    return;
#endif
{casts}
{common.indent_block(task_body, "    ")}
}}
extern "C" int launch_{kernel_name}(
{_render_signature_params(host_parameters)}
) {{
{decode}
    {kernel_name}_kernel<<<64, nullptr, {stream}>>>({", ".join(arguments)});
    return 0;
}}
"""


def _ascendc_float_suffix(value: str) -> str:
    """Add the float suffix to bare decimal literals for aicore.

    ccec treats unsuffixed decimal literals as double, which is not
    supported in aicore functions.
    """
    stripped = value.strip()

    if re.fullmatch(r"-?\d+\.\d+", stripped):
        return f"{stripped}f"

    return value


def _ascendc_reduction_update(operator: str, lhs: str, rhs: str, *, target) -> str:
    if operator == "sum":
        return f"({lhs}) + ({rhs})"

    # Computed dtypes are C++ type text, so Python string tests cannot decide
    # floating versus integral. Explicitly keep the accumulator's value type
    # while the shared template propagates either NaN through the reduction.
    value_dtype = f"std::remove_cv<std::remove_reference<decltype({lhs})>::type>::type"

    function = f"_nt_reduce_{operator}"

    function = target.global_helper(function)

    return f"{function}<{value_dtype}>({lhs}, {rhs})"


def _ascendc_scalar_tile_storage(slots):
    offsets = []
    size = 0

    for dtype, count, name, width in slots:
        size = (size + 31) // 32 * 32
        offsets.append((dtype, name, size))
        size += count * width

    size = (size + 31) // 32 * 32

    if size > 192 * 1024 - 256:
        raise ValueError("Aligned scalar tile storage exceeds the UB budget.")
    return [
        "TPipe nt_tile_pipe;",
        "TBuf<QuePosition::VECCALC> nt_tile_arena;",
        f"nt_tile_pipe.InitBuffer(nt_tile_arena, {size});",
        "auto nt_tile_storage = nt_tile_arena.Get<uint8_t>();",
        "__ubuf__ uint8_t *nt_tile_base = (__ubuf__ uint8_t *)nt_tile_storage.GetPhyAddr();",
        *(
            f"__ubuf__ {dtype} *{name} = (__ubuf__ {dtype} *)(nt_tile_base + {offset});"
            for dtype, name, offset in offsets
        ),
    ], size


_ASCENDC_CALL_FUNCS = {
    "abs": "nt_fabs",
    "acos": "nt_acos",
    "asin": "nt_asin",
    "atan": "nt_atan",
    "atan2": "nt_atan2",
    "ceil": "nt_ceil",
    "copysign": "nt_copysign",
    "fmod": "nt_fmod",
    "isfinite": "nt_isfinite",
    "isnan": "nt_isnan",
    "nearbyint": "nt_nearbyint",
    "cos": "nt_cos",
    "cosh": "nt_cosh",
    "erf": "nt_erf",
    "exp": "nt_exp",
    "exp2": "nt_exp2",
    "expm1": "nt_expm1",
    "floor": "nt_floor",
    "log": "nt_log",
    "log1p": "nt_log1p",
    "log2": "nt_log2",
    "log10": "nt_log10",
    "max": "max",
    "maximum": "max",
    "min": "min",
    "minimum": "min",
    "pow": "nt_pow",
    "rsqrt": "nt_rsqrt",
    "sigmoid": "nt_sigmoid",
    "sin": "nt_sin",
    "sinh": "nt_sinh",
    "tan": "nt_tan",
    "tanh": "nt_tanh",
}


def _ascendc_validate_atomics(kernel: Kernel) -> None:
    """Reject updates without a validated cross-kernel atomic primitive.

    Serial scalar writes inside one launch do not establish atomicity with
    concurrently executing kernels on other streams.
    """
    program = kernel.ssa

    if program is None:
        return

    uses_atomics = any(
        operation.opcode == "mem.atomic_add"
        for block in program.blocks
        for operation in _walk_ops(block.operations)
    )

    if uses_atomics:
        raise ValueError(
            "The AscendC backend does not support atomic updates: a validated "
            "device atomic primitive is required for concurrent launches."
        )


def _ascendc_support(context: ModuleRenderContext, body: str) -> str:
    """Emit helper functions required by the kernel body."""
    operations = {id(operation): operation for operation in context.operations.values()}
    lines: list[str] = [
        """struct NtBFloat16 {
    uint16_t bits;
    NtBFloat16() = default;
    __aicore__ inline NtBFloat16(float value) {
        union { float f; int32_t i; } word;
        word.f = value;
        if ((word.i & 0x7fffffff) > 0x7f800000) { bits = (uint16_t)((word.i >> 16) | 64); }
        else { bits = (uint16_t)(((uint32_t)word.i + 0x7fffu + ((word.i >> 16) & 1)) >> 16); }
    }
    __aicore__ inline operator float() const {
        union { float f; int32_t i; } word;
        word.i = (int32_t)bits << 16;
        return word.f;
    }
};
// Reserve the last 128 bytes of UB for scalar DMA scratch. The tile arena
// is separately bounded at UB - 256 bytes; all GM accesses use DMA, not DCache.

template<class T> __aicore__ inline T nt_dma_load(const __gm__ T* base, int64_t index) {
 return base[index];
}
template<class T> __aicore__ inline void nt_dma_store(__gm__ T* base, int64_t index,T value) {
 base[index] = value;
}

template <class T> struct _nt_value_cast;
template <class T> __aicore__ inline T nt_scalar_load(const __gm__ T *base, int64_t index) {
    return nt_dma_load(base, index);
}
__aicore__ inline NtBFloat16 nt_scalar_load(const __gm__ NtBFloat16 *base, int64_t index) {
    NtBFloat16 result; result.bits = nt_dma_load((const __gm__ uint16_t *)base, index); return result;
}
template <class T, class V> __aicore__ inline void nt_scalar_store(__gm__ T *base, int64_t index, V value) {
    nt_dma_store(base, index, _nt_value_cast<T>::apply(value));
}
template <class V> __aicore__ inline void nt_scalar_store(__gm__ NtBFloat16 *base, int64_t index, V value) {
    NtBFloat16 result((float)value); nt_dma_store((__gm__ uint16_t *)base, index, result.bits);
}
template <class T> struct NtWhereValue {
    using type = typename std::conditional<std::is_same<T, NtBFloat16>::value
        || std::is_same<T, half>::value, float, T>::type;
};
template <class A, class B>
__aicore__ inline auto nt_scalar_where(bool condition, A yes, B no)
    -> typename std::common_type<typename NtWhereValue<A>::type, typename NtWhereValue<B>::type>::type {
    using R = typename std::common_type<typename NtWhereValue<A>::type, typename NtWhereValue<B>::type>::type;
    return condition ? static_cast<R>(yes) : static_cast<R>(no);
}

template <class T> __aicore__ inline float nt_to_float(T value) {
    return static_cast<float>(value);
}
__aicore__ inline float nt_to_float(bool value) { return value ? 1.0f : 0.0f; }
__aicore__ inline float nt_to_float(uint64_t value) {
    if (!value) { return 0.0f; }
    uint64_t leading = value;
    int exponent = 0;
    for (; leading > 1; leading >>= 1) { ++exponent; }
    uint64_t significand;
    if (exponent <= 23) { significand = value << (23 - exponent); }
    else {
        int shift = exponent - 23;
        significand = value >> shift;
        uint64_t rest = value - (significand << shift);
        uint64_t halfway = uint64_t(1) << (shift - 1);
        if (rest > halfway || (rest == halfway && (significand & 1))) {
            ++significand;
        }
        if (significand == (uint64_t(1) << 24)) {
            significand >>= 1;
            ++exponent;
        }
    }
    // CCEC scalar wide-integer casts may narrow through int32. Construct
    // FP32 bits after one ties-to-even rounding, including carry to 2^64.
    union { uint32_t bits; float value; } result;
    result.bits = ((uint32_t)(exponent + 127) << 23)
        | ((uint32_t)significand & 0x007fffffu);
    return result.value;
}
__aicore__ inline float nt_to_float(int64_t value) {
    uint64_t bits = (uint64_t)value;
    float magnitude = nt_to_float(value < 0 ? uint64_t(0) - bits : bits);
    return value < 0 ? -magnitude : magnitude;
}
__aicore__ inline float nt_to_float(uint32_t value) {
    return nt_to_float((uint64_t)value);
}"""
    ]

    lines.append(render_math_support(body))

    if any(operation.opcode == "math.rand" for operation in operations.values()):
        lines.append(
            """\
// 64-bit immediates cannot be loaded on the scalar path, so the generator
// is kept entirely in uint32 arithmetic.
__aicore__ inline float ninetoothed_rand_uniform(
    uint64_t seed, uint64_t offset
) {
    uint32_t z = (uint32_t)(seed) ^ ((uint32_t)(offset) * 0x9E3779B1u);
    z = z + 0x6D2B79F5u;
    z = (z ^ (z >> 15)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    z = z ^ (z >> 16);
    // aicore disallows direct uint-to-float casts; the shift guarantees
    // the value fits in a positive int32 so the signed cast is exact.
    return (float)(int32_t)(z >> 8) * (1.0f / 16777216.0f);
}"""
        )

    return "\n\n".join(lines)


def _render_signature_params(params: list[str]) -> str:
    return ",\n".join(f"    {param}" for param in params)


def _auxiliary_param(name, tensors, half_storage=None) -> str:
    info = tensors.get(name)

    if info is not None and info.ndim == 0:
        if half_storage is not None and name in half_storage:
            return f"uint16_t {half_storage[name]}"
        return f"{_ascendc_type(info.dtype)} {name}"
    return f"int64_t {name}"


def _ascendc_type(dtype: str | None, kind: str | None = None) -> str:
    dtype = common.normalize_dtype(dtype)

    if kind == "pointer":
        return f"{_ascendc_type(dtype)}*"

    if kind == "index" or dtype in {"index", "int64"}:
        return "int64_t"

    types = {
        "float32": "float",
        "float16": "half",
        "bfloat16": "NtBFloat16",
        "int8": "int8_t",
        "uint8": "uint8_t",
        "int16": "int16_t",
        "uint16": "uint16_t",
        "int32": "int32_t",
        "uint32": "uint32_t",
        "uint64": "uint64_t",
        "bool": "bool",
    }

    if dtype == "float64":
        raise ValueError(
            "The AscendC backend does not support `float64` device arithmetic "
            "or conversions on the dav-c220 target."
        )

    if dtype in {"float8_e4m3fn", "float8_e5m2"}:
        raise ValueError(
            f"The AscendC backend does not support `{dtype}` in the scalar "
            "lowering yet."
        )

    if dtype not in types:
        raise ValueError(f"Unsupported AscendC SSA dtype: {dtype!r}.")
    return types[dtype]


TARGET = AscendCTarget()


def emit(kernel: Kernel):
    _ascendc_validate_atomics(kernel)

    return common.emit(kernel, TARGET)
