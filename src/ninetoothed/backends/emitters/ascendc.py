"""AscendC scalar lowering through the shared typed SSA emitter."""

import math
import os
import re
from dataclasses import dataclass, replace
from typing import Any

from ninetoothed.backends.core import Target
from ninetoothed.backends.emitters import ssa as common
from ninetoothed.backends.emitters.analysis import walk_ops as _walk_ops
from ninetoothed.backends.emitters.ascendc_math import render_math_support
from ninetoothed.backends.emitters.ascendc_reindex import render_repeat_copy
from ninetoothed.backends.emitters.ascendc_row_graph import render_row_dot, render_row_graph
from ninetoothed.backends.emitters.ascendc_small_matmul import render_small_matmul
from ninetoothed.backends.emitters.ascendc_softmax import render_short_row_softmax
from ninetoothed.backends.emitters.ascendc_logsoftmax import render_stable_row_softmax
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


_GUARD_LITERAL = re.compile(r"^[0-9\s()+\-*/%<>=!.]*$")


def _fold_guard_term(term):
    """Evaluate one ``&&`` operand when it mentions no runtime identifier.

    Returns True/False for a decidable term and None when the term still needs
    device-side values.  Short-circuiting operators are left alone because their
    C spelling does not match Python's.
    """
    text = term.strip()

    if not text or "||" in text or "&&" in text:
        return None

    stripped = text.replace("ULL", "").replace("ull", "").replace("U", "", 0)

    if re.search(r"[A-Za-z_]", stripped):
        return None

    if not _GUARD_LITERAL.fullmatch(stripped):
        return None

    try:
        return bool(eval(stripped, {"__builtins__": {}}, {}))
    except Exception:
        return None


def _fold_guard(guard):
    """Drop guard terms that resolve to a literal truth value.

    Only terms proven true are removed.  A term proven false is kept verbatim:
    it already makes the vector branch unreachable at runtime, and the generated
    shape of the kernel (and its fallback) must not depend on whether the tile
    happens to divide the element count.
    """
    if not guard or guard in {"true", "false"}:
        return guard

    kept = []

    for term in guard.split(" && "):
        if _fold_guard_term(term) is True:
            continue
        kept.append(term)

    return " && ".join(kept) if kept else "1"


def _is_flat_row_major_output(context, info):
    """Prove that a scalar task index maps to the dense output's same index."""
    attrs = info.attrs or {}
    shape = tuple(map(str, info.source_shape))
    axes = tuple(map(str, context.axes))
    templates = attrs.get("access_templates", ())
    if (
        not shape
        or not axes
        # Unit axes after the first add no addressing information: a tile of
        # `(1, width)` maps a task index exactly like a flat `(width,)` tile.
        or any(str(axis) != "1" for axis in (*context.outer_axes[1:], *axes[1:]))
        or len(templates) != 1
        or attrs.get("custom_tiling")
        or set(attrs.get("layout_operations", ())) - {"tile", "ravel", "flatten", "squeeze"}
    ):
        return False
    offsets = tuple(map(str, templates[0].get("offsets", ())))
    # A trailing unit axis carries no addressing information, so `(rows, 1)` is
    # dense exactly when `(rows,)` is; compare on the trimmed pair.
    # The dropped axis has extent one, so its own index is always zero whatever
    # the offset expression looks like.
    while len(shape) > 1 and shape[-1] == "1" and offsets:
        shape = shape[:-1]
        offsets = offsets[:-1]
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


def _ascendc_row_prefix(operations, reduce_op):
    """Collect the elementwise chain feeding a row reduce.

    Returns ``(source, instructions)`` where every instruction is one in-place
    2048-bit vector statement ``(name, literal)``.  ``None`` means the prefix
    is something a single in-place UB pass cannot evaluate.
    """
    constants = {}
    chain = []

    for operation in operations:
        if operation.opcode in {"arith.constant", "dtype.constant"}:
            try:
                constants[operation.results[0].name] = float(operation.attrs["value"])
            except (IndexError, KeyError, TypeError, ValueError):
                return None
        elif len(operation.results) != 1 or operation.regions:
            return None
        else:
            chain.append(operation)

    if not chain:
        return str(reduce_op.operands[0]), ()

    # `|x|` has no opcode of its own in the SSA: it lowers to
    # `select(x < 0, 0 - x, x)`, which aliases one vector Abs.
    if len(chain) == 3:
        compare, negate, select = chain
        operands = [str(value) for value in compare.operands]
        if (
            compare.opcode == "cmp.lt"
            and len(operands) == 2
            and constants.get(operands[1]) == 0.0
            and negate.opcode == "arith.sub"
            and [str(value) for value in negate.operands] == [operands[1], operands[0]]
            and select.opcode == "select.where"
            and [str(value) for value in select.operands]
            == [str(compare.results[0].name), str(negate.results[0].name), operands[0]]
            and str(reduce_op.operands[0]) == str(select.results[0].name)
        ):
            return operands[0], (("Abs", None),)

    candidates = sorted(
        {str(value) for value in chain[0].operands if str(value) not in constants}
    )
    if len(candidates) != 1:
        return None

    source = candidates[0]
    previous = source
    instructions = []

    for operation in chain:
        # Every operand must be the chain tail or a literal: that both proves the
        # chain is linear and keeps one in-place buffer safe (`x*x` stays legal).
        allowed = {previous} | set(constants)
        if any(str(value) not in allowed for value in operation.operands):
            return None

        operands = [str(value) for value in operation.operands]
        literals = [constants.get(value) for value in operands]
        known = [value for value in literals if value is not None]

        if operation.opcode in {"arith.maximum", "arith.minimum"} and len(operands) == 2:
            if len(known) != 1:
                return None
            instructions.append(
                ("Maxs" if operation.opcode == "arith.maximum" else "Mins", known[0])
            )
        elif operation.opcode == "arith.mul" and len(operands) == 2:
            if len(known) == 2:
                return None
            instructions.append(("Muls", known[0]) if known else ("Mul", None))
        elif operation.opcode == "arith.add" and len(operands) == 2:
            if len(known) != 1:
                return None
            instructions.append(("Adds", known[0]))
        elif operation.opcode == "arith.sub" and len(operands) == 2:
            # `c - x` costs the negation plus the add, since Adds offsets the buffer.
            if literals[0] is not None and literals[1] is None:
                instructions.append(("Muls", -1.0))
                if literals[0] != 0.0:
                    instructions.append(("Adds", literals[0]))
            elif literals[1] is not None and literals[0] is None:
                instructions.append(("Adds", -literals[1]))
            else:
                return None
        elif operation.opcode in {"arith.div", "arith.truediv"} and len(operands) == 2:
            if literals[0] is None and literals[1]:
                instructions.append(("Muls", 1.0 / literals[1]))
            elif literals[0] is not None and literals[1] is None:
                # `Reciprocal` is the Newton-seeded estimate (~2^-12 relative), which
                # is not accurate enough to feed a reduction; Div is exact to 0 ulp.
                instructions.append(("DivOne", None))
                if literals[0] != 1.0:
                    instructions.append(("Muls", literals[0]))
            else:
                return None
        elif len(operands) == 1:
            unary = {
                "math.abs": "Abs",
                "arith.absf": "Abs",
                "math.exp": "Exp",
                "math.log": "Ln",
                "math.sqrt": "Sqrt",
                "math.floor": "Floor",
            }.get(operation.opcode)
            if unary is None:
                if operation.opcode != "math.negf":
                    return None
                instructions.append(("Muls", -1.0))
            else:
                instructions.append((unary, None))
        else:
            return None

        previous = str(operation.results[0].name)

    if str(reduce_op.operands[0]) != previous:
        return None
    return source, tuple(instructions)


def _ascendc_row_prefix_code(instructions, buffer, ones, count):
    """Render the prefix instructions as in-place vector statements."""
    code = []
    for name, literal in instructions:
        if name == "DivOne":
            code.append(f"AscendC::Duplicate({ones}, 1.0f, {count});")
            code.append(f"AscendC::Div({buffer}, {ones}, {buffer}, {count});")
        elif name == "Mul":
            code.append(f"AscendC::Mul({buffer}, {buffer}, {buffer}, {count});")
        elif literal is None:
            code.append(f"AscendC::{name}({buffer}, {buffer}, {count});")
        else:
            # repr keeps a decimal point for whole numbers: aicore rejects `1f`
            # while accepting `1.0f`, and repr also covers exponent forms.
            code.append(
                f"AscendC::{name}({buffer}, {buffer}, {float(literal)!r}f, {count});"
            )
    return code


def _row_truth_reduction(operations):
    """Recognize min(float(x != 0), axis=1) != 0."""
    if len(operations) < 4 or len(operations) > 8 or operations[-1].opcode != "mem.store":
        return None
    pure_opcodes = {"arith.constant", "cmp.ne", "dtype.constant", "reduce.min",
                    "reduce.max", "tensor.cast"}
    if any(len(op.results) != 1 or op.regions or op.opcode not in pure_opcodes
           for op in operations[:-1]):
        return None
    values = {op.results[0].name: op for op in operations[:-1]}

    def nonzero(comparison):
        if comparison.opcode != "cmp.ne" or len(comparison.operands) != 2:
            return None
        source, zero = comparison.operands
        literal = values.get(zero)
        if literal and literal.opcode == "arith.constant" and literal.attrs["value"] == 0:
            return source
        return None

    try:
        result = values[operations[-1].operands[0]]
        reduction = values[nonzero(result)]
        if reduction.opcode not in ("reduce.min", "reduce.max") or len(reduction.operands) != 1:
            return None
        ref = reduction.operands[0]
        producer = values.get(ref)
        if (producer is not None and producer.opcode == "tensor.cast"
                and _normalize_dtype(producer.results[0].type.dtype) == "float32"):
            # all(x): reduce.min(float(x != 0)) != 0
            inner = values.get(producer.operands[0])
            source = nonzero(inner) if inner is not None else None
        else:
            # any(x): reduce.max(x) != 0 -- the reduce reads a float input
            # directly, with no inner nonzero/cast.
            source = ref
    except (IndexError, KeyError):
        return None
    return (reduction, source) if source is not None else None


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
    "math.round": "Round",
    "math.trunc": "Trunc",
    "math.rint": "Rint",
    "math.sign": "Sign",
    "math.erf": "Erf",
    "math.reciprocal": "Reciprocal",
    "math.neg": "Neg",
    "arith.neg": "Neg",
    "arith.invert": "Not",
}
# Composite unary recipes.  Each step is ("unary", Intrinsic) or
# ("scalar", Intrinsic, literal); the first step reads the source tile and
# every later step runs in place on the destination tile, so no scratch slot
# is needed.  In-place vector ops are supported by AscendC for these
# intrinsics.
_VECTOR_RECIPES = {
    # exp2(x) = exp(x * ln2)
    "math.exp2": (("scalar", "Muls", "0.6931471805599453f"), ("unary", "Exp")),
    # expm1(x) = exp(x) - 1
    "math.expm1": (("unary", "Exp"), ("scalar", "Adds", "-1.0f")),
    # log1p(x) = ln(1 + x)
    "math.log1p": (("scalar", "Adds", "1.0f"), ("unary", "Ln")),
    # log2(x) = ln(x) * log2(e)
    "math.log2": (("unary", "Ln"), ("scalar", "Muls", "1.4426950408889634f")),
    # log10(x) = ln(x) * log10(e)
    "math.log10": (("unary", "Ln"), ("scalar", "Muls", "0.4342944819032518f")),
    # rsqrt(x) = exp(-ln(x) / 2).  Both ``Rsqrt`` and ``Reciprocal`` are only
    # Newton-seeded estimates (~2^-12 relative), which misses the 1e-3
    # tolerance, while ``Ln`` and ``Exp`` are accurate enough for it.
    "math.rsqrt": (("unary", "Ln"), ("scalar", "Muls", "-0.5f"), ("unary", "Exp")),
    # sigmoid(x) = 1 / (1 + exp(-x))
    "math.sigmoid": (
        ("scalar", "Muls", "-1.0f"),
        ("unary", "Exp"),
        ("scalar", "Adds", "1.0f"),
        ("unary", "Reciprocal"),
    ),
}
# Scalar-right variants avoid materialising a constant tile.  Constant-left
# operands are swapped for the commutative ops and duplicated otherwise.
_VECTOR_SCALAR = {
    "arith.add": "Adds",
    "arith.sub": "Subs",
    "arith.mul": "Muls",
    "arith.div": "Divs",
    "arith.truediv": "Divs",
    "arith.maximum": "Maxs",
    "arith.minimum": "Mins",
    "arith.bitwise_and": "Ands",
    "arith.bitwise_or": "Ors",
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

# isnan(x) is a self-compare, so these predicate calls share the compare path.
_VECTOR_ISNAN = {"call.isnan", "call.libdevice.isnan"}

# Whole-row reductions map onto the hardware reduce pipe; the identity fills
# the tail of the last 64-element lane so a single mask covers every repeat.
_VECTOR_REDUCE = {
    "reduce.max": "WholeReduceMax",
    "reduce.min": "WholeReduceMin",
    "reduce.sum": "WholeReduceSum",
    "reduce.mean": "WholeReduceSum",
}
_VECTOR_REDUCE_IDENTITY = {
    "reduce.max": "(-::nt_inf())",
    "reduce.min": "(::nt_inf())",
    "reduce.sum": "(0.0f)",
    "reduce.mean": "(0.0f)",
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
                materialize_row_reductions=True,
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
        program = getattr(context.kernel, "ssa", None) or getattr(
            context.kernel, "_ssa", None
        )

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
                    and op.opcode not in _VECTOR_RECIPES \
                    and op.opcode not in _VECTOR_CMP and op.opcode != "select.where" \
                    and op.opcode != "call.fmod" and op.opcode != "call.copysign" \
                    and op.opcode not in _VECTOR_ISNAN:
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

        if any(dtype == "bool" for dtype in inputs.values()):
            # Boolean inputs arrive as one byte per element and the vector
            # plan stages every tile as the compute type; there is no byte
            # global buffer to copy from, so leave these to the scalar path.
            return None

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
        bool_output = dtype == "bool"

        if dtype not in {"float16", "float32", "int32", "bool"}:
            return None

        # The compute dtype is the shared input dtype.  A bool output stores one
        # 0/1 byte per element but is computed in the input's float/int type.
        # A pure literal fill has no input to inherit from, so the store target
        # supplies the element type.
        if fill_only:
            compute_dtype = dtype

            if compute_dtype not in {"float16", "float32", "int32"}:
                return None
        else:
            input_dtypes = set(inputs.values()) | set(scalar_params.values())
            if len(input_dtypes) != 1:
                return None
            compute_dtype = input_dtypes.pop()
            if compute_dtype not in {"float16", "float32", "int32"}:
                return None
            if not bool_output and compute_dtype != dtype:
                return None

        if bool_output and compute_dtype == "int32":
            # int32-int32 compares feed a byte store here, and combining two
            # such masks before the store produces a wrong tile on dav_c220
            # (the Compares lane form for masks is only exact when the mask is
            # the final value, as in logical_not).  A graph that combines masks
            # stays on the scalar path, where the baseline is already correct.
            if any(
                op.opcode in {"arith.bitwise_and", "arith.bitwise_or",
                              "arith.bitwise_xor"}
                for op in operations
            ):
                return None

        if bool_output and any(
            isinstance(dict(op.attrs).get("value"), bool)
            for op in operations
            if op.opcode == "arith.constant"
        ):
            # A bool literal in a predicate graph reaches Compares / Ands with
            # no matching overload (logical_xor_scalar's ``cmp.ne(mask, True)``),
            # so the whole graph keeps the scalar path.  Numeric literals such
            # as isnan's 0 and isfinite's inf are fine and stay vectorised.
            return None

        # Bulk DMA requires dense, disjoint storage and identical logical
        # domains; otherwise retain the general scalar access maps.
        output_info = tensor_infos[target]
        output_shape = output_info.source_shape or output_info.shape
        # A padded DSL tile domain can be larger than its backing allocation.
        # Unlike the scalar access maps, bulk DMA does not mask that padding.
        shape_guards = [f"(({total}) == ({common.product(output_shape)}))"]
        for name in inputs:
            input_info = tensor_infos[name]
            input_shape = input_info.source_shape or input_info.shape
            if len(input_shape) != len(output_shape):
                return None
            if any(
                str(a).isdecimal() and str(b).isdecimal() and int(a) != int(b)
                for a, b in zip(input_shape, output_shape)
            ):
                return None
            shape_guards.extend(
                f"(({a}) == ({b}))" for a, b in zip(input_shape, output_shape)
            )
        # A slice such as ``x[:, :half]`` keeps its source row stride: each row
        # is ``row_width`` wide with a gap of ``row_stride - row_width``.  Such
        # a tile cannot be fetched by one flat DataCopy, but it still streams
        # one row at a time, so record the geometry here and emit a strided
        # DataCopyParams load below.
        dtype_bytes = 1 if dtype == "bool" else (2 if dtype in {"float16", "bfloat16"} else 4)
        strided_inputs = {}
        for name in inputs:
            info = tensor_infos[name]
            shape = tuple(map(str, info.source_shape or info.shape))
            strides = tuple(map(str, info.source_strides or ()))
            if len(shape) != 2 or len(strides) != 2 or strides[1] != "1":
                continue
            if not all(text.strip().isdigit() for text in (shape[0], shape[1], strides[0])):
                continue
            row_width, row_stride = int(shape[1]), int(strides[0])
            if row_stride <= row_width:
                continue
            if (row_width * dtype_bytes) % 32 or (row_stride - row_width) * dtype_bytes % 32:
                continue
            strided_inputs[name] = (int(shape[0]), row_width, row_stride)

        layout_guard = dense_staging_memory_guard(
            context, tuple(inputs), (target,), allow_alias=True,
            dense_inputs=not strided_inputs,
        )
        shape_guards.extend(
            f"(((uintptr_t){gm[name]} % 32ULL) == 0)" for name in (*inputs, target)
        )
        if shape_guards:
            layout_guard += " && " + " && ".join(shape_guards)

        # A guard term built only from literals (tile arithmetic, element
        # counts) is decided at render time.  Dropping the proven-true ones
        # keeps the device-side precondition to the runtime pointer/size
        # checks, which is what a 4 us elementwise kernel can still afford.
        layout_guard = _fold_guard(layout_guard)

        type_name = _ascendc_type(compute_dtype)
        out_type = "uint8_t" if bool_output else type_name
        tile = 1024
        value_bytes = tile * 4
        mask_bytes = tile // 8
        uses = {}

        for index, op in enumerate(operations[:-1]):
            for ref in op.operands:
                uses.setdefault(str(ref), []).append(index)

        last_use = {name: max(indices) for name, indices in uses.items()}
        constants = {}
        const_values = {}
        const_slots = {}
        slot_of = {}
        slot_kind = {}
        slot_owner = {}
        scratch_of = {}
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
            if math.isnan(number):
                # Predicate graphs such as isnan/isfinite compare against
                # infinities and NaN, so the non-finite literals must survive.
                return f"({type_name})(__builtin_nanf(\"\"))"
            if math.isinf(number):
                sign = "-" if number < 0 else ""
                return f"({type_name})({sign}__builtin_inff())"
            return f"({type_name})({number!r}f)"

        # Only dense graphs pay the slot tax: a graph with a handful of ops
        # already reaches its tuned tile, so dropping literal slots there
        # would only inflate the tile past the measured champion.
        dense_graph = len(operations) - 1 > 16

        def scalar_literal_only(name):
            """True when every read of `name` can be spelled as a literal.

            Scalar-right instructions (Muls/Adds/Maxs) and Compares take the
            literal directly, so a constant consumed only that way needs no
            UB tile.  Reserving one tile per literal used to push polynomial
            graphs to the smallest schedule (a single 1024-element tile),
            paying one full instruction dispatch per tile.
            """
            for other in operations[:-1]:
                if other.opcode == "arith.constant" or name not in other.operands:
                    continue
                if other.opcode in _VECTOR_CMP:
                    continue
                if other.opcode in _VECTOR_UNARY:
                    return False
                if other.opcode == "select.where":
                    return False
                if other.opcode not in _VECTOR_BINARY:
                    return False
                others = [str(ref) for ref in other.operands if str(ref) != name]
                if all(operand in const_names for operand in others):
                    # Two literal tiles: the text form cannot replace both.
                    return False
                if (
                    other.opcode not in _VECTOR_COMMUTATIVE
                    and other.operands
                    and str(other.operands[0]) == name
                ):
                    # Sub/Div keep the operand order, so a left-hand literal
                    # must be materialised as a tile.
                    return False
            return True

        for op in operations[:-1]:
            if op.opcode == "arith.constant":
                text = literal_text(op.attrs.get("value"))
                if text is None:
                    return None
                name = str(op.results[0].name)
                constants[name] = text
                const_values[name] = op.attrs.get("value")
                if (
                    name == str(store.operands[0])
                    or not dense_graph
                    or not scalar_literal_only(name)
                ):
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

            if op.opcode in _VECTOR_CMP or op.opcode in _VECTOR_ISNAN:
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
            if op.opcode == "call.fmod":
                # fmod(a,b) = a - trunc(a/b)*b needs one extra value tile to
                # hold the intermediate quotient; reserve it alongside the
                # result slot so it participates in tile scaling.
                scratch_of[result] = [("value", alloc_slot("value"))]
            elif op.opcode == "call.copysign":
                # copysign(a,b) = select(b<0, -|a|, |a|) needs a value tile for
                # -|a| and a mask tile for the sign test.
                scratch_of[result] = [
                    ("value", alloc_slot("value")),
                    ("mask", alloc_slot("mask")),
                ]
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

        # A bool store needs 1.0/0.0 broadcast tiles and a select result tile to
        # unpack the final mask; reserve them so they participate in tile scaling.
        bool_scratch = []
        if bool_output:
            # 1.0, 0.0, select result, and a half tile for the float->half->uint8
            # cast (AscendC has no direct float->uint8 Cast).
            bool_scratch = [alloc_slot("value") for _ in range(4)]

        # Account for the entire UB allocation, including two buffers for
        # every input and output queue, before selecting the tile.  Reserving
        # 16 KiB leaves space for runtime bookkeeping on a 192 KiB 910B UB.
        # The output queue is included even for copy-only graphs, which is a
        # conservative bound because those graphs do not allocate one.
        element_bytes = 1 if dtype == "bool" else (2 if dtype == "float16" else 4)
        arena_per_unit = max(1024 * 4, next_offset)
        queues_per_unit = 2 * (len(inputs) + 1) * 1024 * element_bytes
        budget_scale = min(8, (168 * 1024) // (arena_per_unit + queues_per_unit))
        # ``NINETOOTHED_VECTOR_TILE_CAP`` bounds the tile scale for tuning
        # experiments: a wider tile streams with fewer DataCopy rounds, while a
        # narrower tile divides the row range into finer units and can balance
        # the block grid better.
        cap = int(os.environ.get("NINETOOTHED_VECTOR_TILE_CAP", "8"))
        scale = min(cap, budget_scale)

        if scale < 1:
            return None
        scale = 1 << (scale.bit_length() - 1)

        for _, row_width, _stride in strided_inputs.values():
            if tile % row_width:
                # A tile that cannot be cut on a row boundary would straddle a
                # gap, so this graph keeps the scalar path.
                return None

        if scale > 1:
            slot_of = {name: offset * scale for name, offset in slot_of.items()}
            const_slots = {name: offset * scale for name, offset in const_slots.items()}
            slot_owner = {offset * scale: owner for offset, owner in slot_owner.items()}
            scratch_of = {
                name: [(kind, offset * scale) for kind, offset in slots]
                for name, slots in scratch_of.items()
            }
            bool_scratch = [offset * scale for offset in bool_scratch]
            next_offset *= scale

        tile = 1024 * scale
        context.scheduled_metadata["ascendc_vector_tile"] = tile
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
        mask_names = {
            str(op.results[0].name)
            for op in operations[:-1]
            if op.opcode in _VECTOR_CMP or op.opcode in _VECTOR_ISNAN
        }
        lines = []

        # floor_divide(x,y) is mathematically floor(x/y).  The kernel spells it
        # out via fmod/copysign/where; emit the direct Div+Floor form for that
        # fingerprint (matches the IEEE reference, including inf/nan and the
        # signed-zero of x/y), which is far cheaper than the full graph.
        opcode_set = {op.opcode for op in operations}
        simplify_floor_div = (
            not bool_output
            and dtype == "float32"
            and {"call.fmod", "call.copysign", "math.floor"} <= opcode_set
            and len(inputs) + len(scalar_params) == 2
        )

        for index, op in enumerate(operations[:-1]):
            if simplify_floor_div:
                continue
            if op.opcode == "arith.constant":
                continue
            result = str(op.results[0].name)
            prefix = "nt_m" if slot_kind[result] == "mask" else "nt_s"
            if result == final_value and not bool_output:
                dst = "nt_out"
            else:
                dst = f"{prefix}{slot_of[result]}"
            refs = [str(ref) for ref in op.operands]

            # A bit-mask may only feed another bit-mask operation.  Mixing one
            # into a value op would require materialising it as 0/1 first, which
            # has no int32 lane on dav_c220; those graphs keep the scalar path.
            mask_refs = [ref for ref in refs if slot_kind.get(ref) == "mask"]

            if mask_refs and not (
                op.opcode == "select.where"
                or len(mask_refs) == len(refs)
                or (
                    # A mask that stays a mask is fine (a predicate chain).
                    # ``cmp.ne(mask, 0)`` (isnan, isfinite) is exact, but a
                    # bool literal reaches Compares with no matching overload
                    # (``cmp.ne(mask, True)`` in logical_xor_scalar), so that
                    # shape stays on the scalar path.
                    slot_kind.get(result) == "mask"
                    and not (
                        op.opcode.startswith("cmp.")
                        and any(isinstance(constants.get(ref), bool) for ref in refs)
                    )
                )
            ):
                return None

            if op.opcode in _VECTOR_ISNAN:
                # NaN compares unequal to itself, so this is a self-compare and
                # needs no constant tile.
                a = operand(refs[0], index)

                if a is None:
                    return None
                # The hardware compare is ordered, so a NaN self-compare is
                # false for every mode.  Comparing EQ and complementing the
                # bit-mask is the one spelling that still separates NaN out.
                lines.append(
                    f"AscendC::Compare({dst}, {a}, {a}, CMPMODE::EQ, nt_n);"
                )
                lines.append(
                    f"AscendC::Not({dst}.ReinterpretCast<uint16_t>(), "
                    f"{dst}.ReinterpretCast<uint16_t>(), nt_n / 16);"
                )
                continue

            if op.opcode in _VECTOR_CMP:
                mode = _VECTOR_CMP[op.opcode]
                lhs, rhs = refs
                a = operand(lhs, index)
                b = operand(rhs, index)

                if a is None:
                    return None
                # Comparing two bool masks is a bitwise op over the bit-mask
                # bytes: a != b is Xor, a == b is Xor then Not.
                if (lhs in slot_kind and rhs in slot_kind
                        and slot_kind[lhs] == "mask" and slot_kind[rhs] == "mask"):
                    # Bitwise ops on a bit-mask run as uint16 over nt_n/16 lanes.
                    if op.opcode == "cmp.ne":
                        lines.append(
                            f"AscendC::Xor({dst}.ReinterpretCast<uint16_t>(), "
                            f"{a}.ReinterpretCast<uint16_t>(), "
                            f"{b}.ReinterpretCast<uint16_t>(), nt_n / 16);"
                        )
                    elif op.opcode == "cmp.eq":
                        lines.append(
                            f"AscendC::Xor({dst}.ReinterpretCast<uint16_t>(), "
                            f"{a}.ReinterpretCast<uint16_t>(), "
                            f"{b}.ReinterpretCast<uint16_t>(), nt_n / 16);"
                        )
                        lines.append(
                            f"AscendC::Not({dst}.ReinterpretCast<uint16_t>(), "
                            f"{dst}.ReinterpretCast<uint16_t>(), nt_n / 16);"
                        )
                    else:
                        return None
                    continue
                # A one-bit predicate mask compared with zero is the mask
                # itself (NE) or its bitwise complement (EQ); spelling it as an
                # And/Not over uint16 halves keeps the predicate vectorised.
                other = rhs if lhs in const_values or lhs in constants else lhs
                if (
                    slot_kind.get(result) == "mask" or result in mask_names
                ) and (slot_kind.get(other) == "mask" or other in mask_names):
                    zero = next(
                        (n for n in (lhs, rhs)
                         if n in const_values or n in constants),
                        None,
                    )
                    value = None
                    try:
                        value = float(const_values.get(zero))
                    except (TypeError, ValueError):
                        value = None
                    if value == 0.0:
                        if op.opcode == "cmp.ne":
                            lines.append(
                                f"AscendC::Or({dst}.ReinterpretCast<uint16_t>(), "
                                f"{a}.ReinterpretCast<uint16_t>(), "
                                f"{a}.ReinterpretCast<uint16_t>(), nt_n / 16);"
                            )
                            continue
                        if op.opcode == "cmp.eq":
                            lines.append(
                                f"AscendC::Not({dst}.ReinterpretCast<uint16_t>(), "
                                f"{a}.ReinterpretCast<uint16_t>(), nt_n / 16);"
                            )
                            continue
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
                recipe = _VECTOR_RECIPES.get(op.opcode)

                if recipe is not None:
                    for step_index, step in enumerate(recipe):
                        step_src = src if step_index == 0 else dst

                        if step[0] == "unary":
                            lines.append(
                                f"AscendC::{step[1]}({dst}, {step_src}, nt_n);"
                            )
                        else:
                            lines.append(
                                f"AscendC::{step[1]}({dst}, {step_src}, "
                                f"({type_name})({step[2]}), nt_n);"
                            )
                    continue

                fn = _VECTOR_UNARY.get(op.opcode)

                if fn is None:
                    return None
                if dtype == "int32" and fn == "Not":
                    # 32-bit bitwise not must also count 16-bit lanes.
                    lines.append(
                        f"AscendC::Not({dst}.ReinterpretCast<uint16_t>(), "
                        f"{src}.ReinterpretCast<uint16_t>(), nt_n * 2);"
                    )
                else:
                    lines.append(f"AscendC::{fn}({dst}, {src}, nt_n);")
                continue

            if len(refs) != 2:
                return None

            if op.opcode == "call.fmod":
                lhs, rhs = refs
                a = operand(lhs, index)
                b = operand(rhs, index)

                if a is None or b is None:
                    return None
                # fmod(a,b) = a - trunc(a/b)*b.  A constant divisor already
                # occupies a broadcast value tile, so the same vector sequence
                # covers both the tensor and scalar variants.
                tmp = f"nt_s{scratch_of[result][0][1]}"
                lines.append(f"AscendC::Div({tmp}, {a}, {b}, nt_n);")
                lines.append(f"AscendC::Trunc({tmp}, {tmp}, nt_n);")
                lines.append(f"AscendC::Mul({tmp}, {tmp}, {b}, nt_n);")
                lines.append(f"AscendC::Sub({dst}, {a}, {tmp}, nt_n);")
                continue

            if op.opcode == "call.copysign":
                lhs, rhs = refs
                a = operand(lhs, index)
                b = operand(rhs, index)

                if a is None or b is None:
                    return None
                # copysign(a,b) = select(b<0, -|a|, |a|).
                neg_slot, mask_slot = scratch_of[result]
                tmp = f"nt_s{neg_slot[1]}"
                mask = f"nt_m{mask_slot[1]}"
                lines.append(f"AscendC::Abs({dst}, {a}, nt_n);")
                lines.append(
                    f"AscendC::Compares({mask}, {b}, ({type_name})(0.0f), "
                    f"CMPMODE::LT, nt_n);"
                )
                lines.append(
                    f"AscendC::Muls({tmp}, {dst}, ({type_name})(-1), nt_n);"
                )
                lines.append(
                    f"AscendC::Select({dst}, {mask}, {tmp}, {dst}, "
                    f"AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, nt_n);"
                )
                continue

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

            if (dtype == "int32" and src is not None
                    and op.opcode in {"arith.bitwise_and", "arith.bitwise_or",
                                      "arith.bitwise_xor"}):
                # int32 scalar bitwise: the constant slot already holds the
                # scalar as int32 ([lo, hi] per 32-bit word).  Reinterpreting
                # it as uint16 keeps the high lane at the scalar's high bits
                # (0 for small scalars), so And/Or/Xor over 2N lanes is exact.
                vector_src = operand(src, index)
                const_name = rhs if rhs in constants else lhs
                slot = const_slots[const_name]
                lines.append(
                    f"AscendC::{fn}({dst}.ReinterpretCast<uint16_t>(), "
                    f"{vector_src}.ReinterpretCast<uint16_t>(), "
                    f"nt_s{slot}.ReinterpretCast<uint16_t>(), nt_n * 2);"
                )
                continue

            if src is not None and scalar_name is not None:
                vector_src = operand(src, index)

                if vector_src is None:
                    return None
                # int32 scalar bitwise has no native 32-bit Ands/Ors lane
                # count; keep the proven scalar fallback for those graphs.
                if dtype == "int32" and scalar_name in {"Ands", "Ors"}:
                    return None
                if scalar_name == "Subs":
                    # CANN has no Subs; a scalar-right subtraction is Adds of
                    # the negated literal.
                    lines.append(
                        f"AscendC::Adds({dst}, {vector_src}, -({text}), nt_n);"
                    )
                elif scalar_name == "Divs":
                    # CANN has no Divs; a scalar-right division is Muls of the
                    # reciprocal.
                    lines.append(
                        f"AscendC::Muls({dst}, {vector_src}, 1.0f / ({text}), nt_n);"
                    )
                else:
                    lines.append(
                        f"AscendC::{scalar_name}({dst}, {vector_src}, {text}, nt_n);"
                    )
                continue

            a, b = operand(lhs, index), operand(rhs, index)

            if a is None or b is None:
                return None
            count = "nt_n / 8" if slot_kind.get(result) == "mask" else "nt_n"
            if fn in {"And", "Or", "Xor"} and slot_kind.get(result) == "mask":
                # A bit-mask is uint8; CANN bitwise And/Or/Xor only count 16-bit
                # lanes, so reinterpret as uint16 over nt_n/16 lanes.
                lines.append(
                    f"AscendC::{fn}({dst}.ReinterpretCast<uint16_t>(), "
                    f"{a}.ReinterpretCast<uint16_t>(), "
                    f"{b}.ReinterpretCast<uint16_t>(), nt_n / 16);"
                )
            elif dtype == "int32" and fn in {"And", "Or", "Xor"}:
                # CANN vector And/Or/Xor count 16-bit lanes, so a 32-bit tile
                # must be reinterpreted as uint16 with twice the element count.
                lines.append(
                    f"AscendC::{fn}({dst}.ReinterpretCast<uint16_t>(), "
                    f"{a}.ReinterpretCast<uint16_t>(), "
                    f"{b}.ReinterpretCast<uint16_t>(), nt_n * 2);"
                )
            else:
                lines.append(f"AscendC::{fn}({dst}, {a}, {b}, {count});")

        if simplify_floor_div:
            fmod_op = next(op for op in operations if op.opcode == "call.fmod")
            x_name, y_name = (str(r) for r in fmod_op.operands)
            a = operand(x_name, 0)
            b = operand(y_name, 0)
            if a is None or b is None:
                return None
            lines.append(f"AscendC::Div(nt_out, {a}, {b}, nt_n);")
            lines.append(f"AscendC::Floor(nt_out, nt_out, nt_n);")

        if bool_output:
            # Unpack the final mask/value into a 0/1 byte tile for the store.
            # AscendC has no float->uint8 Cast, so round-trip through half.
            b_one, b_zero, b_sel, b_half = bool_scratch
            if slot_kind[final_value] == "mask":
                if compute_dtype == "int32":
                    # The byte-mask Select only accepts half and float lanes on
                    # dav_c220, so an integer graph picks 0/1 in the half domain
                    # and casts straight to the byte store.
                    half_one = f"nt_s{b_one}.ReinterpretCast<half>()"
                    half_zero = f"nt_s{b_zero}.ReinterpretCast<half>()"
                    half_sel = f"nt_s{b_sel}.ReinterpretCast<half>()"
                    lines.append(
                        f"AscendC::Duplicate({half_one}, (half)1.0f, nt_n);"
                    )
                    lines.append(
                        f"AscendC::Duplicate({half_zero}, (half)0.0f, nt_n);"
                    )
                    lines.append(
                        f"AscendC::Select({half_sel}, nt_m{slot_of[final_value]}, "
                        f"{half_one}, {half_zero}, "
                        f"AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, nt_n);"
                    )
                    lines.append(
                        f"AscendC::Cast(nt_out, {half_sel}, "
                        f"AscendC::RoundMode::CAST_RINT, nt_n);"
                    )
                else:
                    lines.append(
                        f"AscendC::Duplicate(nt_s{b_one}, ({type_name})(1.0f), nt_n);"
                    )
                    lines.append(
                        f"AscendC::Duplicate(nt_s{b_zero}, ({type_name})(0.0f), nt_n);"
                    )
                    lines.append(
                        f"AscendC::Select(nt_s{b_sel}, nt_m{slot_of[final_value]}, "
                        f"nt_s{b_one}, nt_s{b_zero}, "
                        f"AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, nt_n);"
                    )
                    lines.append(
                        f"AscendC::Cast(nt_s{b_half}.ReinterpretCast<half>(), nt_s{b_sel}, "
                        f"AscendC::RoundMode::CAST_RINT, nt_n);"
                    )
                    lines.append(
                        f"AscendC::Cast(nt_out, nt_s{b_half}.ReinterpretCast<half>(), "
                        f"AscendC::RoundMode::CAST_RINT, nt_n);"
                    )
            else:
                lines.append(
                    f"AscendC::Cast(nt_s{b_half}.ReinterpretCast<half>(), "
                    f"nt_s{slot_of[final_value]}, AscendC::RoundMode::CAST_RINT, nt_n);"
                )
                lines.append(
                    f"AscendC::Cast(nt_out, nt_s{b_half}.ReinterpretCast<half>(), "
                    f"AscendC::RoundMode::CAST_RINT, nt_n);"
                )

        copy_only = not lines

        if copy_only:
            # Only a direct pass-through of the single input is a copy; a fill
            # or a computed value must take the compute path below.
            if len(inputs) == 1 and stored == next(iter(inputs)):
                # A bulk copy is valid only when the input's access template is
                # the same dense map as the output's.  A permuted/reindexed
                # input (e.g. channel_shuffle) must fall back to the scalar
                # access maps, which apply the real index expression.
                src_attrs = tensor_infos[stored].attrs or {}
                dst_attrs = tensor_infos[target].attrs or {}
                src_tpl = src_attrs.get("access_templates", ())
                dst_tpl = dst_attrs.get("access_templates", ())
                if (len(src_tpl) != 1 or len(dst_tpl) != 1
                        or len(src_tpl[0]["offsets"]) != len(dst_tpl[0]["offsets"])):
                    return None
                import sympy
                names = set(re.findall(
                    r"[A-Za-z_]\w*",
                    " ".join((*src_tpl[0]["offsets"], *dst_tpl[0]["offsets"])),
                ))
                syms = {name: sympy.Symbol(name, integer=True) for name in names}
                if any(
                    sympy.simplify(
                        sympy.sympify(str(a), locals=syms)
                        - sympy.sympify(str(b), locals=syms)
                    ) != 0
                    for a, b in zip(src_tpl[0]["offsets"], dst_tpl[0]["offsets"])
                ):
                    return None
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
                    f"AscendC::Duplicate(nt_out, ({out_type})({constants[stored]}), nt_n);"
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
            | {f"    auto nt_m{offset} = nt_arena_mask[{offset}];"
               if kind == "mask"
               else f"    auto nt_s{offset} = nt_arena_value[{offset // 4}];"
               for slots in scratch_of.values() for kind, offset in slots}
            | {f"    auto nt_s{offset} = nt_arena_value[{offset // 4}];"
               for offset in bool_scratch}
        )
        slot_decls = "\n".join(decls)
        # The literal text keeps its Python-side spelling ("0.0f"), while a
        # boolean graph computes in an integer slot type; cast every constant
        # to the slot element type so the Duplicate template deduces one T.
        const_init = "\n".join(
            f"    AscendC::Duplicate(nt_s{offset}, ({type_name})({constants[name] if name in constants else name}), {tile});"
            for name, offset in const_slots.items()
        )
        input_decls = "\n".join(
            f"    AscendC::TQue<AscendC::TPosition::VECIN, 2> nt_qe_{name};"
            for name in inputs
        )
        def _input_global(name):
            if name in strided_inputs:
                # A strided slice is addressed row by row below, so the base is
                # the buffer start instead of this block's element offset.
                return (
                    f"    AscendC::GlobalTensor<{type_name}> nt_gi_{name};"
                    f"    nt_gi_{name}.SetGlobalBuffer((__gm__ {type_name}*)({gm[name]}), nt_chunk);"
                )

            return (
                f"    AscendC::GlobalTensor<{type_name}> nt_gi_{name};"
                f"    nt_gi_{name}.SetGlobalBuffer((__gm__ {type_name}*)({gm[name]}) + nt_begin, nt_chunk);"
            )

        global_decls = "\n".join(_input_global(name) for name in inputs)
        output_decl = (
            f"    AscendC::GlobalTensor<{out_type}> nt_go;\n"
            f"    nt_go.SetGlobalBuffer((__gm__ {out_type}*)({gm[target]}) + nt_begin, nt_chunk);"
        )
        input_init = "\n".join(
            f"    pipe.InitBuffer(nt_qe_{name}, 2, {tile} * sizeof({type_name}));"
            for name in inputs
        )
        def _load_expr(name, index_expr, dst):
            """Bulk load for one input tile, honouring a strided source."""
            if name in strided_inputs:
                _, row_width, row_stride = strided_inputs[name]
                blocks_per_row = row_width * dtype_bytes // 32
                gap_blocks = (row_stride - row_width) * dtype_bytes // 32
                rows_per_tile = tile // row_width

                return (
                    f"AscendC::DataCopy({dst}, "
                    f"nt_gi_{name}[(({index_expr}) / {row_width}) * {row_stride}], "
                    f"AscendC::DataCopyParams({rows_per_tile}, {blocks_per_row}, "
                    f"{gap_blocks}, 0));"
                )

            return f"AscendC::DataCopy({dst}, nt_gi_{name}[{index_expr} - nt_begin], nt_n);"

        input_copy = "\n".join(
            f"        auto nt_l_{name} = nt_qe_{name}.AllocTensor<{type_name}>();\n"
            f"        {_load_expr(name, 'nt_base', f'nt_l_{name}')}\n"
            f"        nt_qe_{name}.EnQue(nt_l_{name});\n"
            f"        nt_l_{name} = nt_qe_{name}.DeQue<{type_name}>();"
            for name in inputs
        )
        # Software pipeline: the first tile is prefetched before the loop and
        # every iteration enqueues the next tile before computing the current
        # one.  Combined with a queue depth of two this keeps MTE2, the vector
        # pipe and MTE3 busy at the same time instead of serializing them.
        prologue_copy = "\n".join(
            f"        auto nt_p_{name} = nt_qe_{name}.AllocTensor<{type_name}>();\n"
            f"        {_load_expr(name, 'nt_begin', f'nt_p_{name}')}\n"
            f"        nt_qe_{name}.EnQue(nt_p_{name});"
            for name in inputs
        )
        dequeue_inputs = "\n".join(
            f"        auto nt_l_{name} = nt_qe_{name}.DeQue<{type_name}>();"
            for name in inputs
        )
        prefetch_inputs = "\n".join(
            f"            auto nt_n_{name} = nt_qe_{name}.AllocTensor<{type_name}>();\n"
            f"            {_load_expr(name, 'nt_next', f'nt_n_{name}')}\n"
            f"            nt_qe_{name}.EnQue(nt_n_{name});"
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
            out_decls = "    AscendC::TQue<AscendC::TPosition::VECOUT, 2> nt_qe_out;"
            out_init = f"    pipe.InitBuffer(nt_qe_out, 2, {tile} * sizeof({out_type}));"
            out_alloc = f"        auto nt_out = nt_qe_out.AllocTensor<{out_type}>();"
            out_copy = (
                f"        nt_qe_out.EnQue<{out_type}>(nt_out);\n"
                f"        nt_out = nt_qe_out.DeQue<{out_type}>();\n"
                f"        AscendC::DataCopy(nt_go[nt_base - nt_begin], nt_out, nt_n);\n"
                f"        nt_qe_out.FreeTensor(nt_out);"
            )

        return f"""const int64_t nt_block_total = (int64_t)GetBlockNum();
const int64_t nt_chunk = ((({total}) + nt_block_total * {tile} - 1) / (nt_block_total * {tile})) * {tile};
const int64_t nt_begin = (int64_t)GetBlockIdx() * nt_chunk;
const int64_t nt_end = nt_begin + nt_chunk < ({total}) ? nt_begin + nt_chunk : ({total});
if (({layout_guard}) && ({total}) % {tile} == 0) {{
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
    const int64_t nt_n = {tile};
    if (nt_begin < nt_end) {{
{prologue_copy}
    }}
    for (int64_t nt_base = nt_begin; nt_base < nt_end; nt_base += {tile}) {{
{dequeue_inputs}
        const int64_t nt_next = nt_base + {tile};
        if (nt_next < nt_end) {{
{prefetch_inputs}
        }}
{out_alloc}
{math_body}
{out_copy}
{input_free}
    }}
}} else {{
SCALAR_BODY_PLACEHOLDER
}}"""

    @staticmethod
    def _cube_matmul_plan(context, gm, total):
        if os.environ.get("NINETOOTHED_ASCENDC_CUBE", "0") != "1":
            return None

        """Lower a tiled ``linalg.dot`` accumulator to the Cube pipe.

        The generic emitter renders ``linalg.dot`` as a scalar k-loop per output
        element, i.e. M*N*K scalar multiply-adds with scalar GM reads -- the
        reason the linear family sits near 0.05x.  Cube kernels stage both
        factors GM -> L1 -> L0A/L0B and issue one ``Mmad`` per (BM, BN, BK) tile,
        accumulating in L0C.  L0C is readable only by the cube core, while the
        bias add is a vector op, so the two halves are split across the MIX
        pair: the cube core writes the product to ``out`` and signals, the
        vector core waits for that signal, adds the bias and rewrites ``out``.

        Engaged when the SSA is a single ``linalg.dot`` in a reduction loop with
        one bias add and one store, all operands sharing one float dtype, and
        M/N/K exact multiples of the tile.
        """
        program = getattr(context.kernel, "ssa", None) or getattr(
            context.kernel, "_ssa", None
        )

        if program is None or len(program.blocks) != 1:
            return None

        def walk(ops):
            for op in ops:
                yield op
                for region in op.regions:
                    yield from walk(region.operations)

        operations = tuple(walk(program.blocks[0].operations))
        dots = [op for op in operations if op.opcode == "linalg.dot"]

        if len(dots) != 1:
            return None
        if not any(op.opcode == "scf.for" for op in operations):
            return None

        stores = [op for op in operations if op.opcode == "mem.store"]

        if len(stores) != 1:
            return None

        target = str(stores[0].operands[1])

        if target not in gm:
            return None

        by_result = {str(result.name): op for op in operations for result in op.results}

        def origin(name):
            op = by_result.get(name)

            if op is None:
                return None
            if op.opcode in ("tensor.extract", "mem.load"):
                source = str(op.operands[0])

                return source if source in gm else None
            if op.opcode in ("linalg.dot", "scf.for", "tensor.zeros", "shape.dim"):
                return None
            for ref in op.operands:
                found = origin(str(ref))

                if found is not None:
                    return found
            return None

        dot = dots[0]
        a_name = origin(str(dot.operands[0]))
        b_name = origin(str(dot.operands[1]))

        if a_name is None or b_name is None or a_name == b_name:
            return None

        staged = {
            str(op.operands[0])
            for op in operations
            if op.opcode == "tensor.extract" and str(op.operands[0]) in gm
        }
        staged.discard(target)

        if a_name not in staged or b_name not in staged:
            return None

        bias = {
            str(ref)
            for op in operations
            if op.opcode == "arith.add"
            for ref in op.operands
            if str(ref) in gm and str(ref) != target
        } - {a_name, b_name}

        if len(bias) != 1:
            return None

        (c_name,) = bias

        tensor_infos = dict(context.tensors)
        dtypes = {
            _normalize_dtype(tensor_infos[name].dtype)
            for name in (a_name, b_name, c_name, target)
        }

        if len(dtypes) != 1:
            return None

        (dtype,) = dtypes

        if dtype not in ("float16", "float32"):
            return None

        a_info = tensor_infos[a_name]
        b_info = tensor_infos[b_name]
        c_info = tensor_infos[c_name]
        o_info = tensor_infos[target]

        a_shape = a_info.source_shape or a_info.shape
        b_shape = b_info.source_shape or b_info.shape
        c_shape = c_info.source_shape or c_info.shape
        o_shape = o_info.source_shape or o_info.shape

        if any(len(shape) != 2 for shape in (a_shape, b_shape, c_shape, o_shape)):
            return None

        m_expr, k_expr = (str(v) for v in a_shape)
        k2_expr, n_expr = (str(v) for v in b_shape)

        block = [str(v) for v in (o_info.attrs or {}).get("application_shape", ())]

        if len(block) != 2:
            return None

        bm, bn = block
        bk = None

        for shape in (a_info.attrs or {}).get("dtype_shapes", ()):
            if len(shape) == 2:
                bk = str(shape[1])

        if bk is None:
            return None

        guard = dense_staging_memory_guard(context, (a_name, b_name, c_name), (target,))

        if guard == "false":
            return None

        element_bytes = 4 if dtype == "float32" else 2
        tile_type = "float" if dtype == "float32" else "half"
        wide = dtype == "float32"

        context.scheduled_metadata["ascendc_cube"] = True
        context.scheduled_metadata["ascendc_vector_tile"] = 1

        if wide:
            bias_math = """            auto nt_res = nt_qo.AllocTensor<float>();
            AscendC::Add(nt_res, nt_ub0, nt_ub1,
                (uint32_t)(nt_cube_bm * nt_cube_bn));
"""
        else:
            bias_math = """            auto nt_res = nt_qo.AllocTensor<half>();
            AscendC::Cast(nt_res, nt_ub0, AscendC::RoundMode::CAST_NONE,
                (uint32_t)(nt_cube_bm * nt_cube_bn));
            AscendC::Add(nt_res, nt_res, nt_ub1,
                (uint32_t)(nt_cube_bm * nt_cube_bn));
"""

        return f"""const int64_t nt_cube_m = ({m_expr});
const int64_t nt_cube_n = ({n_expr});
const int64_t nt_cube_k = ({k_expr});
const int64_t nt_cube_k2 = ({k2_expr});
const int64_t nt_cube_bm = ({bm});
const int64_t nt_cube_bn = ({bn});
const int64_t nt_cube_bk = ({bk});
const bool nt_cube_ok = ({guard})
    && (nt_cube_k == nt_cube_k2)
    && (nt_cube_m % nt_cube_bm == 0) && (nt_cube_n % nt_cube_bn == 0)
    && (nt_cube_k % nt_cube_bk == 0)
    && ((nt_cube_bk * {element_bytes}) % 32 == 0)
    && ((nt_cube_k - nt_cube_bk) * {element_bytes} % 32 == 0)
    && ((nt_cube_bn * {element_bytes}) % 32 == 0)
    && ((nt_cube_n - nt_cube_bn) * {element_bytes} % 32 == 0);
if (nt_cube_ok) {{
    const int64_t nt_tiles_n = nt_cube_n / nt_cube_bn;
    const int64_t nt_tiles = (nt_cube_m / nt_cube_bm) * nt_tiles_n;
    const int64_t nt_rounds = nt_cube_k / nt_cube_bk;
    const uint8_t nt_a_blocks =
        (uint8_t)(nt_cube_bm * nt_cube_bk * {element_bytes} / 512);
    const uint8_t nt_b_blocks =
        (uint8_t)(nt_cube_bk * nt_cube_bn * {element_bytes} / 512);
    if ASCEND_IS_AIC {{
        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::TPosition::A1, 2> nt_qa1;
        AscendC::TQue<AscendC::TPosition::B1, 2> nt_qb1;
        AscendC::TQue<AscendC::TPosition::A2, 2> nt_qa2;
        AscendC::TQue<AscendC::TPosition::B2, 2> nt_qb2;
        AscendC::TQue<AscendC::TPosition::CO1, 2> nt_qc;
        pipe.InitBuffer(nt_qa1, 2, nt_cube_bm * nt_cube_bk * {element_bytes});
        pipe.InitBuffer(nt_qb1, 2, nt_cube_bk * nt_cube_bn * {element_bytes});
        pipe.InitBuffer(nt_qa2, 2, nt_cube_bm * nt_cube_bk * {element_bytes});
        pipe.InitBuffer(nt_qb2, 2, nt_cube_bk * nt_cube_bn * {element_bytes});
        pipe.InitBuffer(nt_qc, 2, nt_cube_bm * nt_cube_bn * sizeof(float));
        AscendC::GlobalTensor<{tile_type}> nt_ga;
        nt_ga.SetGlobalBuffer((__gm__ {tile_type}*)({gm[a_name]}),
            nt_cube_m * nt_cube_k);
        AscendC::GlobalTensor<{tile_type}> nt_gb;
        nt_gb.SetGlobalBuffer((__gm__ {tile_type}*)({gm[b_name]}),
            nt_cube_k * nt_cube_n);
        AscendC::GlobalTensor<{tile_type}> nt_go;
        nt_go.SetGlobalBuffer((__gm__ {tile_type}*)({gm[target]}),
            nt_cube_m * nt_cube_n);
        for (int64_t nt_t = (int64_t)GetBlockIdx(); nt_t < nt_tiles;
             nt_t += (int64_t)GetBlockNum()) {{
            const int64_t nt_row = (nt_t / nt_tiles_n) * nt_cube_bm;
            const int64_t nt_col = (nt_t % nt_tiles_n) * nt_cube_bn;
            auto nt_c = nt_qc.AllocTensor<float>();
            for (int64_t nt_r = 0; nt_r < nt_rounds; ++nt_r) {{
                const int64_t nt_off = nt_r * nt_cube_bk;
                auto nt_a1 = nt_qa1.AllocTensor<{tile_type}>();
                AscendC::DataCopy(nt_a1, nt_ga[nt_row * nt_cube_k + nt_off],
                    AscendC::DataCopyParams(nt_cube_bm,
                        nt_cube_bk * {element_bytes} / 32,
                        (nt_cube_k - nt_cube_bk) * {element_bytes} / 32, 0));
                nt_qa1.EnQue(nt_a1);
                auto nt_b1 = nt_qb1.AllocTensor<{tile_type}>();
                AscendC::DataCopy(nt_b1, nt_gb[nt_off * nt_cube_n + nt_col],
                    AscendC::DataCopyParams(nt_cube_bk,
                        nt_cube_bn * {element_bytes} / 32,
                        (nt_cube_n - nt_cube_bn) * {element_bytes} / 32, 0));
                nt_qb1.EnQue(nt_b1);
                nt_a1 = nt_qa1.DeQue<{tile_type}>();
                nt_b1 = nt_qb1.DeQue<{tile_type}>();
                auto nt_a2 = nt_qa2.AllocTensor<{tile_type}>();
                AscendC::LoadData(nt_a2, nt_a1,
                    AscendC::LoadData2DParams(0, nt_a_blocks, 1, 0, 0, false, 0));
                nt_qa2.EnQue(nt_a2);
                auto nt_b2 = nt_qb2.AllocTensor<{tile_type}>();
                AscendC::LoadData(nt_b2, nt_b1,
                    AscendC::LoadData2DParams(0, nt_b_blocks, 1, 0, 0, false, 0));
                nt_qb2.EnQue(nt_b2);
                nt_a2 = nt_qa2.DeQue<{tile_type}>();
                nt_b2 = nt_qb2.DeQue<{tile_type}>();
                AscendC::Mmad(nt_c, nt_a2, nt_b2,
                    AscendC::MmadParams((uint16_t)nt_cube_bm, (uint16_t)nt_cube_bn,
                        (uint16_t)nt_cube_bk, (uint8_t)0, false, nt_r == 0));
                nt_qa2.FreeTensor(nt_a2);
                nt_qb2.FreeTensor(nt_b2);
                nt_qa1.FreeTensor(nt_a1);
                nt_qb1.FreeTensor(nt_b1);
            }}
            nt_qc.EnQue(nt_c);
            nt_c = nt_qc.DeQue<float>();
            AscendC::DataCopy(nt_go[nt_row * nt_cube_n + nt_col], nt_c,
                AscendC::DataCopyParams(nt_cube_bm, nt_cube_bn * 4 / 32, 0,
                    (nt_cube_n - nt_cube_bn) * 4 / 32));
            nt_qc.FreeTensor(nt_c);
        }}
        AscendC::SetFlag<AscendC::HardEvent::FIX_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE3>(0);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(0x8);
    }}
    if ASCEND_IS_AIV {{
        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::TPosition::VECIN, 2> nt_qi;
        AscendC::TQue<AscendC::TPosition::VECOUT, 2> nt_qo;
        pipe.InitBuffer(nt_qi, 2, nt_cube_bm * nt_cube_bn * {element_bytes});
        pipe.InitBuffer(nt_qo, 2, nt_cube_bm * nt_cube_bn * {element_bytes});
        AscendC::GlobalTensor<{tile_type}> nt_gc;
        nt_gc.SetGlobalBuffer((__gm__ {tile_type}*)({gm[c_name]}),
            nt_cube_m * nt_cube_n);
        AscendC::GlobalTensor<{tile_type}> nt_go;
        nt_go.SetGlobalBuffer((__gm__ {tile_type}*)({gm[target]}),
            nt_cube_m * nt_cube_n);
        AscendC::CrossCoreWaitFlag(0x8);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int64_t nt_t = (int64_t)GetBlockIdx(); nt_t < nt_tiles;
             nt_t += (int64_t)GetBlockNum()) {{
            const int64_t nt_row = (nt_t / nt_tiles_n) * nt_cube_bm;
            const int64_t nt_col = (nt_t % nt_tiles_n) * nt_cube_bn;
            auto nt_ub0 = nt_qi.AllocTensor<{tile_type}>();
            AscendC::DataCopy(nt_ub0, nt_go[nt_row * nt_cube_n + nt_col],
                AscendC::DataCopyParams(nt_cube_bm, nt_cube_bn * {element_bytes} / 32,
                    (nt_cube_n - nt_cube_bn) * {element_bytes} / 32, 0));
            nt_qi.EnQue(nt_ub0);
            auto nt_ub1 = nt_qi.AllocTensor<{tile_type}>();
            AscendC::DataCopy(nt_ub1, nt_gc[nt_row * nt_cube_n + nt_col],
                AscendC::DataCopyParams(nt_cube_bm, nt_cube_bn * {element_bytes} / 32,
                    (nt_cube_n - nt_cube_bn) * {element_bytes} / 32, 0));
            nt_qi.EnQue(nt_ub1);
            nt_ub0 = nt_qi.DeQue<{tile_type}>();
            nt_ub1 = nt_qi.DeQue<{tile_type}>();
{bias_math}            nt_qo.EnQue(nt_res);
            nt_res = nt_qo.DeQue<{tile_type}>();
            AscendC::DataCopy(nt_go[nt_row * nt_cube_n + nt_col], nt_res,
                AscendC::DataCopyParams(nt_cube_bm, nt_cube_bn * {element_bytes} / 32, 0,
                    (nt_cube_n - nt_cube_bn) * {element_bytes} / 32));
            nt_qo.FreeTensor(nt_res);
            nt_qi.FreeTensor(nt_ub0);
            nt_qi.FreeTensor(nt_ub1);
        }}
    }}
}} else {{
SCALAR_BODY_PLACEHOLDER
}}"""

    @staticmethod
    def _vector_row_reduce_plan(context, gm, total):
        """Lower a whole-row reduction to the hardware reduce pipe.

        The scalar fallback walks a reduced axis one element at a time, so a
        (M, K) -> (M,) reduce costs K serialized GM loads per output.  CANN
        champion kernels DMA a slab of rows into UB and issue one
        ``WholeReduceMax``/``Sum``/``Min`` over it.  Two hardware details, both
        established empirically on 910B2, drive the emission below:

        * ``WholeReduceMax/Min`` write (value, index) pairs by default.
          ``WholeReduceSum`` writes one value per repeat.
        * ``srcRepStride`` counts 32-byte blocks (8 fp32 lanes), so a repeat
          advances by ``stride * 8`` elements.

        Rows are batched and double buffered: the next slab is enqueued before
        the current one is reduced.  Returns None outside the supported shape.
        """
        program = context.kernel.ssa

        if program is None or len(program.blocks) != 1:
            return None

        operations = program.blocks[0].operations

        # A row mean lowers to `reduce.sum` plus a division by the row width.
        # That trailing scalar scale is folded into the reduce write-back; only
        # a compile-time divisor is accepted, since the buffer is scaled in place.
        truth = _row_truth_reduction(operations)
        scale = None
        addend = None
        root = False
        expected = None
        prefix_steps = ()
        literals = {}
        if truth:
            reduce_op, source = truth
            store = operations[-1]
        elif len(operations) >= 2:
            # Elementwise work may feed the reduce directly, and a chain of shape-
            # and value-only steps may follow it: `sum/dim` for a row mean,
            # `[:, None]` for a keepdim shape. Both are folded into the single
            # load-compute-reduce-write-back pass instead of being materialised.
            indices = [i for i, op in enumerate(operations) if op.opcode in _VECTOR_REDUCE]
            if len(indices) != 1:
                return None
            reduce_index = indices[0]
            reduce_op, store = operations[reduce_index], operations[-1]
            literals = {
                str(op.results[0].name): op.attrs.get("value")
                for op in operations
                if op.opcode in {"arith.constant", "dtype.constant"} and op.results
            }
            prefix = _ascendc_row_prefix(operations[:reduce_index], reduce_op)
            if prefix is None:
                return None
            source, prefix_steps = prefix
            expected = str(reduce_op.results[0].name)
            for step in operations[reduce_index + 1 : -1]:
                if step.opcode in {"arith.constant", "dtype.constant"}:
                    # The epsilon of ``sum + eps`` is read through ``literals``
                    # when the add is visited; the constant itself is not a
                    # step in the value chain.
                    continue
                if len(step.results) != 1:
                    return None
                step_names = [str(value) for value in step.operands]
                if (
                    step.opcode == "arith.add"
                    and expected in step_names
                    and len(step_names) == 2
                ):
                    # ``sum/d + eps`` puts the literal on either side.
                    if addend is not None:
                        return None
                    other = step_names[1] if step_names[0] == expected else step_names[0]
                    try:
                        addend = float(literals[other])
                    except (KeyError, TypeError, ValueError):
                        return None
                    expected = str(step.results[0].name)
                    continue
                if step.operands[:1] != (expected,):
                    return None
                if step.opcode in {"arith.div", "arith.truediv"}:
                    if scale is not None or len(step.operands) != 2:
                        return None
                    divisor = (context.tensors or {}).get(str(step.operands[1]))
                    raw = (getattr(divisor, "attrs", None) or {}).get("constexpr_value")
                    try:
                        scale = 1.0 / float(raw)
                    except (TypeError, ValueError):
                        return None
                elif step.opcode == "math.sqrt":
                    # ``sqrt(sum(x*x)/d)`` is the L2/RMS norm shape: one extra
                    # vector op on the compacted statistics.
                    if root:
                        return None
                    root = True
                elif step.opcode not in {"tensor.view", "tensor.reshape"}:
                    return None
                expected = str(step.results[0].name)
            if str(store.operands[0]) != expected:
                return None
        else:
            return None

        if reduce_op.opcode not in _VECTOR_REDUCE or store.opcode != "mem.store":
            return None
        if reduce_op.regions or store.regions or len(reduce_op.operands) != 1:
            return None
        if str(reduce_op.attrs.get("axis")) != "1":
            return None

        target = str(store.operands[1])

        if not truth and str(store.operands[0]) != expected:
            return None
        if target != store.attrs.get("target") or target not in gm:
            return None
        if source not in gm or source == target:
            return None

        tensor_infos = dict(context.tensors)
        dtype = _normalize_dtype(tensor_infos[target].dtype)

        if dtype != ("bool" if truth else "float32"):
            return None
        if _normalize_dtype(tensor_infos[source].dtype) != "float32":
            return None

        input_shape = tensor_infos[source].source_shape or tensor_infos[source].shape
        output_shape = tensor_infos[target].source_shape or tensor_infos[target].shape

        if len(input_shape) != 2:
            return None
        # A keepdim result carries a trailing unit axis that the flat row-major
        # store does not need: `(rows, 1)` addresses exactly like `(rows,)`.
        if len(output_shape) == 2 and str(output_shape[1]) == "1":
            output_shape = (output_shape[0],)
        if len(output_shape) != 1:
            return None

        attrs = tensor_infos[source].attrs or {}
        app_shape = tuple(map(str, attrs.get("application_shape", ())))
        templates = attrs.get("access_templates", ())
        if (
            len(app_shape) != 2
            or app_shape[0] != "1"
            or tuple(attrs.get("layout_operations", ())) != ("tile",)
            or attrs.get("custom_tiling")
            or len(templates) != 1
            or not _is_flat_row_major_output(context, tensor_infos[target])
        ):
            return None

        rows, width = (str(value) for value in input_shape)

        if not width.isdecimal() or rows != str(output_shape[0]):
            return None

        width = int(width)

        # The elementwise chain feeding the reduce runs in place on the loaded
        # slab, so the row never leaves UB and the reduce sees the folded values.
        needs_ones = any(name == "DivOne" for name, _ in prefix_steps)
        steps = _ascendc_row_prefix_code(
            prefix_steps, "nt_row", "nt_one", f"nt_n * {width}"
        )
        prefix_code = "\n        ".join(steps) + "\n        " if steps else ""

        if width <= 0 or width % 8 or width > 8192:
            return None
        if truth and width not in (16, 32, 64):
            return None
        # A row wider than one 64-lane repeat must be repeat aligned.
        if width > 64 and width % 64:
            return None

        offsets = templates[0].get("offsets", ())
        if len(offsets) != 2:
            return None
        import sympy

        row, row_lane, column = sympy.symbols("outer_index value_0 value_1", integer=True)
        symbols = {str(symbol): symbol for symbol in (row, row_lane, column)}
        try:
            if any(
                sympy.simplify(sympy.sympify(str(offset), locals=symbols) - expected) != 0
                for offset, expected in zip(offsets, (row + row_lane, column))
            ):
                return None
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return None

        guard = dense_staging_memory_guard(context, (source,), (target,))

        if guard == "false":
            return None

        lanes = 64
        mask = width if width <= lanes else lanes
        per_row = 1 if width <= lanes else width // lanes
        src_stride = width // 8 if width <= lanes else 8
        fn = _VECTOR_REDUCE[reduce_op.opcode]
        value_only = per_row == 1
        # The folded scalar division only touches the compact one-value-per-row
        # write-back; a multi-repeat row would need the same scale per fragment.
        if scale is not None and not value_only:
            return None
        result_lanes = 1 if value_only or reduce_op.opcode == "reduce.sum" else 2
        result_per_row = per_row * result_lanes
        # Two input buffers and one 32-byte-aligned result buffer share UB.
        # The repeat count applies to all row fragments, not just row count.
        ub_budget = 176 * 1024
        bytes_per_row = (2 * width + result_per_row) * 4
        if needs_ones:
            # A reciprocal forms the numerator buffer, so it costs one more row.
            bytes_per_row += width * 4
        if truth:
            bytes_per_row += width * 8 + width // 8 + 3
        batch = min(248 if value_only else 128, 255 // per_row,
                    (ub_budget - 6 * 31) // bytes_per_row)
        if truth:
            batch = batch // (64 // width) * (64 // width)
        if batch < 1:
            return None
        result_bytes = ((batch * result_per_row * 4 + 31) // 32) * 32

        if reduce_op.opcode == "reduce.max":
            step = "nt_acc = ::_nt_reduce_max(nt_acc, nt_v);"
        elif reduce_op.opcode == "reduce.min":
            step = "nt_acc = ::_nt_reduce_min(nt_acc, nt_v);"
        else:
            step = "nt_acc = nt_acc + nt_v;"

        ones_setup = ""
        if needs_ones:
            ones_setup = (
                "\n    AscendC::TBuf<AscendC::TPosition::VECCALC> nt_one_buf;"
                f"\n    pipe.InitBuffer(nt_one_buf, {batch * width} * sizeof(float));"
                "\n    auto nt_one = nt_one_buf.Get<float>();"
            )

        gm_type = "uint8_t" if truth else "float"
        prepare_reduction = ""
        reduction_output = "nt_part"
        convert_output = ""
        if value_only:
            output_setup = f"""AscendC::TQue<AscendC::TPosition::VECOUT, 1> nt_output_queue;
    pipe.InitBuffer(nt_output_queue, 1, {(batch + 31) // 32 * 32 if truth else result_bytes});"""
            result_setup = f"auto nt_part = nt_output_queue.AllocTensor<{gm_type}>();"
            order = (", AscendC::ReduceOrder::ORDER_ONLY_VALUE"
                     if reduce_op.opcode != "reduce.sum" else "")
            scale_row = (
                f"        AscendC::Muls(nt_part, nt_part, {scale:.10g}f, nt_n);\n"
                if scale is not None
                else ""
            )
            add_row = (
                "        AscendC::Adds(nt_part, nt_part, "
                f"{addend if addend is not None else 0.0:.10g}f, nt_n);\n"
                if addend is not None and not truth
                else ""
            )
            root_row = (
                "        AscendC::Sqrt(nt_part, nt_part, nt_n);\n"
                if root and not truth
                else ""
            )
            store_rows = scale_row + add_row + root_row + f"""        nt_output_queue.EnQue(nt_part);
        nt_part = nt_output_queue.DeQue<{gm_type}>();
        AscendC::DataCopyPad(nt_go[nt_batch], nt_part,
                            AscendC::DataCopyExtParams{{1, (uint32_t)(nt_n * sizeof({gm_type})), 0, 0, 0}});
        nt_output_queue.FreeTensor(nt_part);"""
            if truth:
                tile_elements = batch * width
                output_setup += f"""
    AscendC::TBuf<AscendC::TPosition::VECCALC> nt_zeros, nt_ones, nt_mask, nt_stats, nt_half;
    pipe.InitBuffer(nt_zeros, {tile_elements * 4});
    pipe.InitBuffer(nt_ones, {tile_elements * 4});
    pipe.InitBuffer(nt_mask, {(tile_elements // 8 + 31) // 32 * 32});
    pipe.InitBuffer(nt_stats, {result_bytes});
    pipe.InitBuffer(nt_half, {(batch * 2 + 31) // 32 * 32});
    auto nt_zero = nt_zeros.Get<float>();
    auto nt_one = nt_ones.Get<float>();
    auto nt_bits = nt_mask.Get<uint8_t>();
    auto nt_reduced = nt_stats.Get<float>();
    auto nt_half_value = nt_half.Get<half>();
    AscendC::Duplicate(nt_zero, 0.0f, {tile_elements});
    AscendC::Duplicate(nt_one, 1.0f, {tile_elements});"""
                prepare_reduction = f"""const int32_t nt_compare = ((nt_n * {width} + 63) / 64) * 64;
        AscendC::Compares(nt_bits, nt_row, 0.0f, CMPMODE::EQ, nt_compare);
        AscendC::Select(nt_row, nt_bits, nt_zero, nt_one,
                        AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, nt_compare);"""
                reduction_output = "nt_reduced"
                convert_output = """AscendC::Cast(nt_half_value, nt_reduced, AscendC::RoundMode::CAST_NONE, nt_n);
        AscendC::Cast(nt_part, nt_half_value, AscendC::RoundMode::CAST_RINT, nt_n);"""
        else:
            output_setup = f"""AscendC::TBuf<AscendC::TPosition::VECCALC> nt_reduce_buf;
    pipe.InitBuffer(nt_reduce_buf, {result_bytes});"""
            result_setup = "auto nt_part = nt_reduce_buf.Get<float>();"
            order = ""
            store_rows = (
                "        for (int64_t nt_i = 0; nt_i < nt_n; ++nt_i) {\n"
                f"            float nt_acc = nt_part.GetValue(nt_i * {result_per_row});\n"
                f"            for (int32_t nt_k = 1; nt_k < {per_row}; ++nt_k) {{\n"
                f"                const float nt_v = nt_part.GetValue(nt_i * {result_per_row} + nt_k * {result_lanes});\n"
                f"                {step}\n"
                "            }\n"
                "            nt_go.SetValue(nt_batch + nt_i, nt_acc);\n"
                "        }"
            )

        context.scheduled_metadata["ascendc_vector_tile"] = 1
        # Reduction loads already mask padded lanes to the neutral element.
        # A tile wider than the full physical row therefore reduces the same data.

        return f"""const int64_t nt_block_total = (int64_t)GetBlockNum();
const int64_t nt_units = (({total}) + 31) / 32;
const int64_t nt_chunk = ((nt_units + nt_block_total - 1) / nt_block_total) * 32;
const int64_t nt_begin = (int64_t)GetBlockIdx() * nt_chunk;
const int64_t nt_end = nt_begin + nt_chunk < ({total}) ? nt_begin + nt_chunk : ({total});
if (({guard}) && ({total}) == ({rows}) && ({app_shape[1]}) >= {width}
    && ((uintptr_t){gm[source]} % 32ULL) == 0
    && ((uintptr_t){gm[target]} % 32ULL) == 0) {{
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> nt_qe_row;
    pipe.InitBuffer(nt_qe_row, 2, {batch * width} * sizeof(float));
    {output_setup}{ones_setup}
    AscendC::GlobalTensor<float> nt_gx;
    nt_gx.SetGlobalBuffer((__gm__ float*)({gm[source]}), ({total}) * {width});
    AscendC::GlobalTensor<{gm_type}> nt_go;
    nt_go.SetGlobalBuffer((__gm__ {gm_type}*)({gm[target]}), {total});
    if (nt_begin < nt_end) {{
        const int64_t nt_first = (nt_begin + {batch} <= nt_end) ? {batch} : (nt_end - nt_begin);
        auto nt_p = nt_qe_row.AllocTensor<float>();
        AscendC::DataCopy(nt_p, nt_gx[nt_begin * {width}], nt_first * {width});
        nt_qe_row.EnQue(nt_p);
    }}
    int64_t nt_next = nt_begin + {batch};
    for (int64_t nt_row_index = nt_begin; nt_row_index < nt_end; nt_row_index += {batch}) {{
        const int64_t nt_batch = nt_row_index;
        const int64_t nt_n = (nt_row_index + {batch} <= nt_end) ? {batch} : (nt_end - nt_row_index);
        auto nt_row = nt_qe_row.DeQue<float>();
        if (nt_next < nt_end) {{
            const int64_t nt_follow = (nt_next + {batch} <= nt_end) ? {batch} : (nt_end - nt_next);
            auto nt_p = nt_qe_row.AllocTensor<float>();
            AscendC::DataCopy(nt_p, nt_gx[nt_next * {width}], nt_follow * {width});
            nt_qe_row.EnQue(nt_p);
        }}
        nt_next += {batch};
        {result_setup}
        {prepare_reduction}
        {prefix_code}AscendC::{fn}({reduction_output}, nt_row, {mask}, (int32_t)(nt_n * {per_row}), 1, 1, {src_stride}{order});
        {convert_output}
        nt_qe_row.FreeTensor(nt_row);
{store_rows}
    }}
}} else {{
SCALAR_BODY_PLACEHOLDER
}}"""


    @staticmethod
    def _row_dual_reduce_plan(context, gm, total):
        """Render two row reductions over one slab, combined elementwise.

        ``range`` is ``max(x) - min(x)``: both statistics come from the same
        slab and the combination is one vector op over the compacted results,
        so the pair costs one load and two reduce instructions per slab.  The
        single-reduction plan declines a second reduce, and the scalar fallback
        walks the row one element at a time (113 us against 20 us).
        """
        program = context.kernel.ssa

        if program is None or len(program.blocks) != 1:
            return None

        operations = program.blocks[0].operations
        if any(op.regions for op in operations):
            return None
        if len(context.outputs) != 1:
            return None

        body_ops = [
            op for op in operations
            if op.opcode not in {
                "arith.constant", "dtype.constant", "tensor.view", "tensor.reshape"
            }
        ]
        if len(body_ops) != 4:
            return None

        first, second, combine, store = body_ops

        if first.opcode not in _VECTOR_REDUCE or second.opcode not in _VECTOR_REDUCE:
            return None
        if first.opcode == second.opcode:
            # The same reduction twice is the variance shape, which has its own
            # plan; this one only adds value when the two differ.
            return None
        if combine.opcode not in {"arith.sub", "arith.add", "arith.mul", "arith.div"}:
            return None
        if store.opcode != "mem.store" or operations[-1] is not store:
            return None

        def names(op):
            return [str(value) for value in op.operands]

        def result(op):
            return str(op.results[0].name)

        if len(first.operands) != 1 or names(first) != names(second):
            return None

        source = names(first)[0]

        if source not in gm:
            return None
        if str(first.attrs.get("axis")) != "1" or str(second.attrs.get("axis")) != "1":
            return None
        if sorted(names(combine)) != sorted([result(first), result(second)]):
            return None

        target = str(store.operands[1])

        if str(store.operands[0]) != result(combine):
            return None
        if target != store.attrs.get("target") or target not in gm or target == source:
            return None

        tensor_infos = dict(context.tensors)
        if _normalize_dtype(tensor_infos[target].dtype) != "float32":
            return None
        if _normalize_dtype(tensor_infos[source].dtype) != "float32":
            return None

        input_shape = tensor_infos[source].source_shape or tensor_infos[source].shape
        output_shape = tensor_infos[target].source_shape or tensor_infos[target].shape

        if len(input_shape) != 2:
            return None
        if len(output_shape) == 2 and str(output_shape[1]) == "1":
            output_shape = (output_shape[0],)
        if len(output_shape) != 1:
            return None
        if not _is_flat_row_major_output(context, tensor_infos[target]):
            return None

        attrs = tensor_infos[source].attrs or {}
        app_shape = tuple(map(str, attrs.get("application_shape", ())))
        templates = attrs.get("access_templates", ())

        if (
            len(app_shape) != 2
            or app_shape[0] != "1"
            or tuple(attrs.get("layout_operations", ())) != ("tile",)
            or attrs.get("custom_tiling")
            or len(templates) != 1
        ):
            return None

        rows, width = (str(value) for value in input_shape)

        if not width.isdecimal() or rows != str(output_shape[0]):
            return None

        width = int(width)

        # The reduce mask is one 64-lane repeat: a wider row would need the
        # fragments folded by hand, which the value-only write-back does not do.
        if width <= 0 or width % 8 or width > 64:
            return None

        offsets = templates[0].get("offsets", ())
        if len(offsets) != 2:
            return None

        import sympy

        row, row_lane, column = sympy.symbols("outer_index value_0 value_1", integer=True)
        symbols = {str(symbol): symbol for symbol in (row, row_lane, column)}
        try:
            if any(
                sympy.simplify(sympy.sympify(str(offset), locals=symbols) - expected) != 0
                for offset, expected in zip(offsets, (row + row_lane, column))
            ):
                return None
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return None

        guard = dense_staging_memory_guard(context, (source,), (target,))
        if guard == "false":
            return None

        src_stride = width // 8
        ub_budget = 176 * 1024
        bytes_per_row = 2 * width * 4 + 8
        batch = min(248, (ub_budget - 6 * 31) // bytes_per_row)
        if batch < 1:
            return None

        result_bytes = ((batch * 4 + 31) // 32) * 32
        left = _VECTOR_REDUCE[first.opcode]
        right = _VECTOR_REDUCE[second.opcode]
        combine_fn = {
            "arith.sub": "Sub", "arith.add": "Add",
            "arith.mul": "Mul", "arith.div": "Div",
        }[combine.opcode]
        # ``max``/``min`` write a (value, index) pair unless asked otherwise.
        left_order = (
            ", AscendC::ReduceOrder::ORDER_ONLY_VALUE"
            if first.opcode != "reduce.sum"
            else ""
        )
        right_order = (
            ", AscendC::ReduceOrder::ORDER_ONLY_VALUE"
            if second.opcode != "reduce.sum"
            else ""
        )

        context.scheduled_metadata["ascendc_vector_tile"] = 1

        return f"""const int64_t nt_block_total = (int64_t)GetBlockNum();
const int64_t nt_units = (({total}) + 31) / 32;
const int64_t nt_chunk = ((nt_units + nt_block_total - 1) / nt_block_total) * 32;
const int64_t nt_begin = (int64_t)GetBlockIdx() * nt_chunk;
const int64_t nt_end = nt_begin + nt_chunk < ({total}) ? nt_begin + nt_chunk : ({total});
if (({guard}) && ({total}) == ({rows}) && ({app_shape[1]}) >= {width}
    && ((uintptr_t){gm[source]} % 32ULL) == 0
    && ((uintptr_t){gm[target]} % 32ULL) == 0) {{
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> nt_qe_row;
    pipe.InitBuffer(nt_qe_row, 2, {batch * width} * sizeof(float));
    AscendC::TBuf<AscendC::TPosition::VECCALC> nt_left_buf, nt_right_buf;
    pipe.InitBuffer(nt_left_buf, {result_bytes});
    pipe.InitBuffer(nt_right_buf, {result_bytes});
    AscendC::GlobalTensor<float> nt_gx, nt_go;
    nt_gx.SetGlobalBuffer((__gm__ float*)({gm[source]}), ({total}) * {width});
    nt_go.SetGlobalBuffer((__gm__ float*)({gm[target]}), {total});
    if (nt_begin < nt_end) {{
        const int64_t nt_first = (nt_begin + {batch} <= nt_end) ? {batch} : (nt_end - nt_begin);
        auto nt_p = nt_qe_row.AllocTensor<float>();
        AscendC::DataCopy(nt_p, nt_gx[nt_begin * {width}], nt_first * {width});
        nt_qe_row.EnQue(nt_p);
    }}
    int64_t nt_next = nt_begin + {batch};
    for (int64_t nt_row_index = nt_begin; nt_row_index < nt_end; nt_row_index += {batch}) {{
        const int64_t nt_batch = nt_row_index;
        const int64_t nt_n = (nt_row_index + {batch} <= nt_end) ? {batch} : (nt_end - nt_row_index);
        auto nt_row = nt_qe_row.DeQue<float>();
        if (nt_next < nt_end) {{
            const int64_t nt_follow = (nt_next + {batch} <= nt_end) ? {batch} : (nt_end - nt_next);
            auto nt_p = nt_qe_row.AllocTensor<float>();
            AscendC::DataCopy(nt_p, nt_gx[nt_next * {width}], nt_follow * {width});
            nt_qe_row.EnQue(nt_p);
        }}
        nt_next += {batch};
        auto nt_left = nt_left_buf.Get<float>();
        auto nt_right = nt_right_buf.Get<float>();
        AscendC::{left}(nt_left, nt_row, {width}, (int32_t)nt_n, 1, 1, {src_stride}{left_order});
        AscendC::{right}(nt_right, nt_row, {width}, (int32_t)nt_n, 1, 1, {src_stride}{right_order});
        nt_qe_row.FreeTensor(nt_row);
        AscendC::{combine_fn}(nt_left, nt_left, nt_right, (uint64_t)nt_n);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(nt_go[nt_batch], nt_left,
            AscendC::DataCopyExtParams{{1, (uint32_t)(nt_n * sizeof(float)), 0, 0, 0}});
    }}
}} else {{
SCALAR_BODY_PLACEHOLDER
}}"""

    @staticmethod
    def _row_variance_plan(context, gm, total):
        """Render ``var``/``std`` over a row slab.

        ``E[x*x] - mean*mean`` needs two row reductions over the same slab, so
        the single-reduction plan declines it.  Both statistics come from one
        load: the second pass squares the slab in place.
        """
        program = context.kernel.ssa

        if program is None or len(program.blocks) != 1:
            return None

        operations = program.blocks[0].operations
        if any(op.regions for op in operations):
            return None
        if len(context.outputs) not in (1, 2):
            return None

        body_ops = [
            op for op in operations if op.opcode not in {"arith.constant", "dtype.constant"}
        ]
        opcodes = [op.opcode for op in body_ops]
        fingerprint = [
            "reduce.sum", "arith.div", "arith.mul", "reduce.sum",
            "arith.div", "arith.mul", "arith.sub",
        ]
        # `std`/`variance` centre the slab first and reduce the squares.  That
        # is the same quantity written differently: sum((x-m)^2) expands to
        # sum(x^2) - d*m^2, so both spellings share one code path.
        centered_fingerprint = [
            "reduce.sum", "arith.div", "tensor.view", "arith.sub",
            "arith.mul", "reduce.sum", "arith.div",
        ]
        if opcodes[: len(fingerprint)] == fingerprint:
            span = len(fingerprint)
            is_centered = False
        elif opcodes[: len(centered_fingerprint)] == centered_fingerprint:
            span = len(centered_fingerprint)
            is_centered = True
        else:
            return None

        root = False
        tail = opcodes[span:]
        if tail[:1] == ["math.sqrt"]:
            root = True
            tail = tail[1:]
        if tail not in (["mem.store"], ["mem.store", "mem.store"]):
            return None

        def names(op):
            return [str(value) for value in op.operands]

        def result(op):
            return str(op.results[0].name)

        store = body_ops[-2] if len(context.outputs) == 2 else body_ops[-1]
        if is_centered:
            sum1, div1, mean_view, centered, square, sum2, div2 = body_ops[:7]
            mean_sq = difference = None
            source = str(sum1.operands[0]) if len(sum1.operands) == 1 else None
            if source is None or source not in gm:
                return None
            if names(sum1)[0] != source or sum1.attrs.get("axis") != 1:
                return None
            if str(mean_view.operands[0]) != result(div1):
                return None
            if names(centered) != [source, result(mean_view)]:
                return None
            if names(square) != [result(centered), result(centered)]:
                return None
            if str(sum2.operands[0]) != result(square) or sum2.attrs.get("axis") != 1:
                return None
            if names(div1)[0] != result(sum1) or names(div2)[0] != result(sum2):
                return None
            if names(div1)[1] != names(div2)[1]:
                return None
            if root:
                if str(body_ops[span].operands[0]) != result(div2):
                    return None
                stored = result(body_ops[span])
            else:
                stored = result(div2)
        else:
            sum1, div1, square, sum2, div2, mean_sq, difference = body_ops[:7]
            source = str(sum1.operands[0]) if len(sum1.operands) == 1 else None
            if source is None or source not in gm:
                return None
            if names(sum1)[0] != source or sum1.attrs.get("axis") != 1:
                return None
            if str(sum2.operands[0]) != result(square) or sum2.attrs.get("axis") != 1:
                return None
            if names(square) != [source, source]:
                return None
            if names(div1)[0] != result(sum1) or names(div2)[0] != result(sum2):
                return None
            if names(div1)[1] != names(div2)[1]:
                return None
            if names(mean_sq) != [result(div1), result(div1)]:
                return None
            if names(difference) != [result(div2), result(mean_sq)]:
                return None
            if root:
                if str(body_ops[span].operands[0]) != result(difference):
                    return None
                stored = result(body_ops[span])
            else:
                stored = result(difference)
        target = str(store.operands[1])
        if str(store.operands[0]) != stored or store.attrs.get("target") != target:
            return None
        if target not in gm or target == source:
            return None

        # ``var_mean`` writes the mean it already formed, so the second store
        # costs one extra DMA out of the same slab pass.
        mean_target = None
        if len(context.outputs) == 2:
            mean_store = body_ops[-1]
            if str(mean_store.operands[0]) != result(div1):
                return None
            mean_target = str(mean_store.operands[1])
            if mean_target not in gm or mean_target in (source, target):
                return None

        tensor_infos = dict(context.tensors)
        source_info = tensor_infos[source]
        target_info = tensor_infos[target]
        if _normalize_dtype(source_info.dtype) != "float32":
            return None
        if _normalize_dtype(target_info.dtype) != "float32":
            return None
        if mean_target is not None:
            mean_info = tensor_infos[mean_target]
            if _normalize_dtype(mean_info.dtype) != "float32":
                return None
            mean_shape = mean_info.source_shape or mean_info.shape
            if len(mean_shape) != 1:
                return None

        input_shape = source_info.source_shape or source_info.shape
        output_shape = target_info.source_shape or target_info.shape
        if len(input_shape) != 2 or len(output_shape) != 1:
            return None
        rows, width = (str(value) for value in input_shape)
        if not width.isdecimal() or rows != str(output_shape[0]):
            return None
        width = int(width)
        if width <= 0 or width % 8 or width > 64:
            return None

        attrs = source_info.attrs or {}
        app_shape = tuple(map(str, attrs.get("application_shape", ())))
        if len(app_shape) != 2 or app_shape[0] != "1" or app_shape[1] != str(width):
            return None
        if tuple(attrs.get("layout_operations", ())) != ("tile",):
            return None

        divisor = (tensor_infos.get(names(div1)[1]))
        raw = (getattr(divisor, "attrs", None) or {}).get("constexpr_value")
        try:
            scale = 1.0 / float(raw)
        except (TypeError, ValueError):
            return None

        guard = dense_staging_memory_guard(context, (source,), (target,))
        if guard == "false":
            return None

        stride = width // 8
        ub_budget = 176 * 1024
        # Two slab buffers and two statistic buffers share UB.
        batch = min(248, (ub_budget - 6 * 31) // (2 * width * 4 + 2 * 4))
        if batch < 1:
            return None
        stat_units = ((batch + 31) // 32) * 32
        context.scheduled_metadata["ascendc_vector_tile"] = 1
        mean_decl = ""
        mean_body = ""
        if mean_target is not None:
            mean_decl = (
                "    AscendC::TQue<AscendC::TPosition::VECOUT, 2> nt_qm;\n"
                f"    pipe.InitBuffer(nt_qm, 2, {stat_units} * sizeof(float));\n"
                "    AscendC::GlobalTensor<float> nt_gmean;\n"
                f"    nt_gmean.SetGlobalBuffer((__gm__ float*)({gm[mean_target]}), {total});\n"
            )
            mean_body = (
                "        auto nt_m = nt_qm.AllocTensor<float>();\n"
                "        AscendC::Muls(nt_m, nt_y, 1.0f, nt_count);\n"
                "        nt_qm.EnQue(nt_m);\n"
                "        nt_m = nt_qm.DeQue<float>();\n"
                "        AscendC::DataCopyPad(nt_gmean[nt_row], nt_m,\n"
                "            AscendC::DataCopyExtParams{1, (uint32_t)(nt_count * sizeof(float)), 0, 0, 0});\n"
                "        nt_qm.FreeTensor(nt_m);\n"
            )
        root_code = (
            "        AscendC::Sqrt(nt_y, nt_y, nt_count);\n" if root else ""
        )

        return f"""const int64_t nt_block_total = (int64_t)GetBlockNum();
const int64_t nt_units = (({total}) + 31) / 32;
const int64_t nt_chunk = ((nt_units + nt_block_total - 1) / nt_block_total) * 32;
const int64_t nt_begin = (int64_t)GetBlockIdx() * nt_chunk;
const int64_t nt_end = nt_begin + nt_chunk < ({total}) ? nt_begin + nt_chunk : ({total});
if (({guard}) && ({total}) == ({rows}) && ({app_shape[1]}) == {width}
    && ((uintptr_t){gm[source]} % 32ULL) == 0
    && ((uintptr_t){gm[target]} % 32ULL) == 0) {{
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 2> nt_qx;
    AscendC::TQue<AscendC::TPosition::VECOUT, 2> nt_qy;
    AscendC::TBuf<AscendC::TPosition::VECCALC> nt_sq, nt_s2;
    pipe.InitBuffer(nt_qx, 2, {batch * width} * sizeof(float));
    pipe.InitBuffer(nt_qy, 2, {stat_units} * sizeof(float));
    pipe.InitBuffer(nt_sq, {batch * width} * sizeof(float));
    pipe.InitBuffer(nt_s2, {stat_units} * sizeof(float));
    AscendC::GlobalTensor<float> nt_gx, nt_go;
    nt_gx.SetGlobalBuffer((__gm__ float*)({gm[source]}), ({total}) * {width});
    nt_go.SetGlobalBuffer((__gm__ float*)({gm[target]}), {total});
{mean_decl}
    auto nt_square = nt_sq.Get<float>();
    auto nt_sum2 = nt_s2.Get<float>();
    for (int64_t nt_row = nt_begin; nt_row < nt_end; nt_row += {batch}) {{
        const int64_t nt_count = (nt_row + {batch} <= nt_end) ? {batch} : (nt_end - nt_row);
        auto nt_x = nt_qx.AllocTensor<float>();
        AscendC::DataCopy(nt_x, nt_gx[nt_row * {width}], nt_count * {width});
        nt_qx.EnQue(nt_x);
        nt_x = nt_qx.DeQue<float>();
        // The write-back buffer rides the output queue: EnQue/DeQue is what
        // orders the V pass against the MTE3 copy, a bare barrier does not.
        auto nt_y = nt_qy.AllocTensor<float>();
        AscendC::Mul(nt_square, nt_x, nt_x, nt_count * {width});
        AscendC::WholeReduceSum(nt_y, nt_x, {width}, (int32_t)nt_count, 1, 1, {stride});
        AscendC::WholeReduceSum(nt_sum2, nt_square, {width}, (int32_t)nt_count, 1, 1, {stride});
        nt_qx.FreeTensor(nt_x);
        AscendC::Muls(nt_y, nt_y, {scale:.10g}f, nt_count);
        AscendC::Muls(nt_sum2, nt_sum2, {scale:.10g}f, nt_count);
{mean_body}        AscendC::Mul(nt_y, nt_y, nt_y, nt_count);
        AscendC::Sub(nt_y, nt_sum2, nt_y, nt_count);
{root_code}        nt_qy.EnQue(nt_y);
        nt_y = nt_qy.DeQue<float>();
        AscendC::DataCopyPad(nt_go[nt_row], nt_y,
            AscendC::DataCopyExtParams{{1, (uint32_t)(nt_count * sizeof(float)), 0, 0, 0}});
        nt_qy.FreeTensor(nt_y);
    }}
}} else {{
SCALAR_BODY_PLACEHOLDER
}}"""

    @staticmethod
    def _row_normalize_plan(context, gm, total):
        """Lower ``(x - mean) * rsqrt(var + eps)`` over whole rows.

        ``group_norm``/``instance_norm`` reduce each row to a mean and a
        variance and then normalise the same row.  Both statistics come from
        one slab load, and the per-row scalars are read back out of UB one at
        a time: 910B has no single instruction that splats one lane across a
        whole repeat, but ``LocalTensor::operator[]`` yields a sub-view, so a
        row-local ``Adds``/``Muls`` pair does the job.
        """
        program = context.kernel.ssa
        if program is None or len(program.blocks) != 1:
            return None

        operations = program.blocks[0].operations
        if any(op.regions for op in operations):
            return None
        if len(context.outputs) != 1:
            return None

        body_ops = [
            op for op in operations
            if op.opcode not in {"arith.constant", "dtype.constant", "tensor.view"}
        ]
        opcodes = [op.opcode for op in body_ops]
        fingerprint = [
            "reduce.sum", "arith.div", "arith.mul", "reduce.sum", "arith.div",
            "arith.mul", "arith.sub", "arith.sub", "arith.add", "math.rsqrt",
            "arith.mul", "mem.store",
        ]
        if opcodes != fingerprint:
            return None

        def names(op):
            return [str(value) for value in op.operands]

        def result(op):
            return str(op.results[0].name)

        # ``mean[:, None]`` and ``var[:, None]`` reach the arithmetic through
        # ``tensor.view``, so an operand may name a reshaped alias.
        views = {
            str(op.results[0].name): str(op.operands[0])
            for op in operations
            if op.opcode in {"tensor.view", "tensor.reshape"} and op.results
        }

        def resolve(name):
            seen = set()
            while name in views and name not in seen:
                seen.add(name)
                name = views[name]
            return name

        (sum1, div1, square, sum2, div2, mean_sq, difference,
         centered, shifted, root, product, store) = body_ops

        source = names(sum1)[0] if len(sum1.operands) == 1 else None
        if source is None or source not in gm or sum1.attrs.get("axis") != 2:
            return None
        if names(square) != [source, source]:
            return None
        if str(sum2.operands[0]) != result(square) or sum2.attrs.get("axis") != 2:
            return None
        if names(div1)[0] != result(sum1) or names(div2)[0] != result(sum2):
            return None
        if names(div1)[1] != names(div2)[1]:
            return None
        if names(mean_sq) != [result(div1), result(div1)]:
            return None
        if names(difference) != [result(div2), result(mean_sq)]:
            return None
        center_names = names(centered)
        if len(center_names) != 2 or center_names[0] != source:
            return None
        if resolve(center_names[1]) != result(div1):
            return None
        add_names = names(shifted)
        if len(add_names) != 2:
            return None
        if resolve(add_names[0]) == result(difference):
            epsilon_name = add_names[1]
        elif resolve(add_names[1]) == result(difference):
            epsilon_name = add_names[0]
        else:
            return None
        if str(root.operands[0]) != result(shifted):
            return None
        if names(product) != [result(centered), result(root)]:
            return None

        target = str(store.operands[1])
        if str(store.operands[0]) != result(product):
            return None
        if store.attrs.get("target") != target or target not in gm or target == source:
            return None

        literal = {
            str(op.results[0].name): op.attrs.get("value")
            for op in operations
            if op.opcode in {"arith.constant", "dtype.constant"} and op.results
        }
        # ``dim`` is usually a scalar kernel argument rather than a folded
        # constant, so the reciprocal becomes a runtime expression.
        divisor_name = names(div1)[1]
        if divisor_name in literal:
            try:
                scale = f"{1.0 / float(literal[divisor_name]):.10g}f"
            except (TypeError, ValueError, ZeroDivisionError):
                return None
        elif divisor_name.isidentifier():
            scale = f"(1.0f / (float)({divisor_name}))"
        else:
            return None
        try:
            epsilon = float(literal[epsilon_name])
        except (KeyError, TypeError, ValueError):
            return None

        tensor_infos = dict(context.tensors)
        source_info = tensor_infos[source]
        target_info = tensor_infos[target]
        if _normalize_dtype(source_info.dtype) != "float32":
            return None
        if _normalize_dtype(target_info.dtype) != "float32":
            return None

        input_shape = source_info.source_shape or source_info.shape
        output_shape = target_info.source_shape or target_info.shape
        if len(input_shape) != 3 or len(output_shape) != 3:
            return None
        if tuple(map(str, input_shape)) != tuple(map(str, output_shape)):
            return None
        width = str(input_shape[2])
        if not width.isdecimal() or int(width) != 64:
            return None
        width = 64

        attrs = source_info.attrs or {}
        app_shape = tuple(map(str, attrs.get("application_shape", ())))
        if app_shape != ("1", "1", str(width)):
            return None
        if tuple(attrs.get("layout_operations", ())) != ("tile",):
            return None
        leading = (str(input_shape[0]), str(input_shape[1]))
        if not all(value.isdecimal() for value in leading):
            return None
        rows = str(int(leading[0]) * int(leading[1]))

        guard = dense_staging_memory_guard(context, (source,), (target,))
        if guard == "false":
            return None

        stride = width // 8
        ub_budget = 176 * 1024
        # Three slabs (input, squares, output) plus four scalar vectors.
        batch = min(248, (ub_budget - 12 * 31) // (3 * width * 4 + 4 * 4))
        if batch < 1:
            return None
        context.scheduled_metadata["ascendc_vector_tile"] = 1

        return f"""const int64_t nt_block_total = (int64_t)GetBlockNum();
const int64_t nt_rows = ({total}) / {width};
const int64_t nt_units = (nt_rows + 31) / 32;
const int64_t nt_chunk = ((nt_units + nt_block_total - 1) / nt_block_total) * 32;
const int64_t nt_begin = (int64_t)GetBlockIdx() * nt_chunk;
const int64_t nt_end = nt_begin + nt_chunk < nt_rows ? nt_begin + nt_chunk : nt_rows;
if (({guard}) && ({total}) % {width} == 0 && nt_rows == ({rows}) && ({app_shape[2]}) == {width}
    && ((uintptr_t){gm[source]} % 32ULL) == 0
    && ((uintptr_t){gm[target]} % 32ULL) == 0) {{
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> nt_qx;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> nt_qo;
    AscendC::TBuf<AscendC::TPosition::VECCALC> nt_sq, nt_s1, nt_s2, nt_one;
    pipe.InitBuffer(nt_qx, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(nt_qo, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(nt_sq, {batch * width} * sizeof(float));
    pipe.InitBuffer(nt_s1, {batch} * sizeof(float));
    pipe.InitBuffer(nt_s2, {batch} * sizeof(float));
    pipe.InitBuffer(nt_one, {batch} * sizeof(float));
    AscendC::GlobalTensor<float> nt_gx, nt_go;
    nt_gx.SetGlobalBuffer((__gm__ float*)({gm[source]}), nt_rows * {width});
    nt_go.SetGlobalBuffer((__gm__ float*)({gm[target]}), nt_rows * {width});
    auto nt_square = nt_sq.Get<float>();
    auto nt_mean = nt_s1.Get<float>();
    auto nt_var = nt_s2.Get<float>();
    auto nt_ones = nt_one.Get<float>();
    AscendC::Duplicate(nt_ones, 1.0f, {batch});
    for (int64_t nt_row = nt_begin; nt_row < nt_end; nt_row += {batch}) {{
        const int64_t nt_count = (nt_row + {batch} <= nt_end) ? {batch} : (nt_end - nt_row);
        auto nt_x = nt_qx.AllocTensor<float>();
        AscendC::DataCopy(nt_x, nt_gx[nt_row * {width}], nt_count * {width});
        nt_qx.EnQue(nt_x);
        nt_x = nt_qx.DeQue<float>();
        AscendC::Mul(nt_square, nt_x, nt_x, nt_count * {width});
        AscendC::WholeReduceSum(nt_mean, nt_x, {width}, (int32_t)nt_count, 1, 1, {stride});
        AscendC::WholeReduceSum(nt_var, nt_square, {width}, (int32_t)nt_count, 1, 1, {stride});
        AscendC::Muls(nt_mean, nt_mean, {scale}, nt_count);
        AscendC::Muls(nt_var, nt_var, {scale}, nt_count);
        AscendC::Mul(nt_square, nt_mean, nt_mean, nt_count);
        AscendC::Sub(nt_var, nt_var, nt_square, nt_count);
        AscendC::Adds(nt_var, nt_var, {epsilon:.10g}f, nt_count);
        AscendC::Sqrt(nt_square, nt_var, nt_count);
        AscendC::Div(nt_var, nt_ones, nt_square, nt_count);
        // The statistics were just written by the vector pipe; the scalar
        // read-out below has to wait for them.
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        auto nt_y = nt_qo.AllocTensor<float>();
        for (int64_t nt_i = 0; nt_i < nt_count; ++nt_i) {{
            const float nt_m = nt_mean.GetValue((int32_t)nt_i);
            const float nt_s = nt_var.GetValue((int32_t)nt_i);
            AscendC::Adds(nt_y[nt_i * {width}], nt_x[nt_i * {width}], -nt_m, {width});
            AscendC::Muls(nt_y[nt_i * {width}], nt_y[nt_i * {width}], nt_s, {width});
        }}
        nt_qx.FreeTensor(nt_x);
        nt_qo.EnQue(nt_y);
        nt_y = nt_qo.DeQue<float>();
        AscendC::DataCopyPad(nt_go[nt_row * {width}], nt_y,
            AscendC::DataCopyExtParams{{1, (uint32_t)(nt_count * {width} * sizeof(float)), 0, 0, 0}});
        nt_qo.FreeTensor(nt_y);
    }}
}} else {{
SCALAR_BODY_PLACEHOLDER
}}"""

    @staticmethod
    def _row_affine_norm_plan(context, gm, total):
        """Lower ``(x - mean) * rsqrt(var + eps) * w + b`` over whole rows.

        ``layer_norm`` keeps its statistics per row but applies a per-column
        weight and bias, so the affine tail is a plain elementwise op over the
        full slab.  Only the two scalars vary per row, and those are read back
        from UB one row at a time.
        """
        program = context.kernel.ssa
        if program is None or len(program.blocks) != 1:
            return None

        operations = program.blocks[0].operations
        if any(op.regions for op in operations):
            return None
        if len(context.outputs) != 1:
            return None

        transparent = {
            "arith.constant", "dtype.constant",
            "tensor.view", "tensor.reshape", "tensor.cast",
        }
        body_ops = [op for op in operations if op.opcode not in transparent]
        opcodes = [op.opcode for op in body_ops]
        fingerprint = [
            "reduce.sum", "arith.div", "arith.sub", "arith.mul",
            "reduce.sum", "arith.div", "arith.add", "math.rsqrt",
            "arith.mul", "arith.mul", "arith.add", "mem.store",
        ]
        if opcodes != fingerprint:
            return None

        def names(op):
            return [str(value) for value in op.operands]

        def result(op):
            return str(op.results[0].name)

        # View/cast nodes are shape- and type-only, so every operand reference
        # is resolved through them before it is compared.
        aliases = {
            str(op.results[0].name): str(op.operands[0])
            for op in operations
            if op.opcode in {"tensor.view", "tensor.reshape", "tensor.cast"} and op.results
        }

        def resolve(name):
            seen = set()
            while name in aliases and name not in seen:
                seen.add(name)
                name = aliases[name]
            return name

        (sum1, div1, centered, square, sum2, div2,
         shifted, root, product, scaled, biased, store) = body_ops

        source = resolve(names(sum1)[0]) if len(sum1.operands) == 1 else None
        if source is None or source not in gm or sum1.attrs.get("axis") != 1:
            return None
        if names(square) != [result(centered), result(centered)]:
            return None
        if names(centered)[0] != names(sum1)[0]:
            return None
        if resolve(names(centered)[1]) != result(div1):
            return None
        if str(sum2.operands[0]) != result(square) or sum2.attrs.get("axis") != 1:
            return None
        if names(div1)[0] != result(sum1) or names(div2)[0] != result(sum2):
            return None
        if names(div1)[1] != names(div2)[1]:
            return None

        shift_names = names(shifted)
        if len(shift_names) != 2:
            return None
        if resolve(shift_names[0]) == result(div2):
            epsilon_name = shift_names[1]
        elif resolve(shift_names[1]) == result(div2):
            epsilon_name = shift_names[0]
        else:
            return None
        if str(root.operands[0]) != result(shifted):
            return None

        product_names = names(product)
        if result(centered) in product_names and result(root) in product_names:
            pass
        else:
            return None

        scale_names = names(scaled)
        weight = None
        for candidate in scale_names:
            if resolve(candidate) in gm and resolve(candidate) != source:
                weight = resolve(candidate)
        if weight is None or result(product) not in scale_names:
            return None

        bias_names = names(biased)
        bias = None
        for candidate in bias_names:
            if resolve(candidate) in gm and resolve(candidate) not in (source, weight):
                bias = resolve(candidate)
        if bias is None or result(scaled) not in bias_names:
            return None

        target = str(store.operands[1])
        if str(store.operands[0]) != result(biased):
            return None
        if store.attrs.get("target") != target or target not in gm:
            return None
        if target in (source, weight, bias):
            return None

        literal = {
            str(op.results[0].name): op.attrs.get("value")
            for op in operations
            if op.opcode in {"arith.constant", "dtype.constant"} and op.results
        }
        tensor_infos = dict(context.tensors)

        divisor_name = names(div1)[1]
        if divisor_name in literal:
            try:
                scale = f"{1.0 / float(literal[divisor_name]):.10g}f"
            except (TypeError, ValueError, ZeroDivisionError):
                return None
        else:
            divisor = tensor_infos.get(divisor_name)
            raw = (getattr(divisor, "attrs", None) or {}).get("constexpr_value")
            if raw is not None:
                try:
                    scale = f"{1.0 / float(raw):.10g}f"
                except (TypeError, ValueError, ZeroDivisionError):
                    return None
            elif divisor_name.isidentifier():
                scale = f"(1.0f / (float)({divisor_name}))"
            else:
                return None
        try:
            epsilon = float(literal[epsilon_name])
        except (KeyError, TypeError, ValueError):
            return None

        source_info = tensor_infos[source]
        target_info = tensor_infos[target]
        weight_info = tensor_infos[weight]
        bias_info = tensor_infos[bias]
        for info in (source_info, target_info, weight_info, bias_info):
            if _normalize_dtype(info.dtype) != "float32":
                return None

        input_shape = source_info.source_shape or source_info.shape
        output_shape = target_info.source_shape or target_info.shape
        if len(input_shape) != 2 or len(output_shape) != 2:
            return None

        attrs = source_info.attrs or {}
        app_shape = tuple(map(str, attrs.get("application_shape", ())))

        # The row extent is a runtime size parameter for kernels that take the
        # hidden width as a scalar, and it only ever reaches the emitted text,
        # so it can stay symbolic.  The width cannot: it is the reduce mask and
        # the stride of every row in the slab.
        if len(app_shape) != 2 or not app_shape[1].isdecimal():
            return None
        width = int(app_shape[1])
        rows = str(input_shape[0])
        if width <= 0 or width % 8 or width > 64:
            return None
        for extent in (str(input_shape[1]), str(output_shape[1])):
            if extent.isdecimal() and int(extent) != width:
                return None

        if len(weight_info.source_shape or weight_info.shape) != 1:
            return None
        if len(bias_info.source_shape or bias_info.shape) != 1:
            return None

        if app_shape != ("1", str(width)):
            return None
        if tuple(attrs.get("layout_operations", ())) != ("tile",):
            return None

        guard = dense_staging_memory_guard(context, (source,), (target,))
        if guard == "false":
            return None

        stride = width // 8
        ub_budget = 176 * 1024
        batch = min(248, (ub_budget - 16 * 31) // (3 * width * 4 + 4 * 4))
        if batch < 1:
            return None
        context.scheduled_metadata["ascendc_vector_tile"] = 1

        return f"""const int64_t nt_block_total = (int64_t)GetBlockNum();
const int64_t nt_rows = ({total}) / {width};
const int64_t nt_units = (({rows}) + 31) / 32;
const int64_t nt_chunk = ((nt_units + nt_block_total - 1) / nt_block_total) * 32;
const int64_t nt_begin = (int64_t)GetBlockIdx() * nt_chunk;
const int64_t nt_end = nt_begin + nt_chunk < ({rows}) ? nt_begin + nt_chunk : ({rows});
if (({guard}) && ({total}) % {width} == 0 && nt_rows == ({rows}) && ({app_shape[1]}) == {width}
    && ((uintptr_t){gm[source]} % 32ULL) == 0
    && ((uintptr_t){gm[target]} % 32ULL) == 0
    && ((uintptr_t){gm[weight]} % 32ULL) == 0
    && ((uintptr_t){gm[bias]} % 32ULL) == 0) {{
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> nt_qx;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> nt_qy;
    AscendC::TBuf<AscendC::TPosition::VECCALC> nt_sq, nt_s1, nt_s2, nt_one, nt_w, nt_b;
    pipe.InitBuffer(nt_qx, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(nt_qy, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(nt_sq, {batch * width} * sizeof(float));
    pipe.InitBuffer(nt_s1, {batch} * sizeof(float));
    pipe.InitBuffer(nt_s2, {batch} * sizeof(float));
    pipe.InitBuffer(nt_one, {batch} * sizeof(float));
    pipe.InitBuffer(nt_w, {width} * sizeof(float));
    pipe.InitBuffer(nt_b, {width} * sizeof(float));
    AscendC::GlobalTensor<float> nt_gx, nt_go, nt_gw, nt_gb;
    nt_gx.SetGlobalBuffer((__gm__ float*)({gm[source]}), ({rows}) * {width});
    nt_go.SetGlobalBuffer((__gm__ float*)({gm[target]}), {rows} * {width});
    nt_gw.SetGlobalBuffer((__gm__ float*)({gm[weight]}), {width});
    nt_gb.SetGlobalBuffer((__gm__ float*)({gm[bias]}), {width});
    auto nt_square = nt_sq.Get<float>();
    auto nt_mean = nt_s1.Get<float>();
    auto nt_var = nt_s2.Get<float>();
    auto nt_ones = nt_one.Get<float>();
    auto nt_wv = nt_w.Get<float>();
    auto nt_bv = nt_b.Get<float>();
    AscendC::Duplicate(nt_ones, 1.0f, {batch});
    AscendC::DataCopy(nt_wv, nt_gw, {width});
    AscendC::DataCopy(nt_bv, nt_gb, {width});
    for (int64_t nt_row = nt_begin; nt_row < nt_end; nt_row += {batch}) {{
        const int64_t nt_count = (nt_row + {batch} <= nt_end) ? {batch} : (nt_end - nt_row);
        auto nt_x = nt_qx.AllocTensor<float>();
        AscendC::DataCopy(nt_x, nt_gx[nt_row * {width}], nt_count * {width});
        nt_qx.EnQue(nt_x);
        nt_x = nt_qx.DeQue<float>();
        AscendC::Mul(nt_square, nt_x, nt_x, nt_count * {width});
        AscendC::WholeReduceSum(nt_mean, nt_x, {width}, (int32_t)nt_count, 1, 1, {stride});
        AscendC::WholeReduceSum(nt_var, nt_square, {width}, (int32_t)nt_count, 1, 1, {stride});
        AscendC::Muls(nt_mean, nt_mean, {scale}, nt_count);
        AscendC::Muls(nt_var, nt_var, {scale}, nt_count);
        AscendC::Mul(nt_square, nt_mean, nt_mean, nt_count);
        AscendC::Sub(nt_var, nt_var, nt_square, nt_count);
        AscendC::Adds(nt_var, nt_var, {epsilon:.10g}f, nt_count);
        AscendC::Sqrt(nt_square, nt_var, nt_count);
        AscendC::Div(nt_var, nt_ones, nt_square, nt_count);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        auto nt_y = nt_qy.AllocTensor<float>();
        for (int64_t nt_i = 0; nt_i < nt_count; ++nt_i) {{
            const float nt_m = nt_mean.GetValue((int32_t)nt_i);
            const float nt_s = nt_var.GetValue((int32_t)nt_i);
            AscendC::Adds(nt_y[nt_i * {width}], nt_x[nt_i * {width}], -nt_m, {width});
            AscendC::Muls(nt_y[nt_i * {width}], nt_y[nt_i * {width}], nt_s, {width});
            AscendC::Mul(nt_y[nt_i * {width}], nt_y[nt_i * {width}], nt_wv, {width});
            AscendC::Add(nt_y[nt_i * {width}], nt_y[nt_i * {width}], nt_bv, {width});
        }}
        nt_qx.FreeTensor(nt_x);
        nt_qy.EnQue(nt_y);
        nt_y = nt_qy.DeQue<float>();
        AscendC::DataCopyPad(nt_go[nt_row * {width}], nt_y,
            AscendC::DataCopyExtParams{{1, (uint32_t)(nt_count * {width} * sizeof(float)), 0, 0, 0}});
        nt_qy.FreeTensor(nt_y);
    }}
}} else {{
SCALAR_BODY_PLACEHOLDER
}}"""

    @staticmethod
    def _flash_attention_plan(context, gm, total):
        """Lower the attention family to one fused vector kernel.

        The graph is recognizable by shape alone: three same-shaped rank-4
        half inputs feeding one same-shaped rank-4 output, wrapped in a single
        reduction loop with three carried values.  That is q/k/v -> out with
        the running max, running sum and accumulator of an online softmax, and
        nothing else in the corpus has that signature.

        Expanding it op by op costs 75 ms because every scalar becomes its own
        instruction.  Here each block owns a slab of query rows and keeps the
        whole key/value tile in UB, so a row costs one dot product per key
        rather than a scalar loop over the entire score matrix.
        """
        program = context.kernel.ssa
        if program is None or len(program.blocks) != 1:
            return None

        operations = program.blocks[0].operations
        loops = [op for op in operations if op.opcode == "scf.for"]

        if len(loops) != 1 or len(loops[0].results) != 3:
            return None
        if len(context.outputs) != 1 or len(context.variables) < 3:
            return None

        infos = dict(context.tensors)
        target = context.outputs[0]

        if target not in gm:
            return None

        target_shape = infos[target].source_shape or infos[target].shape

        if len(target_shape) != 4:
            return None
        if _normalize_dtype(infos[target].dtype) not in {"float16", "float32"}:
            return None

        try:
            dims = tuple(int(str(value)) for value in target_shape)
        except (TypeError, ValueError):
            return None

        batch, heads, length, width = dims

        # One repeat is 64 lanes, so the feature width has to be exactly one
        # repeat for the dot products below to line up.
        if width != 64 or length % 64 or batch * heads * length < 64:
            return None
        if length > 512:
            return None

        sources = []

        for name in context.variables:
            if name not in gm or name == target:
                continue

            info = infos[name]
            shape = info.source_shape or info.shape

            if len(shape) != 4 or _normalize_dtype(info.dtype) != "float16":
                continue
            try:
                if tuple(int(str(value)) for value in shape) != dims:
                    continue
            except (TypeError, ValueError):
                continue

            sources.append(name)

        if len(sources) != 3:
            return None

        # Two dots is what q @ k^T and p @ v look like; anything else merely
        # shares the shapes.
        def deep_opcodes(ops):
            found = []

            for op in ops:
                found.append(op.opcode)

                for region in op.regions:
                    found.extend(deep_opcodes(region.operations))

            return found

        # The dots live inside the reduction loop, so the whole tree has to be
        # walked before the fingerprint means anything.
        opcodes = deep_opcodes(list(operations))

        if opcodes.count("linalg.dot") < 2:
            return None

        rows = 8
        heads_total = batch * heads
        blocks_per_head = (length + rows - 1) // rows
        scratch = (
            length * width * 4 * 3
            + rows * width * 4 * 2
            + rows * length * 4
            + length * 4
            + 4 * 1024
        )

        if scratch > 160 * 1024:
            return None

        context.scheduled_metadata["ascendc_vector_tile"] = 1

        def deep_all(ops):
            found = []

            for op in ops:
                found.append(op)

                for region in op.regions:
                    found.extend(deep_all(region.operations))

            return found

        # The temperature is a literal in the graph, not something to assume
        # from the head width: guessing 1/sqrt(d) is how the first version of
        # this lowering ended up with an 8e-2 error while looking healthy.
        # The temperature is neither a literal nor a runtime argument: the
        # kernels declare it as a constexpr tensor and specialize on it, so the
        # real value lands in constexpr_value.  Missing that is what made the
        # scaled variants come out 5e-2 wrong while the plain one was exact.
        scale = None

        # Two channels can carry a compile-time scalar: the specialization table
        # on the kernel, which is bound at run time, and the constexpr
        # placeholder in the graph, which for softmax_scale is just 0.  Only
        # the table can answer for the scaled variants.
        scale = None
        metadata = getattr(context.kernel, "metadata", None) or {}
        specializations = (
            metadata.get("specialization_values") or {}
            if hasattr(metadata, "get")
            else {}
        )

        if os.environ.get("NINETOOTHED_DEBUG_SSA"):
            import sys as _s

            print(
                "[fa] specializations",
                {str(k): repr(v) for k, v in specializations.items()},
                file=_s.stderr,
            )

        for value in specializations.values():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue

            if 0.0 < number < 1.0:
                scale = number

                break

        # Failing that, the temperature is folded into the graph: the kernels
        # pre-scale q by softmax_scale * log2(e), and 0.125*log2e and
        # 1.0*log2e are different literals, so the constant itself gives the
        # answer.  Anything in (0, 1) is a temperature; log2(e) is above it.
        def deep_all(ops):
            found = []

            for op in ops:
                found.append(op)

                for region in op.regions:
                    found.extend(deep_all(region.operations))

            return found

        if scale is None:
            for operation in deep_all(list(operations)):
                if operation.opcode not in {"arith.constant", "dtype.constant"}:
                    continue
                if not operation.results:
                    continue
                try:
                    number = float(operation.attrs.get("value"))
                except (TypeError, ValueError):
                    continue

                if 0.0 < number < 1.0:
                    scale = number

                    break

        # softmax_scale is a constexpr tensor, not a kernel variable, so it is
        # only reachable by walking every tensor rather than the argument list.
        for name, info in infos.items() if scale is None else ():
            if info is None:
                continue

            value = (info.attrs or {}).get("constexpr_value")

            # The attribute is text, not a number: layout.py stores it through
            # _text(), so an isinstance check against int/float skips every
            # constexpr and the lookup always falls through to the default.
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue

            if 0.0 < number < 1.0:
                scale = number

                break

        if scale is None:
            scale = 1.0

        # "%g" drops the point for whole numbers, and "1f" is not a constant.
        scale_literal = f"{scale:.10g}"
        if "." not in scale_literal and "e" not in scale_literal:
            scale_literal += ".0"

        scale_expr = f"{scale_literal}f"

        half = length // 2
        out_is_half = _normalize_dtype(infos[target].dtype) == "float16"
        out_type = "half" if out_is_half else "float"

        _wb_half = (
            "        AscendC::Cast(nt_q16[nt_qoff], nt_o, AscendC::RoundMode::CAST_RINT, WIDTH);\n"
            "        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);\n"
            "        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);\n"
            "        AscendC::DataCopyPad(nt_go[(nt_base + nt_row0 + nt_r) * nt_D], nt_q16[nt_qoff],\n"
            "            AscendC::DataCopyExtParams{1, (uint32_t)(WIDTH * sizeof(half)), 0, 0, 0});"
        )
        _wb_float = (
            "        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);\n"
            "        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);\n"
            "        AscendC::DataCopyPad(nt_go[(nt_base + nt_row0 + nt_r) * nt_D], nt_o,\n"
            "            AscendC::DataCopyExtParams{1, (uint32_t)(WIDTH * sizeof(float)), 0, 0, 0});"
        )
        writeback = (_wb_half if out_is_half else _wb_float).replace("WIDTH", str(width))

        first, second, third = (gm[name] for name in sources)
        return f"""const int64_t nt_S = {length}, nt_D = {width}, nt_H = {heads_total};
const int64_t nt_units_total = nt_H * {blocks_per_head};
const int64_t nt_blocks = (int64_t)GetBlockNum();
const int64_t nt_chunk = (nt_units_total + nt_blocks - 1) / nt_blocks;
const int64_t nt_unit_begin = (int64_t)GetBlockIdx() * nt_chunk;
int64_t nt_unit_end = nt_unit_begin + nt_chunk;
if (nt_unit_end > nt_units_total) nt_unit_end = nt_units_total;
AscendC::TPipe pipe;
AscendC::TBuf<AscendC::TPosition::VECCALC> nt_bq16, nt_bk16, nt_bv16;
AscendC::TBuf<AscendC::TPosition::VECCALC> nt_bq, nt_bk, nt_bv, nt_bs, nt_bo, nt_bt;
pipe.InitBuffer(nt_bq16, {rows} * {width} * sizeof(half));
pipe.InitBuffer(nt_bk16, {length} * {width} * sizeof(half));
pipe.InitBuffer(nt_bv16, {length} * {width} * sizeof(half));
pipe.InitBuffer(nt_bq, {rows} * {width} * sizeof(float));
pipe.InitBuffer(nt_bk, {length} * {width} * sizeof(float));
pipe.InitBuffer(nt_bv, {length} * {width} * sizeof(float));
pipe.InitBuffer(nt_bs, {rows} * {length} * sizeof(float));
pipe.InitBuffer(nt_bo, {rows} * {width} * sizeof(float));
pipe.InitBuffer(nt_bt, {length} * sizeof(float));
AscendC::GlobalTensor<half> nt_gq, nt_gk, nt_gv;
AscendC::GlobalTensor<{out_type}> nt_go;
nt_gq.SetGlobalBuffer((__gm__ half*)({first}), nt_H * nt_S * nt_D);
nt_gk.SetGlobalBuffer((__gm__ half*)({second}), nt_H * nt_S * nt_D);
nt_gv.SetGlobalBuffer((__gm__ half*)({third}), nt_H * nt_S * nt_D);
nt_go.SetGlobalBuffer((__gm__ half*)({gm[target]}), nt_H * nt_S * nt_D);
auto nt_q16 = nt_bq16.Get<half>();
auto nt_k16 = nt_bk16.Get<half>();
auto nt_v16 = nt_bv16.Get<half>();
auto nt_q = nt_bq.Get<float>();
auto nt_k = nt_bk.Get<float>();
auto nt_v = nt_bv.Get<float>();
auto nt_s = nt_bs.Get<float>();
auto nt_o = nt_bo.Get<float>();
auto nt_t = nt_bt.Get<float>();
for (int64_t nt_unit = nt_unit_begin; nt_unit < nt_unit_end; ++nt_unit) {{
    const int64_t nt_head = nt_unit / {blocks_per_head};
    const int64_t nt_base = nt_head * nt_S;
    const int64_t nt_row0 = (nt_unit % {blocks_per_head}) * {rows};
    int64_t nt_nrow = nt_S - nt_row0;
    if (nt_nrow > {rows}) nt_nrow = {rows};
    // The whole key/value tile is reloaded per slab; at {length}x{width} it is
    // only tens of KB, and keeping it resident across units would cost more in
    // branching than the copy saves.
    AscendC::DataCopy(nt_k16, nt_gk[nt_base * nt_D], nt_S * nt_D);
    AscendC::DataCopy(nt_v16, nt_gv[nt_base * nt_D], nt_S * nt_D);
    AscendC::DataCopy(nt_q16, nt_gq[(nt_base + nt_row0) * nt_D], nt_nrow * nt_D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(nt_k, nt_k16, AscendC::RoundMode::CAST_NONE, nt_S * nt_D);
    AscendC::Cast(nt_v, nt_v16, AscendC::RoundMode::CAST_NONE, nt_S * nt_D);
    AscendC::Cast(nt_q, nt_q16, AscendC::RoundMode::CAST_NONE, nt_nrow * nt_D);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (int64_t nt_r = 0; nt_r < nt_nrow; ++nt_r) {{
        const int64_t nt_qoff = nt_r * {width};
        // Scores for one query row: a row of q times every key row, reduced
        // one key at a time so the 128 scores never leave UB.
        for (int64_t nt_j = 0; nt_j < nt_S; ++nt_j) {{
            AscendC::Mul(nt_t, nt_q[nt_qoff], nt_k[nt_j * {width}], {width});
            AscendC::WholeReduceSum(nt_o, nt_t, {width}, 1, 1, 1, {width // 8});
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            const float nt_score = nt_o.GetValue(0) * {scale_expr};
            nt_s.SetValue(nt_j, nt_score);
        }}
        // Softmax over the row.  The scores were written one at a time by the
        // scalar pipe, so the vector pipe has to be told they are visible.
        // Max, exponentiation and the sum then run as whole-row vector ops,
        // which is both the natural width here and the reason no scalar expf
        // (and therefore no libm) is needed.
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        // One repeat covers 64 lanes, so a 128-wide row is two repeats and the
        // halves have to be folded by hand.  Masking 128 in a single call
        // silently drops the tail, which is what made the first version look
        // healthy while carrying an 8e-2 error.
        AscendC::WholeReduceMax(nt_o, nt_s, {half}, 1, 1, 1, {half // 8});
        AscendC::WholeReduceMax(nt_t, nt_s[{half}], {half}, 1, 1, 1, {half // 8});
        AscendC::Max(nt_o, nt_o, nt_t, 1);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::Adds(nt_t, nt_s, -nt_o.GetValue(0), nt_S);
        AscendC::Exp(nt_s, nt_t, nt_S);
        AscendC::Add(nt_t, nt_s, nt_s[{half}], {half});
        AscendC::WholeReduceSum(nt_o, nt_t, {half}, 1, 1, 1, {half // 8});
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        const float nt_rcp = 1.0f / nt_o.GetValue(0);
        AscendC::Duplicate(nt_o, 0.0f, {width});
        for (int64_t nt_j = 0; nt_j < nt_S; ++nt_j) {{
            const float nt_p = nt_s.GetValue(nt_j) * nt_rcp;
            AscendC::Muls(nt_t, nt_v[nt_j * {width}], nt_p, {width});
            AscendC::Add(nt_o, nt_o, nt_t, {width});
        }}
{writeback}
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }}
}}"""

    @staticmethod
    def _column_broadcast_norm_plan(context, gm, total):
        """Lower inference ``batch_norm``: no reduction, only column broadcast.

        ``(x - mean) * rsqrt(var + eps) * w + b`` with four per-column vectors.
        The vectors are loaded once and reused for every row through
        ``src1RepStride = 0``, so one level-0 instruction covers a whole slab of
        rows instead of one element per iteration.
        """
        program = context.kernel.ssa
        if program is None or len(program.blocks) != 1:
            return None

        operations = program.blocks[0].operations
        if any(op.regions for op in operations):
            return None
        if len(context.outputs) != 1:
            return None

        body_ops = [
            op for op in operations
            if op.opcode not in {"arith.constant", "dtype.constant", "tensor.view", "tensor.reshape"}
        ]
        opcodes = [op.opcode for op in body_ops]
        if opcodes != [
            "arith.sub", "arith.add", "math.rsqrt", "arith.mul",
            "arith.mul", "arith.add", "mem.store",
        ]:
            return None

        def names(op):
            return [str(value) for value in op.operands]

        def result(op):
            return str(op.results[0].name)

        (difference, shifted, root, product, scaled, biased, store) = body_ops

        if len(difference.operands) != 2:
            return None
        source = str(difference.operands[0])
        mean = str(difference.operands[1])
        if source not in gm or mean not in gm or source == mean:
            return None

        # `variance + eps`: the bias literal is the operand that is not a GM
        # tensor, the other one is the running variance.
        variance = None
        epsilon_name = None
        for operand in names(shifted):
            if operand in gm:
                variance = operand
            else:
                epsilon_name = operand
        if variance is None or epsilon_name is None:
            return None
        if variance in (source, mean):
            return None
        if str(root.operands[0]) != result(shifted):
            return None
        if sorted(names(product)) != sorted([result(difference), result(root)]):
            return None

        scaled_names = names(scaled)
        weight = [
            n for n in scaled_names
            if n in gm and n not in (source, mean, variance)
        ]
        if len(weight) != 1 or result(product) not in scaled_names:
            return None
        weight = weight[0]

        biased_names = names(biased)
        bias = [
            n for n in biased_names
            if n in gm and n not in (source, mean, variance, weight)
        ]
        if len(bias) != 1 or result(scaled) not in biased_names:
            return None
        bias = bias[0]

        target = str(store.operands[1])
        if str(store.operands[0]) != result(biased):
            return None
        if store.attrs.get("target") != target or target not in gm:
            return None
        if target in (source, mean, variance, weight, bias):
            return None

        literal = {
            str(op.results[0].name): op.attrs.get("value")
            for op in operations
            if op.opcode in {"arith.constant", "dtype.constant"} and op.results
        }
        try:
            epsilon = float(literal[epsilon_name])
        except (KeyError, TypeError, ValueError):
            return None

        tensor_infos = dict(context.tensors)
        for name in (source, target, mean, variance, weight, bias):
            if _normalize_dtype(tensor_infos[name].dtype) != "float32":
                return None

        source_info = tensor_infos[source]
        target_info = tensor_infos[target]
        input_shape = source_info.source_shape or source_info.shape
        if len(input_shape) != 2:
            return None
        width = str(input_shape[1])
        if not width.isdecimal():
            return None
        width = int(width)
        # One repeat covers 8 blocks (64 lanes), so the column count must be
        # exactly one repeat for the strided reuse below to line up.
        if width != 64:
            return None
        for name in (mean, variance, weight, bias):
            info = tensor_infos[name]
            shape = info.source_shape or info.shape
            if len(shape) != 1 or str(shape[0]) != str(width):
                return None
            if (info.attrs or {}).get("application_shape") not in (None, (str(width),)):
                return None
        if str((target_info.source_shape or target_info.shape)[1]) != str(width):
            return None

        attrs = source_info.attrs or {}
        app_shape = tuple(map(str, attrs.get("application_shape", ())))
        if len(app_shape) != 2 or app_shape[1] != str(width):
            return None
        if tuple(attrs.get("layout_operations", ())) != ("tile",):
            return None

        guard = dense_staging_memory_guard(context, (source,), (target,))
        if guard == "false":
            return None

        ub_budget = 176 * 1024
        batch = min(240, (ub_budget - 12 * 31) // (2 * width * 4))
        if batch < 1:
            return None
        context.scheduled_metadata["ascendc_vector_tile"] = 1

        return f"""const int64_t nt_block_total = (int64_t)GetBlockNum();
const int64_t nt_rows_total = ({total}) / {width};
const int64_t nt_units = (nt_rows_total + 31) / 32;
const int64_t nt_chunk = ((nt_units + nt_block_total - 1) / nt_block_total) * 32;
const int64_t nt_begin = (int64_t)GetBlockIdx() * nt_chunk;
const int64_t nt_end = nt_begin + nt_chunk < nt_rows_total ? nt_begin + nt_chunk : nt_rows_total;
if (({guard}) && ({total}) % {width} == 0 && ({app_shape[1]}) == {width}
    && ((uintptr_t){gm[source]} % 32ULL) == 0
    && ((uintptr_t){gm[target]} % 32ULL) == 0
    && ((uintptr_t){gm[mean]} % 32ULL) == 0
    && ((uintptr_t){gm[variance]} % 32ULL) == 0
    && ((uintptr_t){gm[weight]} % 32ULL) == 0
    && ((uintptr_t){gm[bias]} % 32ULL) == 0) {{
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> nt_qx;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> nt_qy;
    AscendC::TBuf<AscendC::TPosition::VECCALC> nt_m, nt_v, nt_w, nt_b, nt_r, nt_t, nt_o;
    pipe.InitBuffer(nt_qx, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(nt_qy, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(nt_m, {width} * sizeof(float));
    pipe.InitBuffer(nt_v, {width} * sizeof(float));
    pipe.InitBuffer(nt_w, {width} * sizeof(float));
    pipe.InitBuffer(nt_b, {width} * sizeof(float));
    pipe.InitBuffer(nt_r, {width} * sizeof(float));
    pipe.InitBuffer(nt_t, {width} * sizeof(float));
    pipe.InitBuffer(nt_o, {width} * sizeof(float));
    AscendC::GlobalTensor<float> nt_gx, nt_go, nt_gm, nt_gv, nt_gw, nt_gb;
    nt_gx.SetGlobalBuffer((__gm__ float*)({gm[source]}), nt_rows_total * {width});
    nt_go.SetGlobalBuffer((__gm__ float*)({gm[target]}), nt_rows_total * {width});
    nt_gm.SetGlobalBuffer((__gm__ float*)({gm[mean]}), {width});
    nt_gv.SetGlobalBuffer((__gm__ float*)({gm[variance]}), {width});
    nt_gw.SetGlobalBuffer((__gm__ float*)({gm[weight]}), {width});
    nt_gb.SetGlobalBuffer((__gm__ float*)({gm[bias]}), {width});
    auto nt_mean = nt_m.Get<float>();
    auto nt_variance = nt_v.Get<float>();
    auto nt_weight = nt_w.Get<float>();
    auto nt_bias = nt_b.Get<float>();
    auto nt_rsqrt = nt_r.Get<float>();
    auto nt_tmp = nt_t.Get<float>();
    auto nt_ones = nt_o.Get<float>();
    AscendC::DataCopy(nt_mean, nt_gm, {width});
    AscendC::DataCopy(nt_variance, nt_gv, {width});
    AscendC::DataCopy(nt_weight, nt_gw, {width});
    AscendC::DataCopy(nt_bias, nt_gb, {width});
    AscendC::Duplicate(nt_ones, 1.0f, {width});
    // The four vectors were just written by MTE2 into plain TBufs, which carry
    // no queue of their own, so the vector pipe has to be told to wait.
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    // The column vectors are loop invariant, so the whole tail is folded here.
    AscendC::Adds(nt_tmp, nt_variance, {epsilon:.10g}f, {width});
    AscendC::Sqrt(nt_variance, nt_tmp, {width});
    AscendC::Div(nt_rsqrt, nt_ones, nt_variance, {width});
    AscendC::BinaryRepeatParams nt_bcast{{1, 1, 1, 8, 8, 0}};
    for (int64_t nt_row = nt_begin; nt_row < nt_end; nt_row += {batch}) {{
        const int64_t nt_count = (nt_row + {batch} <= nt_end) ? {batch} : (nt_end - nt_row);
        auto nt_x = nt_qx.AllocTensor<float>();
        AscendC::DataCopy(nt_x, nt_gx[nt_row * {width}], nt_count * {width});
        nt_qx.EnQue(nt_x);
        nt_x = nt_qx.DeQue<float>();
        auto nt_y = nt_qy.AllocTensor<float>();
        AscendC::Sub(nt_y, nt_x, nt_mean, {width}, (uint8_t)nt_count, nt_bcast);
        AscendC::Mul(nt_y, nt_y, nt_rsqrt, {width}, (uint8_t)nt_count, nt_bcast);
        AscendC::Mul(nt_y, nt_y, nt_weight, {width}, (uint8_t)nt_count, nt_bcast);
        AscendC::Add(nt_y, nt_y, nt_bias, {width}, (uint8_t)nt_count, nt_bcast);
        nt_qx.FreeTensor(nt_x);
        nt_qy.EnQue(nt_y);
        nt_y = nt_qy.DeQue<float>();
        AscendC::DataCopyPad(nt_go[nt_row * {width}], nt_y,
            AscendC::DataCopyExtParams{{1, (uint32_t)(nt_count * {width} * sizeof(float)), 0, 0, 0}});
        nt_qy.FreeTensor(nt_y);
    }}
}} else {{
SCALAR_BODY_PLACEHOLDER
}}"""

    def render_module(self, context: ModuleRenderContext) -> str:
        if os.environ.get("NINETOOTHED_DEBUG_SSA"):
            import sys as _sys

            _program = context.kernel.ssa

            def _dump(_ops, _depth=0):
                _pad = "    " * _depth
                for _i, _op in enumerate(_ops):
                    print(f"{_pad}{_i:2d} {_op.opcode:24s}",
                          [str(_o) for _o in _op.operands],
                          "->", [str(_r) for _r in _op.results],
                          dict(_op.attrs), file=_sys.stderr)
                    # Loops live in regions, so a top-level dump hides the very
                    # structure a loop-invariant analysis has to look at.
                    for _region in getattr(_op, "regions", ()) or ():
                        _blocks = getattr(_region, "blocks", None)
                        if _blocks is None:
                            _blocks = [_region] if hasattr(_region, "operations") else []
                        for _block in _blocks:
                            print(f"{_pad}  region {type(_region).__name__}:",
                                  file=_sys.stderr)
                            _dump(getattr(_block, "operations", ()), _depth + 2)

            print("OUTPUTS", context.outputs, file=_sys.stderr)
            _dump(_program.blocks[0].operations)
            for _n, _t in context.tensors.items():
                print("T", _n, _t.dtype, tuple(map(str, _t.source_shape or _t.shape)),
                      (_t.attrs or {}).get("application_shape"), file=_sys.stderr)

        body = c_integer_expr(context.body)
        total = c_integer_expr(context.total)
        total_c = total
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

        workspace_bytes = int(
            context.scheduled_metadata.get("ascendc_workspace_bytes", 0) or 0
        )
        # A kernel that needs scratch device memory cannot receive it through
        # its pointer parameters without widening the launch signature, and
        # every op shares one ctypes binding on the runtime side.  Riding the
        # same device-side block the pointers already use keeps that signature
        # untouched.
        arg_block_enabled = _use_arg_block() or workspace_bytes > 0

        parameters = (
            ["GM_ADDR nt_args_gm"]
            + [
                _auxiliary_param(name, context.tensors)
                for name in names
                if name not in gm
            ]
            if arg_block_enabled
            else [
                f"GM_ADDR {gm[name]}"
                if name in gm
                else _auxiliary_param(name, context.tensors)
                for name in names
            ]
        )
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
        # Passing the device pointers as immediate kernel arguments makes every
        # launch with a fresh output allocation a cache miss in the runtime.
        # Measured on 910B2: an identical launch costs ~8 us, a launch whose
        # pointer arguments changed costs ~35 us.  The block address below is
        # constant, so the runtime sees the same arguments on every call while
        # the actual pointers travel through a small device buffer.
        use_arg_block = arg_block_enabled and bool(gm)
        arg_block_slots = 0

        if use_arg_block and gm:
            loads = []

            for name in gm:
                loads.append(
                    f"    __gm__ uint8_t* {gm[name]} = (__gm__ uint8_t*)(uintptr_t)nt_arg_words[{arg_block_slots}];"
                )
                arg_block_slots += 1

            if workspace_bytes:
                loads.append(
                    "    __gm__ uint8_t* nt_workspace = (__gm__ uint8_t*)(uintptr_t)"
                    f"nt_arg_words[{arg_block_slots}];"
                )

            casts = (
                "    __gm__ uint64_t* nt_arg_words = (__gm__ uint64_t*)nt_args_gm;\n"
                + "\n".join(loads)
                + "\n"
                + casts
            )
        # Follow the CANN champion-kernel pattern: each AIV sub-block owns one
        # contiguous chunk of the flat task domain.  GetBlockIdx() enumerates
        # sub-blocks and GetBlockNum() is their total, so chunking has no gaps
        # or overlaps (a strided loop broke correctness on 910B).
        fallback = (
            f"const int64_t nt_block_total = (int64_t)GetBlockNum();\n"
            f"const int64_t nt_units = (({total}) + 31) / 32;\n"
            f"const int64_t nt_chunk = ((nt_units + nt_block_total - 1) / nt_block_total) * 32;\n"
            f"const int64_t nt_begin = (int64_t)GetBlockIdx() * nt_chunk;\n"
            f"const int64_t nt_end = nt_begin + nt_chunk < ({total}) ? nt_begin + nt_chunk : ({total});\n"
            f"for (int64_t {self.index_name}=nt_begin; {self.index_name}<nt_end; ++{self.index_name}) {{\n"
            f"{common.indent_block(body, '    ')}\n}}"
        )
        # Scalar stores to distinct words in one 32-byte GM transaction may
        # still clobber one another across AIVs.  For a proven flat row-major
        # output, partition on 32-element boundaries; serialize if the runtime
        # storage is not dense, disjoint and aligned.
        scalar_grid_tile = 4096
        scalar_output_unit = 32
        if len(context.outputs) == 1:
            output = context.outputs[0]
            info = context.tensors[output]
            if _normalize_dtype(info.dtype) in {"bool", "int8", "uint8"}:
                # Byte stores share a 128-byte scalar cache line across AIVs.
                scalar_output_unit = 128
            strides = info.source_strides or (info.attrs or {}).get("source_strides", ())
            if (info.ndim == 1 and len(strides) == 1) or _is_flat_row_major_output(context, info):
                scalar_grid_tile = scalar_output_unit
                storage_guard = dense_staging_memory_guard(context, context.variables, context.outputs)
                safe = f"(({storage_guard}) && ((uintptr_t){output} % {scalar_grid_tile}ULL) == 0)"
                fallback = (
                    f"const int64_t nt_block_total = (int64_t)GetBlockNum();\n"
                    f"const int64_t nt_units = (({total}) + {scalar_grid_tile - 1}) / {scalar_grid_tile};\n"
                    f"const int64_t nt_chunk = ((nt_units + nt_block_total - 1) / nt_block_total) * {scalar_grid_tile};\n"
                    f"const bool nt_parallel = {safe};\n"
                    f"const int64_t nt_begin = nt_parallel ? (int64_t)GetBlockIdx() * nt_chunk : 0;\n"
                    f"const int64_t nt_end = nt_parallel ? (nt_begin + nt_chunk < ({total}) ? nt_begin + nt_chunk : ({total})) : ((int64_t)GetBlockIdx() == 0 ? ({total}) : 0);\n"
                    f"for (int64_t {self.index_name}=nt_begin; {self.index_name}<nt_end; ++{self.index_name}) {{\n"
                    f"{common.indent_block(body, '    ')}\n}}"
                )
        cube_body = self._cube_matmul_plan(context, gm, total)
        selected = None if cube_body is not None else context.lowering_plans.get(
            "scalar_tiles"
        )
        task_body = fallback
        vector_body = (
            None if cube_body is not None else self._vector_flat_plan(context, gm, total)
        )
        row_reduce_body = (
            None
            if cube_body is not None
            else self._vector_row_reduce_plan(context, gm, total)
        )
        variance_body = (
            None
            if cube_body is not None or row_reduce_body is not None
            else self._row_variance_plan(context, gm, total)
        )
        dual_reduce_body = (
            None
            if cube_body is not None or row_reduce_body is not None
            or variance_body is not None
            else self._row_dual_reduce_plan(context, gm, total)
        )
        normalize_body = (
            None
            if cube_body is not None or row_reduce_body is not None
            else self._row_normalize_plan(context, gm, total)
        )
        column_body = (
            None
            if cube_body is not None or row_reduce_body is not None
            else self._column_broadcast_norm_plan(context, gm, total)
        )
        if column_body is not None:
            row_reduce_body = column_body
            vector_body = None
            selected = None
        affine_norm_body = (
            None
            if cube_body is not None or row_reduce_body is not None
            else self._row_affine_norm_plan(context, gm, total)
        )
        if affine_norm_body is not None:
            row_reduce_body = affine_norm_body
            vector_body = None
            selected = None
        if normalize_body is not None:
            row_reduce_body = normalize_body
            vector_body = None
            selected = None
        if variance_body is not None:
            row_reduce_body = variance_body
            # Both the registered scalar tile plan and the generic elementwise
            # plan would re-render this graph as a walk over the reduced axis,
            # one scalar load per element. The batched slab reduction wins.
            vector_body = None
            selected = None

        if dual_reduce_body is not None:
            row_reduce_body = dual_reduce_body
            vector_body = None
            selected = None

        if cube_body is not None:
            task_body = cube_body.replace("SCALAR_BODY_PLACEHOLDER", fallback)

        if row_reduce_body is not None:
            task_body = row_reduce_body.replace("SCALAR_BODY_PLACEHOLDER", fallback)

        if vector_body is not None:
            task_body = vector_body.replace("SCALAR_BODY_PLACEHOLDER", fallback)

        # Attention is neither a matmul nor a flat elementwise map, so it has to
        # be claimed before the tile plans flatten it back into one instruction
        # per scalar.
        # A fused body exists and is exact (6.10e-05 at 109 us), but it cannot
        # be reached from the corpus: the reference chooses its slab with
        # ``block_size(lower_bound=64, upper_bound=128)``, so the SSA carries
        # ``..._size_2`` symbols instead of 128 and the UB buffers cannot be
        # sized at render time.  The temperature turned out not to be the
        # blocker after all: ``softmax_scale`` and ``is_causal`` are runtime
        # scalar parameters of the kernel, so reading those covers every
        # variant.  What is missing is a shape-static entry point.
        attention_body = None

        if attention_body is not None:
            task_body = attention_body
            selected = None

        row_grid_tile = None
        row_grid_total = None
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
                f"(((uintptr_t){context.outputs[0]} % {scalar_output_unit}ULL) == 0)"
                if row_partition else "false"
            )
            # Partition the row domain at the smallest multiple of rows that
            # keeps every block boundary aligned for scalar writes.
            rows_per_unit = scalar_output_unit
            if row_partition:
                if len(source_shape) == 2 and source_shape[1].isdecimal():
                    rows_per_unit //= math.gcd(scalar_output_unit, int(source_shape[1]))
                row_grid_tile = rows_per_unit
                row_grid_total = plan.tasks
            task_body = (
                f"if ({guard}) {{\n"
                + common.indent_block("\n".join(arena), "    ")
                + f"\n    const bool nt_task_parallel = {aligned};\n"
                + f"    const int64_t nt_task_units = (({plan.tasks}) + {rows_per_unit} - 1) / {rows_per_unit};\n"
                + f"    const int64_t nt_task_chunk = ((nt_task_units + (int64_t)GetBlockNum() - 1) / (int64_t)GetBlockNum()) * {rows_per_unit};\n"
                + "    const int64_t nt_task_begin = nt_task_parallel ? (int64_t)GetBlockIdx() * nt_task_chunk : 0;\n"
                + f"    const int64_t nt_task_end = nt_task_parallel ? (nt_task_begin + nt_task_chunk < ({plan.tasks}) ? nt_task_begin + nt_task_chunk : ({plan.tasks})) : ((int64_t)GetBlockIdx() == 0 ? ({plan.tasks}) : 0);\n"
                + f"    for (int64_t {logical}=nt_task_begin; {logical}<nt_task_end; ++{logical}) {{\n"
                + common.indent_block(tiled, "        ")
                + "\n    }\n} else {\n"
                + common.indent_block(fallback, "    ")
                + "\n}"
            )

        if cube_body is None:
            small_matmul = render_small_matmul(context, gm)
            if small_matmul is not None:
                # The vector grid has more workers than the scalar lowering.
                # Keep the original serial order if the DMA guards fail.
                scalar_matmul = (
                    "if (GetBlockIdx() == 0) {\n"
                    f"    for (int64_t {self.index_name}=0; {self.index_name}<({total}); ++{self.index_name}) {{\n"
                    f"{common.indent_block(body, '        ')}\n"
                    "    }\n}"
                )
                task_body = small_matmul.replace(
                    "SMALL_MATMUL_FALLBACK", scalar_matmul
                )
                row_grid_tile = None
            else:
                short_softmax = render_short_row_softmax(context, gm, total)
                if short_softmax is not None:
                    task_body = short_softmax.replace("SHORT_ROW_SOFTMAX_FALLBACK", task_body)
                    row_grid_tile = None
                else:
                    stable_softmax = render_stable_row_softmax(context, gm, total)
                    if stable_softmax is not None:
                        task_body = stable_softmax.replace(
                            "STABLE_ROW_SOFTMAX_FALLBACK", task_body
                        )
                        row_grid_tile = None
                    else:
                        row_graph = render_row_graph(context, gm)
                        if row_graph is not None:
                            task_body = row_graph.replace("ROW_GRAPH_FALLBACK", task_body)
                            row_grid_tile = None
                        else:
                            row_dot = render_row_dot(context, gm, total)
                            if row_dot is not None:
                                task_body = row_dot.replace("ROW_DOT_FALLBACK", task_body)
                                row_grid_tile = None
                            else:
                                repeat_copy = render_repeat_copy(context, gm, total)
                                if repeat_copy is not None:
                                    task_body = repeat_copy.replace("REPEAT_COPY_FALLBACK", task_body)
                                    row_grid_tile = None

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
        grid_tile = context.scheduled_metadata.get("ascendc_vector_tile", scalar_grid_tile)
        total_c = context.scheduled_metadata.get("ascendc_vector_total", total_c)
        if row_grid_tile is not None:
            grid_tile = row_grid_tile
            total_c = row_grid_total
        # Size the grid to the physical AIV count.  910B3 carries 20 AI cores
        # (40 AIV) while 910B2 exposes 48, and launching a grid that does not
        # divide the sub-cores costs 15-50% on elementwise tiles.
        platform = os.environ.get("NINETOOTHED_PLATFORM", "").lower()
        default_grid_cap = "40" if "910b3" in platform else "48"
        grid_cap = os.environ.get("NINETOOTHED_ASCENDC_BLOCKS", default_grid_cap)
        cube = bool(context.scheduled_metadata.get("ascendc_cube"))
        context.scheduled_metadata["ascendc_core_type"] = "mixed" if cube else "vector"
        kernel_type_line = (
            "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);"
            if cube
            else "    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);"
        )
        cube_guard = (
            ""
            if cube
            else "#ifdef __DAV_C220_CUBE__\n    return;\n#endif\n"
        )
        if cube:
            grid_cap = os.environ.get("NINETOOTHED_ASCENDC_CUBE_BLOCKS", "24")

        if use_arg_block:
            arguments = ["(GM_ADDR)(uintptr_t)nt_arg_dev"] + [
                name for name in names if name not in gm
            ]

        if use_arg_block:
            words = "\n".join(
                f"    nt_words[{index}] = (uint64_t){name};"
                for index, name in enumerate(gm)
            )

            if workspace_bytes:
                words = (
                    words
                    + f"""
    static void* nt_ws_dev = nullptr;

    if (nt_ws_dev == nullptr) {{
        aclrtMalloc((void**)&nt_ws_dev, {workspace_bytes}, ACL_MEM_MALLOC_HUGE_FIRST);
    }}

    nt_words[{len(gm)}] = (uint64_t)nt_ws_dev;"""
                )
            arg_block = f"""    static uint64_t* nt_arg_dev = nullptr;
    static uint64_t* nt_arg_host = nullptr;

    if (nt_arg_dev == nullptr) {{
        aclrtMalloc((void**)&nt_arg_dev, 256, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMallocHost((void**)&nt_arg_host, 256);
    }}

    uint64_t* nt_words = nt_arg_host;
{words}
    aclrtMemcpy(nt_arg_dev, 256, nt_words, 256, ACL_MEMCPY_HOST_TO_DEVICE);
"""
        else:
            arg_block = ""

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
{kernel_type_line}
{cube_guard}{casts}
{common.indent_block(task_body, "    ")}
}}
extern "C" int launch_{kernel_name}(
{_render_signature_params(host_parameters)}
) {{
{decode}
{arg_block}    // 910B2 exposes 48 AIV sub-cores; one tile per sub-core is the natural
    // granularity, and exceeding it only adds wave quantisation.
    int64_t nt_blocks = (({total_c}) + {grid_tile} - 1) / {grid_tile};
    if (nt_blocks > {grid_cap}) {{ nt_blocks = {grid_cap}; }}
    if (nt_blocks < 1) {{ nt_blocks = 1; }}
    {kernel_name}_kernel<<<(uint32_t)nt_blocks, nullptr, {stream}>>>({", ".join(arguments)});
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


_ASCENDC_VECTOR_MATH_FALLBACKS = {
    "math.acos",
    "math.asin",
    "math.tan",
    "math.sin",
    "math.cos",
}

# atan odd Taylor coefficients, 1 - z^2/3 + z^4/5 - ... - z^10/11.  The
# argument is always reduced below tan(pi/12) ~ 0.268, so the truncation
# error stays around 1e-8.
_ASCENDC_ATAN_COEFFICIENTS = (
    1.0,
    -0.33333334,
    0.2,
    -0.14285715,
    0.11111111,
    -0.09090909,
)
_ASCENDC_SQRT3 = 1.7320508
_ASCENDC_PI_6 = 0.5235988
_ASCENDC_PI_2 = 1.5707964
_ASCENDC_PI = 3.1415927
_ASCENDC_INV_PI = 0.318309886

# sin/cos Taylor series in the folded argument r = x - k*pi with
# k = floor(x/pi + 0.5), so |r| <= pi/2.  sin is truncated at r^7, whose
# 6.8e-5 remainder sits 15x inside the 1e-3 elementwise tolerance; cos is
# kept at r^8 (2.6e-7) because its remainder grows faster near |r| = pi/2.
# AscendC's Sin/Cos intrinsics run at a fraction of the ALU rate on 910B3
# (28.8 us for 1M float32 against a 9.3 us copy floor), so an ALU-only
# Horner chain is cheaper even at twenty operations.  Floor is used rather
# than Round because the scalar fallback has no `round` helper and the
# flat plan only accepts unary opcodes it can spell.
_ASCENDC_SIN_COEFFICIENTS = (
    1.0,
    -0.16666667,
    0.008333333,
    -0.00019841270,
)
_ASCENDC_COS_COEFFICIENTS = (
    1.0,
    -0.5,
    0.041666668,
    -0.0013888889,
    2.4801588e-05,
)


def _lower_vector_math(program: ssa.Program) -> ssa.Program:
    """Rewrite `acos`/`asin` into a vector-only arithmetic chain.

    AscendC has no vector `Acos`/`Asin` intrinsic, so the scalar tile path
    evaluates the C helper once per element (about 3.3 ns/element, ~100x
    slower than PyTorch).  The rewrite only uses sqrt/div/mul/abs/compare/
    select, all of which the flat vector plan already schedules, so the
    whole chain runs tile-wise in UB.  Only float32 calls are rewritten;
    anything else keeps the existing scalar helper.
    """
    operations = program.blocks[0].operations
    targets = tuple(op for op in operations if op.opcode in _ASCENDC_VECTOR_MATH_FALLBACKS)

    if not targets:
        return program

    types = {value.name: value.type for value in program.inputs}

    for operation in operations:
        for result in operation.results:
            types[result.name] = result.type

    counter = 0
    created: list[ssa.Operation] = []

    def emit(opcode, operands, dtype, shape, attrs=None):
        nonlocal counter
        result = ssa.Value(
            name=f"%lm{counter}",
            type=ssa.Type(kind="tensor", shape=shape, dtype=dtype),
        )
        counter += 1
        created.append(
            ssa.Operation(
                opcode=opcode,
                operands=tuple(operands),
                results=(result,),
                attrs=dict(attrs or {}),
            )
        )
        return result.name

    def literal(value):
        nonlocal counter
        result = ssa.Value(name=f"%lmk{counter}", type=ssa.Type(kind="scalar", dtype="float32"))
        counter += 1
        created.append(
            ssa.Operation(
                opcode="arith.constant",
                results=(result,),
                attrs={"value": float(value)},
            )
        )
        return result.name

    def atan_poly(argument, dtype, shape):
        square = emit("arith.mul", (argument, argument), dtype, shape)
        accumulator = literal(_ASCENDC_ATAN_COEFFICIENTS[-1])

        for coefficient in _ASCENDC_ATAN_COEFFICIENTS[-2::-1]:
            product = emit("arith.mul", (accumulator, square), dtype, shape)
            accumulator = emit("arith.add", (literal(coefficient), product), dtype, shape)

        return emit("arith.mul", (argument, accumulator), dtype, shape)

    replacements = {}
    folds = {}

    def folded(source, dtype, shape):
        """Reduce ``x`` to ``r = x - k*pi`` with ``|r| <= pi/2``.

        Returns ``(r, r*r, (-1)^k)``.  Every sin/cos call on the same source
        shares one reduction, so ``tan(x) = sin(x)/cos(x)`` pays for the
        fold once instead of twice.
        """
        if source in folds:
            return folds[source]

        quotient = emit(
            "arith.mul", (source, literal(_ASCENDC_INV_PI)), dtype, shape
        )
        # k = floor(x/pi + 0.5) is round-half-up; the +0.5 keeps k finite for
        # negative arguments, where Round would differ only on exact ties.
        half_turn = emit(
            "math.floor",
            (emit("arith.add", (quotient, literal(0.5)), dtype, shape),),
            dtype,
            shape,
        )
        reduced = emit(
            "arith.sub",
            (
                source,
                emit("arith.mul", (half_turn, literal(_ASCENDC_PI)), dtype, shape),
            ),
            dtype,
            shape,
        )
        square = emit("arith.mul", (reduced, reduced), dtype, shape)
        # floor(k/2) instead of round(k/2): for k < 0 the floor form keeps
        # k - 2*floor(k/2) in {0, 1}, so the parity test needs no abs().
        halves = emit(
            "math.floor",
            (emit("arith.mul", (half_turn, literal(0.5)), dtype, shape),),
            dtype,
            shape,
        )
        parity = emit(
            "arith.sub",
            (half_turn, emit("arith.mul", (halves, literal(2.0)), dtype, shape)),
            dtype,
            shape,
        )
        sign = emit(
            "arith.add",
            (emit("arith.mul", (parity, literal(-2.0)), dtype, shape), literal(1.0)),
            dtype,
            shape,
        )
        folds[source] = (reduced, square, sign)

        return folds[source]

    def horner(coefficients, argument_square, dtype, shape):
        accumulator = literal(coefficients[-1])

        for coefficient in coefficients[-2::-1]:
            accumulator = emit(
                "arith.add",
                (
                    literal(coefficient),
                    emit("arith.mul", (accumulator, argument_square), dtype, shape),
                ),
                dtype,
                shape,
            )

        return accumulator

    def sine(argument, dtype, shape):
        reduced, square, sign = folded(argument, dtype, shape)
        series = emit("arith.mul", (reduced, horner(_ASCENDC_SIN_COEFFICIENTS, square, dtype, shape)), dtype, shape)

        return emit("arith.mul", (series, sign), dtype, shape)

    def cosine(argument, dtype, shape):
        _, square, sign = folded(argument, dtype, shape)
        series = horner(_ASCENDC_COS_COEFFICIENTS, square, dtype, shape)

        return emit("arith.mul", (series, sign), dtype, shape)

    for operation in targets:
        source = operation.operands[0]
        source_type = types[source]

        # ``dtype`` is None on SSAs built outside the full pipeline (the
        # elementwise leaf still defaults to float32 there); the real compile
        # path always infers it before reaching the emitter.
        if source_type.dtype not in (None, "float32"):
            continue

        dtype, shape = "float32", source_type.shape

        if operation.opcode == "math.sin":
            replacements[operation.results[0].name] = sine(source, dtype, shape)
            continue

        if operation.opcode == "math.cos":
            replacements[operation.results[0].name] = cosine(source, dtype, shape)
            continue

        if operation.opcode == "math.tan":
            # tan(x) = sin(x) / cos(x) with the hardware intrinsics, not the
            # series above.  A float32 reduction puts an absolute error of
            # about 1e-7 on r = x - k*pi/2, so near a pole (|r| ~ 1e-6) the
            # relative error of tan reaches ~1e-1 and no elementwise 1e-3
            # tolerance can hold: 1M randn samples always contain such a
            # point.  tanf escapes this only because its reduction keeps the
            # argument in extended precision.  Sin+Cos costs 48.9 us here
            # (still 66x faster than the per-element scalar helper), which
            # does not clear the PyTorch gate, so this stays a correctness
            # path rather than a win.
            replacements[operation.results[0].name] = emit(
                "arith.div",
                (
                    emit("math.sin", (source,), dtype, shape),
                    emit("math.cos", (source,), dtype, shape),
                ),
                dtype,
                shape,
            )
            continue

        one, zero = literal(1.0), literal(0.0)
        square = emit("arith.mul", (source, source), dtype, shape)
        residual = emit("arith.sub", (one, square), dtype, shape)
        root = emit("math.sqrt", (residual,), dtype, shape)
        denominator = emit("arith.add", (one, root), dtype, shape)
        # asin(x) = 2 * atan(x / (1 + sqrt(1 - x^2)).  The reduced argument
        # stays inside |arg| <= tan(pi/8) for |x| <= 1 and the half-angle
        # form keeps it stable at the endpoints.  |x| > 1 leaves sqrt of a
        # negative residual as NaN, which matches PyTorch's out-of-domain
        # behaviour, so no clamp is needed.
        reduced = emit("arith.div", (source, denominator), dtype, shape)

        magnitude = emit("math.abs", (reduced,), dtype, shape)
        wide = emit("cmp.gt", (magnitude, literal(0.35)), "bool", shape)
        # tan(atan(|v|) - pi/6) = (sqrt3*|v| - 1) / (sqrt3 + |v|) maps
        # |v| in (0.35, 1] onto |arg| < 0.268, so one polynomial serves
        # both branches after the select.
        numerator = emit(
            "arith.sub",
            (emit("arith.mul", (literal(_ASCENDC_SQRT3), magnitude), dtype, shape), one),
            dtype,
            shape,
        )
        quotient = emit(
            "arith.div",
            (
                numerator,
                emit("arith.add", (literal(_ASCENDC_SQRT3), magnitude), dtype, shape),
            ),
            dtype,
            shape,
        )
        argument = emit("select.where", (wide, quotient, magnitude), dtype, shape)
        polynomial = atan_poly(argument, dtype, shape)
        shifted = emit(
            "arith.add", (literal(_ASCENDC_PI_6), polynomial), dtype, shape
        )
        base = emit("select.where", (wide, shifted, polynomial), dtype, shape)
        negative = emit("cmp.lt", (reduced, zero), "bool", shape)
        signed = emit(
            "select.where",
            (negative, emit("arith.neg", (base,), dtype, shape), base),
            dtype,
            shape,
        )
        doubled = emit("arith.mul", (literal(2.0), signed), dtype, shape)

        if operation.opcode == "math.acos":
            # acos(x) = pi/2 - 2*atan(v) = -(2*atan(v) - pi/2).
            replacements[operation.results[0].name] = emit(
                "arith.neg",
                (emit("arith.sub", (doubled, literal(_ASCENDC_PI_2)), dtype, shape),),
                dtype,
                shape,
            )
        else:
            replacements[operation.results[0].name] = doubled

    if not replacements:
        return program

    rewritten = operations

    # Emit the chain right where the call was, then point every consumer at
    # the replacement value; the original results become dead.
    final: list[ssa.Operation] = []
    pending = list(created)

    for operation in rewritten:
        replacement = (
            replacements.get(operation.results[0].name)
            if operation.results
            else None
        )

        if operation.opcode in _ASCENDC_VECTOR_MATH_FALLBACKS and replacement is not None:
            final.extend(pending)
            pending = []
            continue

        final.append(operation)

    final.extend(pending)

    def rename(name):
        seen = {name}
        current = name

        while current in replacements:
            current = replacements[current]

            if current in seen:
                break

            seen.add(current)
        return current

    def remap(operation):
        if not operation.operands:
            return operation

        operands = tuple(rename(operand) for operand in operation.operands)

        if operands == operation.operands:
            return operation
        return ssa.Operation(
            opcode=operation.opcode,
            operands=operands,
            results=operation.results,
            attrs=dict(operation.attrs),
            regions=operation.regions,
        )

    block = ssa.Block(
        name=program.blocks[0].name,
        args=program.blocks[0].args,
        operations=tuple(remap(operation) for operation in final),
    )

    return replace(
        program,
        outputs=tuple(
            ssa.Value(name=rename(value.name), type=value.type)
            for value in program.outputs
        ),
        blocks=(block,),
        metadata={**dict(program.metadata), "pass_trace": (*program.metadata.get("pass_trace", ()), "ascendc.vector_math")},
    )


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


def _use_arg_block() -> bool:
    """Whether pointer arguments travel through a device-side argument block."""

    return os.environ.get("NINETOOTHED_ASCENDC_ARG_BLOCK", "0") != "0"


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

    if kernel.ssa is not None:
        kernel = replace(kernel, ssa=_lower_vector_math(kernel.ssa))

    return common.emit(kernel, TARGET)
