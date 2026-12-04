"""Lower dense short-row FP32 graphs with reductions and broadcasts."""

from collections import Counter, defaultdict
from math import isfinite

from ninetoothed.backends.emitters.expressions import normalize_dtype
from ninetoothed.backends.emitters.memory_guard import dense_staging_memory_guard

_BINARY = {
    "arith.add": "Add",
    "arith.sub": "Sub",
    "arith.mul": "Mul",
    "arith.div": "Div",
    "arith.truediv": "Div",
    "arith.maximum": "Max",
    "arith.minimum": "Min",
}
_SCALAR = {"Add": "Adds", "Mul": "Muls", "Max": "Maxs", "Min": "Mins"}
_UNARY = {
    "math.exp": "Exp",
    "math.log": "Ln",
    "math.sqrt": "Sqrt",
}
_CMP = {
    "cmp.lt": "LT",
    "cmp.le": "LE",
    "cmp.gt": "GT",
    "cmp.ge": "GE",
    "cmp.eq": "EQ",
    "cmp.ne": "NE",
}


def _input_layouts(context, gm, output, width, rows):
    import sympy

    row, lane, col = sympy.symbols("outer_index value_0 value_1", integer=True)
    symbols = {str(symbol): symbol for symbol in (row, lane, col)}
    layouts = {}
    for name in (*context.variables, output):
        info = context.tensors[name]
        attrs = info.attrs or {}
        shape = tuple(map(str, info.source_shape))
        if (
            name not in gm
            or normalize_dtype(info.dtype) != "float32"
            or tuple(map(str, attrs.get("application_shape", ()))) != ("1", str(width))
            or attrs.get("custom_tiling")
        ):
            return None
        templates = attrs.get("access_templates", ())
        if len(templates) != 1:
            return None
        layout = tuple(attrs.get("layout_operations", ()))
        if shape == (rows, str(width)) and layout == ("tile",):
            kind, expected = "tile", (row + lane, col)
        elif (
            name != output
            and shape == (str(width),)
            and layout == ("_slice_dim", "expand", "tile", "unsqueeze")
        ):
            kind, expected = "column", (col,)
        else:
            return None
        try:
            offsets = tuple(
                sympy.sympify(str(x), locals=symbols) for x in templates[0]["offsets"]
            )
        except (KeyError, TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return None
        if offsets != expected:
            return None
        layouts[name] = kind
    return layouts


class RowInstructions:
    def __init__(self, operations, width, tile_shape, inputs, output=None):
        self.width = width
        self.tile_shape = tile_shape
        self.output = output
        self.lines = []
        self.aliases = {}
        self.refs = Counter()
        for op in operations:
            if op.opcode == "tensor.view" and len(op.operands) == len(op.results) == 1:
                source = op.operands[0]
                self.aliases[op.results[0].name] = self.aliases.get(source, source)
            else:
                self.refs.update(self.aliases.get(ref, ref) for ref in op.operands)
        self.slots = defaultdict(list)
        self.free = defaultdict(list)
        self.values = dict(inputs)
        self.owned = {}

    def emit(self, call, *args):
        self.lines.append(f"AscendC::{call}({', '.join(map(str, args))});")

    def allocate(self, kind, name=None):
        if self.free[kind]:
            slot = self.free[kind].pop()
        else:
            slot = f"ub_{kind}_{len(self.slots[kind])}"
            self.slots[kind].append(slot)
        if name is not None:
            self.owned[name] = (kind, slot)
        return slot

    def release(self, name):
        name = self.aliases.get(name, name)
        self.refs[name] -= 1
        if self.refs[name] == 0 and name in self.owned:
            kind, slot = self.owned.pop(name)
            self.free[kind].append(slot)

    def buffers(self, sizes):
        declarations = []
        for kind, names in self.slots.items():
            length = (sizes[kind] + 31) // 32 * 32
            element = "uint8_t" if kind in {"mask", "erf"} else "float"
            for name in names:
                declarations.extend(
                    (
                        f"AscendC::TBuf<AscendC::TPosition::VECCALC> buffer_{name};",
                        f"pipe.InitBuffer(buffer_{name}, {length});",
                        f"auto {name} = buffer_{name}.Get<{element}>();",
                    )
                )
        return declarations

    def binary(self, op, kind, dst, left, right):
        lk, a = left
        rk, b = right
        count = "nt_elements" if kind == "tile" else "nt_padded"
        if lk == "scalar" and op in _SCALAR:
            lk, rk, a, b = rk, lk, b, a
        if lk == kind and rk == "scalar" and op in _SCALAR:
            self.emit(_SCALAR[op], dst, a, b, count)
        elif lk == kind and rk == "scalar" and op == "Sub":
            self.emit("Adds", dst, a, f"-({b})", count)
        elif lk == kind and rk == "scalar" and op == "Div":
            self.emit("Muls", dst, a, f"1.0f / ({b})", count)
        elif lk == rk == kind:
            self.emit(op, dst, a, b, count)
        elif (
            kind == "tile"
            and {lk, rk} <= {"tile", "row", "column"}
            and "tile" in (lk, rk)
        ):
            block_stride = self.width // 8
            repeat = []
            scratch = None
            for operand_kind, operand in ((lk, a), (rk, b)):
                if operand_kind == "row":
                    scratch = self.allocate("broadcast")
                    self.emit(
                        "Brcb",
                        scratch,
                        operand,
                        "nt_padded / 8",
                        "AscendC::BrcbRepeatParams(1, 8)",
                    )
                    repeat.append((scratch, 0, 1))
                else:
                    repeat.append(
                        (operand, 1, block_stride if operand_kind == "tile" else 0)
                    )
            (a, a_block, a_repeat), (b, b_block, b_repeat) = repeat
            params = f"AscendC::BinaryRepeatParams(1, {a_block}, {b_block}, {block_stride}, {a_repeat}, {b_repeat})"
            self.emit(op, dst, a, b, f"(uint64_t){self.width}", "nt_rows", params)
            if scratch is not None:
                self.free["broadcast"].append(scratch)
        elif lk == "scalar" and rk == kind:
            self.emit("Duplicate", dst, a, count)
            self.emit(op, dst, dst, b, count)
        else:
            raise ValueError("Unsupported binary row broadcast")

    def render(self, operations):
        for op in operations:
            (value,) = op.results
            name, opcode = value.name, op.opcode
            shape = tuple(map(str, value.type.shape))
            float_type = normalize_dtype(value.type.dtype) in (None, "float32")
            if opcode == "arith.constant" and not shape:
                number = float(op.attrs["value"])
                if not isfinite(number):
                    raise ValueError("Non-finite row literal")
                self.values[name] = ("scalar", f"{number!r}f")
                continue
            if opcode == "tensor.view":
                if op.attrs.get("subscript") != "(:, None)" or op.attrs.get("source"):
                    raise ValueError("Unsupported row view")
                (source,) = op.operands
                kind, slot = self.values[source]
                if kind != "row" or shape != ("1", "1"):
                    raise ValueError("Unsupported row reshape")
                self.values[name] = (kind, slot)
                continue
            if shape == self.tile_shape:
                kind = "tile"
            elif shape in (("1",), ("1", "1")):
                kind = "row"
            else:
                raise ValueError("Unsupported row graph shape")
            if opcode in _CMP:
                if kind != "tile" or normalize_dtype(value.type.dtype) != "bool":
                    raise ValueError("Unsupported row mask")
                kind = "mask"
            elif not float_type:
                raise ValueError("Expected FP32 row arithmetic")

            operands = tuple(self.values[ref] for ref in op.operands)
            dst = (
                "nt_result"
                if name == self.output and kind == "tile"
                else self.allocate(kind, name)
            )
            count = "nt_elements" if kind == "tile" else "nt_padded"
            if opcode in _BINARY and len(operands) == 2:
                self.binary(_BINARY[opcode], kind, dst, *operands)
            elif opcode in _UNARY and len(operands) == 1 and operands[0][0] == kind:
                self.emit(_UNARY[opcode], dst, operands[0][1], count)
            elif opcode == "math.erf" and kind == "tile" and operands[0][0] == kind:
                # The CANN FP32 overload uses three float work arrays. Reuse
                # them between Erf calls and restore NaNs that clipping can lose.
                scratch = self.allocate("erf")
                mask = self.allocate("mask")
                source = operands[0][1]
                self.emit("Erf<float, false>", dst, source, scratch, count)
                self.emit(
                    "Compare", mask, source, source, "CMPMODE::EQ", "nt_mask_elements"
                )
                self.emit(
                    "Select",
                    dst,
                    mask,
                    dst,
                    source,
                    "AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE",
                    "nt_mask_elements",
                )
                self.free["erf"].append(scratch)
                self.free["mask"].append(mask)
            elif (
                opcode == "math.rsqrt" and len(operands) == 1 and operands[0][0] == kind
            ):
                root = self.allocate(kind)
                self.emit("Sqrt", root, operands[0][1], count)
                self.emit("Duplicate", dst, "1.0f", count)
                self.emit("Div", dst, dst, root, count)
                self.free[kind].append(root)
            elif (
                opcode == "arith.neg" and len(operands) == 1 and operands[0][0] == kind
            ):
                self.emit("Muls", dst, operands[0][1], "-1.0f", count)
            elif (
                opcode == "reduce.sum"
                and kind == "row"
                and str(op.attrs.get("axis")) == "1"
            ):
                ((source_kind, source),) = operands
                if source_kind != "tile":
                    raise ValueError("Row reduction requires a dense tile")
                self.emit(
                    "WholeReduceSum",
                    dst,
                    source,
                    self.width,
                    "nt_rows",
                    1,
                    1,
                    self.width // 8,
                )
            elif opcode in _CMP:
                (lk, a), (rk, b) = operands
                mode = _CMP[opcode]
                if lk == "tile" and rk in {"scalar", "tile"}:
                    self.emit(
                        "Compares" if rk == "scalar" else "Compare",
                        dst,
                        a,
                        b,
                        f"CMPMODE::{mode}",
                        "nt_mask_elements",
                    )
                else:
                    raise ValueError("Unsupported row comparison")
            elif opcode == "select.where" and kind == "tile":
                (mk, mask), (ak, a), (bk, b) = operands
                if (
                    mk != "mask"
                    or ak not in {"tile", "scalar"}
                    or bk not in {"tile", "scalar"}
                ):
                    raise ValueError("Unsupported row selection")
                temporary = []
                for tag, value in ((ak, a), (bk, b)):
                    if tag == "scalar":
                        slot = self.allocate("tile")
                        self.emit("Duplicate", slot, value, "nt_elements")
                        temporary.append(slot)
                    else:
                        temporary.append(value)
                self.emit(
                    "Select",
                    dst,
                    mask,
                    *temporary,
                    "AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE",
                    "nt_mask_elements",
                )
                for tag, slot in zip((ak, bk), temporary):
                    if tag == "scalar":
                        self.free["tile"].append(slot)
            else:
                raise ValueError("Unsupported row graph operation")
            self.values[name] = (kind, dst)
            for source in op.operands:
                self.release(source)


def render_row_graph(context, gm):
    """Render a batched vector schedule for short-row reduction graphs."""
    program = context.kernel.ssa
    if program is None or len(program.blocks) != 1 or len(context.outputs) != 1:
        return None
    operations = program.blocks[0].operations
    if not any(op.opcode == "reduce.sum" for op in operations) or any(
        op.regions for op in operations
    ):
        return None
    output = context.outputs[0]
    store = operations[-1]
    if store.opcode != "mem.store" or store.operands[1:] != (output,):
        return None
    if any(len(op.results) != 1 for op in operations[:-1]):
        return None
    shape = tuple(map(str, context.tensors[output].source_shape))
    if len(shape) != 2 or not shape[0].isdecimal() or shape[1] not in {"8", "16", "32", "64"}:
        return None
    rows, width = shape[0], int(shape[1])
    if tuple(map(str, context.axes)) != ("1", str(width)) or tuple(
        map(str, context.outer_axes)
    ) != (rows, "1"):
        return None
    layouts = _input_layouts(context, gm, output, width, rows)
    if layouts is None or len(layouts) > 5:
        return None
    del layouts[output]
    guard = dense_staging_memory_guard(context, tuple(layouts), (output,))
    if guard == "false":
        return None
    alignment = " && ".join(
        f"((uintptr_t){gm[name]} % 32ULL) == 0" for name in (*layouts, output)
    )
    inputs = {
        name: (kind, f"arg_{index}")
        for index, (name, kind) in enumerate(layouts.items())
    }
    inputs.update(
        {
            name: ("scalar", f"(float)({name})")
            for name, info in context.tensors.items()
            if name in context.shape_params and info.ndim == 0
        }
    )
    instructions = RowInstructions(
        operations, width, ("1", str(width)), inputs, store.operands[0]
    )
    try:
        instructions.render(operations[:-1])
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return None
    if instructions.values.get(store.operands[0]) != ("tile", "nt_result"):
        return None

    # At most 255 reduction repeats and enough UB for all live ranges.
    bytes_per_row = (1 + sum(kind == "tile" for kind in layouts.values())) * width * 4
    size_by_kind = {
        "tile": width * 4,
        "row": 4,
        "mask": width // 8,
        "broadcast": 32,
        "erf": 3 * width * 4,
    }
    bytes_per_row += sum(
        size_by_kind[kind] * len(names) for kind, names in instructions.slots.items()
    )
    constant_bytes = sum(kind == "column" for kind in layouts.values()) * width * 4
    batch = min(248, (168 * 1024 - constant_bytes) // bytes_per_row) // 8 * 8
    if batch < 8:
        return None

    declarations, prepare, load, cleanup = [], [], [], []
    for index, (name, kind) in enumerate(layouts.items()):
        elements = width * batch if kind == "tile" else width
        declarations.extend(
            (
                f"AscendC::TQue<AscendC::TPosition::VECIN, 1> nt_q_{index};",
                f"pipe.InitBuffer(nt_q_{index}, 1, {elements * 4});",
                f"AscendC::GlobalTensor<float> nt_g_{index};",
                f"nt_g_{index}.SetGlobalBuffer((__gm__ float*){gm[name]}, {rows}LL * {width});"
                if kind == "tile"
                else f"nt_g_{index}.SetGlobalBuffer((__gm__ float*){gm[name]}, {width});",
            )
        )
        if kind == "tile":
            load.extend(
                (
                    f"auto arg_{index} = nt_q_{index}.AllocTensor<float>();",
                    f"AscendC::DataCopy(arg_{index}, nt_g_{index}[row * {width}], nt_elements);",
                    f"nt_q_{index}.EnQue(arg_{index});",
                    f"arg_{index} = nt_q_{index}.DeQue<float>();",
                )
            )
            cleanup.append(f"nt_q_{index}.FreeTensor(arg_{index});")
        else:
            prepare.extend(
                (
                    f"auto arg_{index} = nt_q_{index}.AllocTensor<float>();",
                    f"AscendC::DataCopy(arg_{index}, nt_g_{index}, {width});",
                    f"nt_q_{index}.EnQue(arg_{index});",
                    f"arg_{index} = nt_q_{index}.DeQue<float>();",
                )
            )
    declarations.extend(
        instructions.buffers(
            {kind: batch * size for kind, size in size_by_kind.items()}
        )
    )

    context.scheduled_metadata["ascendc_vector_tile"] = width * 8
    return f"""if (({guard}) && ({alignment})) {{
    const int64_t blocks = GetBlockNum();
    const int64_t block = GetBlockIdx();
    const int64_t chunk = ({rows}LL + blocks - 1) / blocks;
    const int64_t begin = block * chunk;
    const int64_t end = begin + chunk < {rows}LL ? begin + chunk : {rows}LL;
    if (begin >= end) {{ return; }}
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> nt_out;
    pipe.InitBuffer(nt_out, 1, {batch * width * 4});
    AscendC::GlobalTensor<float> nt_g_out;
    nt_g_out.SetGlobalBuffer((__gm__ float*){gm[output]}, {rows}LL * {width});
    {chr(10).join(declarations)}
    {chr(10).join(prepare)}
    for (int64_t row = begin; row < end; row += {batch}) {{
        const int32_t nt_rows = end - row < {batch} ? (int32_t)(end - row) : {batch};
        const int32_t nt_padded = (nt_rows + 7) / 8 * 8;
        const int32_t nt_elements = nt_rows * {width};
        const int32_t nt_mask_elements = (nt_elements + 63) / 64 * 64;
        {chr(10).join(load)}
        auto nt_result = nt_out.AllocTensor<float>();
        {chr(10).join(instructions.lines)}
        nt_out.EnQue(nt_result);
        nt_result = nt_out.DeQue<float>();
        AscendC::DataCopy(nt_g_out[row * {width}], nt_result, nt_elements);
        nt_out.FreeTensor(nt_result);
        {chr(10).join(cleanup)}
    }}
    {chr(10).join(f"nt_q_{index}.FreeTensor(arg_{index});" for index, kind in enumerate(layouts.values()) if kind == "column")}
}} else {{
ROW_GRAPH_FALLBACK
}}"""


def render_row_dot(context, gm, total):
    """Lower dense short matrix-vector products with a row bias."""
    program = context.kernel.ssa
    if program is None or len(program.blocks) != 1:
        return None
    operations = program.blocks[0].operations
    if tuple(op.opcode for op in operations) != (
        "arith.mul",
        "reduce.sum",
        "arith.add",
        "mem.store",
    ):
        return None
    mul, reduce, add, store = operations
    if (
        len(mul.operands) != 2
        or len(add.operands) != 2
        or len(store.operands) != 2
        or reduce.operands != (mul.results[0].name,)
        or reduce.attrs.get("axis") != 1
        or reduce.results[0].name not in add.operands
        or store.operands[0] != add.results[0].name
    ):
        return None
    left, right = mul.operands
    bias = next((name for name in add.operands if name != reduce.results[0].name), None)
    target = store.operands[1]
    if (
        len({left, right, bias, target}) != 4
        or set(context.variables) != {left, right, bias}
        or context.outputs != (target,)
        or any(name not in gm for name in (*context.variables, target))
    ):
        return None

    shapes = {
        name: tuple(map(str, context.tensors[name].source_shape))
        for name in (left, right, bias, target)
    }
    if len(shapes[left]) == 1:
        left, right = right, left
    if len(shapes[left]) != 2:
        return None
    rows, width = shapes[left]
    if (
        not rows.isdecimal()
        or int(rows) < 8
        or int(rows) % 8
        or width not in {"16", "32", "64"}
        or shapes[right] != (width,)
        or shapes[bias] != (rows,)
        or shapes[target] != (rows,)
        or tuple(map(str, context.axes)) != ("1",)
        or tuple(map(str, context.outer_axes)) != (rows,)
    ):
        return None

    import sympy

    row, lane, col = sympy.symbols("outer_index value_0 value_1", integer=True)
    symbols = {str(symbol): symbol for symbol in (row, lane, col)}
    for name, app_shape, expected in (
        (left, ("1", width), (row + lane, col)),
        (right, ("1", width), (col,)),
        (bias, ("1",), (row + lane,)),
        (target, ("1",), (row + lane,)),
    ):
        info = context.tensors[name]
        attrs = info.attrs or {}
        templates = attrs.get("access_templates", ())
        if (
            normalize_dtype(info.dtype) != "float32"
            or attrs.get("custom_tiling")
            or tuple(map(str, attrs.get("application_shape", ()))) != app_shape
            or len(templates) != 1
        ):
            return None
        try:
            offsets = tuple(
                sympy.sympify(str(x), locals=symbols) for x in templates[0]["offsets"]
            )
        except (KeyError, TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return None
        if offsets != expected:
            return None

    guard = dense_staging_memory_guard(context, (left, right, bias), (target,))
    if guard == "false":
        return None
    alignment = " && ".join(
        f"((uintptr_t){gm[name]} % 32ULL) == 0" for name in (left, right, bias, target)
    )
    width = int(width)
    batch = min(248, int(rows))
    context.scheduled_metadata["ascendc_vector_tile"] = 8
    return f"""if (({guard}) && ({alignment}) && ({total}) == {rows}LL) {{
    const int64_t blocks = GetBlockNum();
    const int64_t chunk = (({rows}LL / 8 + blocks - 1) / blocks) * 8;
    const int64_t begin = GetBlockIdx() * chunk;
    const int64_t end = begin + chunk < {rows}LL ? begin + chunk : {rows}LL;
    if (begin >= end) {{ return; }}
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> matrix_q, vector_q, bias_q;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> output_q;
    AscendC::TBuf<AscendC::TPosition::VECCALC> product_buffer;
    pipe.InitBuffer(matrix_q, 1, {batch * width * 4});
    pipe.InitBuffer(vector_q, 1, {width * 4});
    pipe.InitBuffer(bias_q, 1, {batch * 4});
    pipe.InitBuffer(output_q, 1, {batch * 4});
    pipe.InitBuffer(product_buffer, {batch * width * 4});
    AscendC::GlobalTensor<float> matrix, vector, bias, output;
    matrix.SetGlobalBuffer((__gm__ float*){gm[left]}, {rows}LL * {width});
    vector.SetGlobalBuffer((__gm__ float*){gm[right]}, {width});
    bias.SetGlobalBuffer((__gm__ float*){gm[bias]}, {rows});
    output.SetGlobalBuffer((__gm__ float*){gm[target]}, {rows});
    auto product = product_buffer.Get<float>();
    auto x = vector_q.AllocTensor<float>();
    AscendC::DataCopy(x, vector, {width});
    vector_q.EnQue(x);
    x = vector_q.DeQue<float>();
    for (int64_t start = begin; start < end; start += {batch}) {{
        const int32_t count = end - start < {batch} ? end - start : {batch};
        auto a = matrix_q.AllocTensor<float>();
        auto c = bias_q.AllocTensor<float>();
        auto out = output_q.AllocTensor<float>();
        AscendC::DataCopy(a, matrix[start * {width}], count * {width});
        AscendC::DataCopy(c, bias[start], count);
        matrix_q.EnQue(a);
        bias_q.EnQue(c);
        a = matrix_q.DeQue<float>();
        c = bias_q.DeQue<float>();
        AscendC::Mul(product, a, x, (uint64_t){width}, count,
                     AscendC::BinaryRepeatParams(1, 1, 1, {width // 8}, {width // 8}, 0));
        AscendC::WholeReduceSum(out, product, {width}, count, 1, 1, {width // 8});
        AscendC::Add(out, out, c, count);
        output_q.EnQue(out);
        out = output_q.DeQue<float>();
        AscendC::DataCopy(output[start], out, count);
        output_q.FreeTensor(out);
        bias_q.FreeTensor(c);
        matrix_q.FreeTensor(a);
    }}
    vector_q.FreeTensor(x);
}} else {{
ROW_DOT_FALLBACK
}}"""
