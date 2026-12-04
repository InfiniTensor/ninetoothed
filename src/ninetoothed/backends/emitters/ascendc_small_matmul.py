"""Lower small dense FP16 dot, bias and activation graphs to a single AIV launch."""

from ninetoothed.backends.emitters.ascendc_row_graph import RowInstructions
from ninetoothed.backends.emitters.expressions import normalize_dtype
from ninetoothed.backends.emitters.memory_guard import dense_staging_memory_guard


def _match_graph(context):
    program = context.kernel.ssa
    if program is None or len(program.blocks) != 1 or len(context.outputs) != 1:
        return None
    operations = tuple(
        op for op in program.blocks[0].operations if op.opcode != "dtype.constant"
    )
    if len(operations) < 8:
        return None
    zero, start, limit, step, loop, *post_dot, cast, store = operations
    if (
        tuple(op.opcode for op in (zero, start, limit, step, loop, cast, store))
        != (
            "tensor.zeros",
            "arith.constant",
            "shape.dim",
            "arith.constant",
            "scf.for",
            "tensor.cast",
            "mem.store",
        )
        or start.attrs.get("value") != 0
        or step.attrs.get("value") != 1
        or limit.attrs.get("dim") != 0
        or limit.attrs.get("source")
        or len(loop.regions) != 1
        or len(loop.results) != 1
    ):
        return None

    zero_value, start_value, limit_value, step_value = (
        op.results[0] for op in operations[:4]
    )
    if normalize_dtype(zero_value.type.dtype) != "float32" or loop.operands != (
        start_value.name,
        limit_value.name,
        step_value.name,
        zero_value.name,
    ):
        return None

    # Keep the exact accumulator chain. Specialization may leave a same-dtype
    # conversion at the loop yield.
    body = loop.regions[0].operations
    if len(body) not in (5, 6):
        return None
    left, right, dot, accumulate, *conversion, yield_op = body
    induction = loop.attrs.get("induction")
    carried = loop.attrs.get("iter_args", ())
    if (
        len(carried) != 1
        or left.opcode != "tensor.extract"
        or right.opcode != "tensor.extract"
        or len(left.operands) != 2
        or len(right.operands) != 2
        or left.operands[1] != induction
        or right.operands[1] != induction
        or any(
            op.attrs.get("source") or op.attrs.get("subscript") != "(_index_0,)"
            for op in (left, right)
        )
        or limit.operands != left.operands[:1]
        or dot.opcode != "linalg.dot"
        or dot.operands != (left.results[0].name, right.results[0].name)
        or normalize_dtype(dot.results[0].type.dtype) != "float32"
        or accumulate.opcode != "arith.add"
        or accumulate.operands != (carried[0].get("block_arg"), dot.results[0].name)
        or yield_op.opcode != "scf.yield"
    ):
        return None

    accumulator = accumulate.results[0]
    if normalize_dtype(accumulator.type.dtype) != "float32":
        return None
    if conversion:
        (convert,) = conversion
        if (
            convert.opcode not in {"tensor.cast", "arith.cast"}
            or convert.operands[:1] != (accumulator.name,)
            or normalize_dtype(convert.results[0].type.dtype) != "float32"
        ):
            return None
        accumulator = convert.results[0]

    a, b = left.operands[0], right.operands[0]
    out = context.outputs[0]
    dot_value = loop.results[0].name
    tile_shape = tuple(map(str, loop.results[0].type.shape))
    rounded_bias = post_dot[0].opcode == "tensor.cast"
    if rounded_bias:
        convert, *post_dot = post_dot
        if (
            convert.operands[:1] != (dot_value,)
            or normalize_dtype(convert.results[0].type.dtype) != "float16"
            or not post_dot
        ):
            return None
        dot_value = convert.results[0].name

    bias_add, *epilogue = post_dot
    if (
        yield_op.operands != (accumulator.name,)
        or bias_add.opcode != "arith.add"
        or len(bias_add.operands) != 2
        or dot_value not in bias_add.operands
        or normalize_dtype(bias_add.results[0].type.dtype)
        != ("float16" if rounded_bias else "float32")
        or normalize_dtype(cast.results[0].type.dtype) != "float16"
        or store.operands != (cast.results[0].name, out)
    ):
        return None
    bias = next((name for name in bias_add.operands if name != dot_value), None)
    if len({a, b, bias, out}) != 4 or set(context.variables) != {a, b, bias}:
        return None
    if any(
        op.regions
        or len(op.results) != 1
        or tuple(map(str, op.results[0].type.shape)) not in ((), tile_shape)
        for op in epilogue
    ):
        return None

    return (
        a,
        b,
        bias,
        out,
        rounded_bias,
        tile_shape,
        bias_add.results[0].name,
        epilogue,
        cast.operands[0],
    )


def render_small_matmul(context, gm):
    """Render a vector kernel for a proven single-tile FP16 addmm graph."""
    matched = _match_graph(context)
    if matched is None:
        return None
    a, b, bias, out, rounded_bias, tile_shape, bias_value, epilogue, result = matched
    names = (a, b, bias, out)
    if any(name not in gm for name in names):
        return None

    tensors = {name: context.tensors[name] for name in names}
    shapes = {
        name: tuple(map(str, tensor.source_shape)) for name, tensor in tensors.items()
    }
    sizes = {"16", "32", "64"}
    if any(normalize_dtype(tensor.dtype) != "float16" for tensor in tensors.values()):
        return None
    batched = len(shapes[a]) == len(shapes[b]) == 3
    if batched:
        batch, m, inner = shapes[a]
        _, _, n = shapes[b]
        if (
            not batch.isdecimal()
            or inner not in sizes
            or shapes[b] != (batch, inner, n)
        ):
            return None
        k = str(int(batch) * int(inner))
        if k not in sizes | {"128"}:
            return None
    elif len(shapes[a]) == len(shapes[b]) == 2:
        m, inner = shapes[a]
        _, n = shapes[b]
        batch, k = "1", inner
        if inner not in sizes | {"1"} or shapes[b] != (inner, n):
            return None
    else:
        return None
    if m not in sizes or n not in sizes:
        return None
    if shapes[bias] != (m, n) or shapes[out] != (m, n):
        return None
    if tuple(map(str, context.outer_axes)) != ("1", "1"):
        return None

    import sympy

    i, j = sympy.symbols("value_0 value_1", integer=True)
    symbols = {"outer_index": 0, "extract_0_0": 0, "value_0": i, "value_1": j}
    layouts = {name: (("tile",), (i, j), shapes[out]) for name in (bias, out)}
    if batched:
        prefix = ("expand", "flatten")
        suffix = ("squeeze", "tile")
        width = int(inner)
        layouts[a] = (
            prefix + ("permute",) + suffix,
            (j // width, i, j % width),
            (m, k),
        )
        layouts[b] = (prefix + suffix, (i // width, i % width, j), (k, n))
    else:
        for name in (a, b):
            layouts[name] = (("expand", "squeeze", "tile"), (i, j), shapes[name])
    for name, tensor in tensors.items():
        attrs = tensor.attrs or {}
        templates = attrs.get("access_templates", ())
        operations = tuple(attrs.get("layout_operations", ()))
        tile_shapes = attrs.get("dtype_shapes", ())
        storage_shape = tile_shapes[-1] if tile_shapes else ()
        layout, expected, logical_shape = layouts[name]
        if (
            attrs.get("custom_tiling")
            or len(templates) != 1
            or operations != layout
            or len(storage_shape) != 2
            or any(
                not str(tile).isdecimal()
                or not int(dim) <= int(tile) <= max(64, int(dim))
                for tile, dim in zip(storage_shape, logical_shape)
            )
        ):
            return None
        if name in (a, b):
            if tuple(map(str, attrs.get("application_shape", ()))) != ("1",):
                return None
            if attrs.get("other") not in (None, 0, "0", "0.0"):
                return None
        try:
            offsets = tuple(
                sympy.sympify(str(offset), locals=symbols)
                for offset in templates[0].get("offsets", ())
            )
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return None
        if offsets != expected:
            return None

    guard = dense_staging_memory_guard(context, (a, b, bias), (out,))
    if guard == "false":
        return None
    rows, columns, depth = int(m), int(n), int(k)
    elements = 128 if not epilogue and batch == "1" and columns == depth == 32 else 64
    rows_per_tile = elements // columns
    instructions = RowInstructions(
        epilogue, columns, tile_shape, {bias_value: ("tile", "sum")}
    )
    try:
        instructions.render(epilogue)
        kind, final = instructions.values[result]
    except (ArithmeticError, KeyError, TypeError, ValueError):
        return None
    if kind != "tile":
        return None

    offset = 0
    buffers = []

    def allocate(name, element, count):
        nonlocal offset
        width = {"half": 2, "float": 4, "uint8_t": 1}[element]
        buffers.append(
            f"AscendC::LocalTensor<{element}> {name}(AscendC::TPosition::VECCALC, {offset}, {count});"
        )
        offset += (width * count + 31) // 32 * 32

    for name in ("left", "right", "bias", "output"):
        count = {"left": rows_per_tile * depth, "right": depth * columns}.get(
            name, elements
        )
        allocate(name, "half", count)
    allocate("right_t", "half", depth * columns)
    allocate("af", "float", rows_per_tile * depth)
    allocate("products", "float", min(depth, 64) * columns)
    allocate("bf", "float", depth * columns)
    allocate("cf", "float", elements)
    allocate("sum", "float", elements)
    allocate("tail", "float", columns)
    scratch = {
        "tile": ("float", elements),
        "mask": ("uint8_t", elements // 8),
        "erf": ("uint8_t", 3 * elements * 4),
    }
    for kind, names in instructions.slots.items():
        for name in names:
            allocate(name, *scratch[kind])
    if offset > 168 * 1024:
        return None

    cast_sum_to_half = (
        """
    AscendC::Cast(output, sum, AscendC::RoundMode::CAST_RINT, nt_elements);
    AscendC::Cast(sum, output, AscendC::RoundMode::CAST_NONE, nt_elements);
"""
        if rounded_bias
        else ""
    )
    # The DMA schedule covers the physical output, even when the DSL tile
    # includes padding. The scalar fallback retains its own logical domain.
    context.scheduled_metadata["ascendc_vector_tile"] = elements
    context.scheduled_metadata["ascendc_vector_total"] = rows * columns
    alignment = " && ".join(
        f"((uintptr_t){gm[name]} % 32ULL) == 0" for name in (a, b, bias)
    )
    return f"""if (({guard}) && ({alignment}) && ((uintptr_t){gm[out]} % 128ULL) == 0) {{
    constexpr int M = {m}, N = {n}, K = {k};
    constexpr int batch = {batch}, inner = {inner};
    constexpr int dot_width = K > 64 ? 64 : K;
    constexpr int nt_elements = {elements};
    constexpr int nt_mask_elements = nt_elements;
    constexpr int ROWS = nt_elements / N;
    const int block = (int)GetBlockIdx();
    const int blocks = (int)GetBlockNum();
    const int begin = block * ROWS;
    const int stride = blocks * ROWS;
    if (block >= blocks || begin >= M) {{ return; }}
    AscendC::InitSocState();
    {chr(10).join(buffers)}
    AscendC::GlobalTensor<half> left_g, right_g, bias_g, output_g;
    left_g.SetGlobalBuffer((__gm__ half*){gm[a]}, M * K);
    right_g.SetGlobalBuffer((__gm__ half*){gm[b]}, K * N);
    bias_g.SetGlobalBuffer((__gm__ half*){gm[bias]}, M * N);
    output_g.SetGlobalBuffer((__gm__ half*){gm[out]}, M * N);
    for (int first = begin; first < M; first += stride) {{
        if (first == begin) {{
            AscendC::DataCopy(right, right_g, K * N);
        }}
        if constexpr (K == 1) {{
            AscendC::DataCopyPad(left, left_g[first],
                                AscendC::DataCopyExtParams{{1, ROWS * sizeof(half), 0, 0, 0}},
                                AscendC::DataCopyPadExtParams<half>{{false, 0, 0, (half)0}});
        }} else if constexpr (batch > 1) {{
            constexpr int blocks_per_batch = inner * sizeof(half) / 32;
            for (int row = 0; row < ROWS; ++row) {{
                AscendC::DataCopy(left[row * K], left_g[(first + row) * inner],
                                  AscendC::DataCopyParams(batch, blocks_per_batch,
                                                          (M - 1) * blocks_per_batch, 0));
            }}
        }} else {{
            AscendC::DataCopy(left, left_g[first * K], ROWS * K);
        }}
        AscendC::DataCopy(bias, bias_g[first * N], ROWS * N);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if (first == begin) {{
            if constexpr (K == 1) {{
                AscendC::Cast(bf, right, AscendC::RoundMode::CAST_NONE, N);
            }} else {{
                const uint64_t src_base = (uint64_t)right.GetPhyAddr();
                const uint64_t dst_base = (uint64_t)right_t.GetPhyAddr();
                #pragma unroll
                for (int col = 0; col < N; col += 16) {{
                    uint64_t src[16], dst[16];
                    #pragma unroll
                    for (int lane = 0; lane < 16; ++lane) {{
                        src[lane] = src_base + (lane * N + col) * sizeof(half);
                        dst[lane] = dst_base + (col + lane) * K * sizeof(half);
                    }}
                    AscendC::TransDataTo5HD<half>(dst, src, AscendC::TransDataTo5HDParams(
                        false, false, K / 16, K == 16 ? 0 : 1, K == 16 ? 0 : N));
                }}
                AscendC::Cast(bf, right_t, AscendC::RoundMode::CAST_NONE, K * N);
            }}
        }}
        AscendC::Cast(cf, bias, AscendC::RoundMode::CAST_NONE, ROWS * N);
        if constexpr (K == 1) {{
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            for (int row = 0; row < ROWS; ++row) {{
                AscendC::Muls(sum[row * N], bf, (float)left.GetValue(row), N);
            }}
        }} else {{
            AscendC::Cast(af, left, AscendC::RoundMode::CAST_NONE, ROWS * K);
            const AscendC::BinaryRepeatParams repeat(1, 1, 1, dot_width / 8, K / 8, 0);
            for (int row = 0; row < ROWS; ++row) {{
                AscendC::Mul(products, bf, af[row * K], (uint64_t)dot_width, N, repeat);
                AscendC::WholeReduceSum(sum[row * N], products, dot_width, N, 1, 1, dot_width / 8);
                if constexpr (K > 64) {{
                    AscendC::Mul(products, bf[64], af[row * K + 64], (uint64_t)64, N, repeat);
                    AscendC::WholeReduceSum(tail, products, 64, N, 1, 1, 8);
                    AscendC::Add(sum[row * N], sum[row * N], tail, N);
                }}
            }}
        }}
        {cast_sum_to_half}
        AscendC::Add(sum, sum, cf, nt_elements);
        {cast_sum_to_half}
        {chr(10).join(instructions.lines)}
        AscendC::Cast(output, {final}, AscendC::RoundMode::CAST_RINT, nt_elements);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(output_g[first * N], output, ROWS * N);
        AscendC::PipeBarrier<PIPE_ALL>();
    }}
}} else {{
SMALL_MATMUL_FALLBACK
}}"""
