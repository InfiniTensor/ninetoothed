"""Recognize and render contiguous short-row FP32 softmax on AscendC."""

from ninetoothed.backends.emitters.expressions import normalize_dtype
from ninetoothed.backends.emitters.memory_guard import dense_staging_memory_guard


def _softmax_input(context, output):
    program = context.kernel.ssa
    if program is None or len(program.blocks) != 1:
        return None

    operations = program.blocks[0].operations
    if any(op.regions for op in operations):
        return None
    stores = [op for op in operations if op.opcode == "mem.store"]
    if len(stores) != 1 or stores[0].operands[1:] != (output,):
        return None

    producers = {value.name: op for op in operations for value in op.results}
    matched = set()

    def operands(value_name, opcode, **attrs):
        op = producers.get(value_name)
        if op is None or op.opcode != opcode:
            raise ValueError
        if any(op.attrs.get(key) != expected for key, expected in attrs.items()):
            raise ValueError
        matched.add(value_name)
        return op.operands

    def unbroadcast(value):
        (row,) = operands(value, "tensor.view", subscript="(:, None)", source=False)
        if tuple(map(str, context.value_types[value].shape)) != ("1", "1"):
            raise ValueError
        return row

    def constant(value_name, expected):
        operands(value_name, "arith.constant", value=expected)

    try:
        stored = stores[0].operands[0]
        division = producers[stored].opcode
        if division not in {"arith.div", "arith.truediv"}:
            return None
        exponential, denominator = operands(stored, division)
        (shifted,) = operands(exponential, "math.exp")
        safe = producers[shifted].opcode == "select.where"
        if safe:
            predicate, neg_inf, shifted = operands(shifted, "select.where")
            compared_maximum, compared_inf = operands(predicate, "cmp.eq")
            constant(neg_inf, "-inf")
            constant(compared_inf, "-inf")
            predicate_maximum = unbroadcast(compared_maximum)
            predicate, one, denominator = operands(denominator, "select.where")
            compared_sum, zero = operands(predicate, "cmp.eq")
            constant(one, 1.0)
            constant(zero, 0.0)
            if compared_sum != denominator:
                return None
        source, maximum = operands(shifted, "arith.sub")
        maximum = unbroadcast(maximum)
        if safe and maximum != predicate_maximum:
            return None
        (max_source,) = operands(maximum, "reduce.max", axis=1)
        (sum_source,) = operands(unbroadcast(denominator), "reduce.sum", axis=1)
        if max_source != source or sum_source != exponential:
            return None
    except (KeyError, TypeError, ValueError):
        return None

    if set(producers) != matched or len(operations) != len(producers) + 1:
        return None
    if any(
        normalize_dtype(context.value_types[value].dtype) not in {"float32", "bool"}
        for value in matched
    ):
        return None
    return source, safe


def render_short_row_softmax(context, gm, total):
    if len(context.outputs) != 1:
        return None
    output = context.outputs[0]
    match = _softmax_input(context, output)
    if match is None:
        return None
    source, safe = match
    if source not in gm or output not in gm or source == output:
        return None

    shape = tuple(map(str, context.tensors[output].source_shape))
    if len(shape) != 2 or not shape[0].isdecimal() or shape[1] not in {"16", "32", "64"}:
        return None
    rows, width = shape[0], int(shape[1])
    import sympy

    row, lane, column = sympy.symbols("outer_index value_0 value_1", integer=True)
    symbols = {str(symbol): symbol for symbol in (row, lane, column)}
    for name in (source, output):
        tensor = context.tensors[name]
        attrs = tensor.attrs or {}
        templates = attrs.get("access_templates", ())
        if (
            normalize_dtype(tensor.dtype) != "float32"
            or tuple(map(str, tensor.source_shape)) != shape
            or tuple(map(str, attrs.get("application_shape", ()))) != ("1", str(width))
            or tuple(attrs.get("layout_operations", ())) != ("tile",)
            or attrs.get("custom_tiling")
            or len(templates) != 1
        ):
            return None
        offsets = tuple(map(str, templates[0].get("offsets", ())))
        try:
            coordinates = tuple(sympy.sympify(offset, locals=symbols) for offset in offsets)
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return None
        if coordinates != (row + lane, column):
            return None
    if tuple(map(str, context.axes)) != ("1", str(width)) or tuple(
        map(str, context.outer_axes)
    ) != (rows, "1"):
        return None
    guard = dense_staging_memory_guard(context, (source,), (output,))
    if guard == "false":
        return None

    # Finite maxima are unaffected and a nonempty finite row has sum >= 1.
    # An all-negative-infinity row instead subtracts the lowest finite value
    # and divides its zero numerators by one.
    max_fix = "AscendC::Maxs(stat, stat, -3.4028234663852886e38f, padded);" if safe else ""
    sum_fix = "AscendC::Maxs(stat, stat, 1.0f, padded);" if safe else ""
    # The reduction instructions take at most 255 repeats. Round down to a
    # multiple of eight for Brcb. At width 64 the UB footprint is 135904 bytes.
    batch = 248
    stride = width // 8
    rows_per_unit = max(1, 32 // width)
    context.scheduled_metadata["ascendc_vector_tile"] = 8 * width
    return f"""if (({guard}) && ({total}) == ({rows}) * {width}LL
    && ((uintptr_t){gm[source]} % 32ULL) == 0
    && ((uintptr_t){gm[output]} % 32ULL) == 0) {{
    const int64_t blocks = (int64_t)GetBlockNum();
    const int64_t block = (int64_t)GetBlockIdx();
    const int64_t units = (({rows}) + {rows_per_unit} - 1) / {rows_per_unit};
    const int64_t quotient = units / blocks;
    const int64_t remainder = units % blocks;
    const int64_t begin = (block * quotient + (block < remainder ? block : remainder)) * {rows_per_unit};
    const int64_t limit = begin + (quotient + (block < remainder ? 1 : 0)) * {rows_per_unit};
    const int64_t end = limit < ({rows}) ? limit : ({rows});
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> input_queue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> output_queue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> stats_buffer, broadcast_buffer;
    pipe.InitBuffer(input_queue, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(output_queue, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(stats_buffer, {batch} * sizeof(float));
    pipe.InitBuffer(broadcast_buffer, {batch * 8} * sizeof(float));
    AscendC::GlobalTensor<float> input, output;
    input.SetGlobalBuffer((__gm__ float*){gm[source]}, ({rows}) * {width}LL);
    output.SetGlobalBuffer((__gm__ float*){gm[output]}, ({rows}) * {width}LL);
    auto stat = stats_buffer.Get<float>();
    auto broadcast = broadcast_buffer.Get<float>();
    const AscendC::BrcbRepeatParams broadcast_params(1, 8);
    const AscendC::BinaryRepeatParams row_params(1, 1, 0, {stride}, {stride}, 1);
    // Brcb rounds the last tile up to eight statistics. Only valid
    // rows participate in the arithmetic and the final DMA.
    for (int64_t row = begin; row < end; row += {batch}) {{
        const int32_t count = end - row < {batch} ? (int32_t)(end - row) : {batch};
        const int32_t padded = (count + 7) / 8 * 8;
        auto x = input_queue.AllocTensor<float>();
        AscendC::DataCopy(x, input[row * {width}], count * {width});
        input_queue.EnQue(x);
        x = input_queue.DeQue<float>();
        auto y = output_queue.AllocTensor<float>();
        AscendC::WholeReduceMax(stat, x, {width}, count, 1, 1, {stride}, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        {max_fix}
        AscendC::Brcb(broadcast, stat, padded / 8, broadcast_params);
        AscendC::Sub(y, x, broadcast, (uint64_t){width}, count, row_params);
        AscendC::Exp(y, y, count * {width});
        AscendC::WholeReduceSum(stat, y, {width}, count, 1, 1, {stride});
        {sum_fix}
        AscendC::Brcb(broadcast, stat, padded / 8, broadcast_params);
        AscendC::Div(y, y, broadcast, (uint64_t){width}, count, row_params);
        output_queue.EnQue(y);
        y = output_queue.DeQue<float>();
        AscendC::DataCopy(output[row * {width}], y, count * {width});
        output_queue.FreeTensor(y);
        input_queue.FreeTensor(x);
    }}
}} else {{
SHORT_ROW_SOFTMAX_FALLBACK
}}"""
