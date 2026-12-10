"""Recognize and render contiguous short-row FP32 softmax on AscendC."""

import os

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
        # One statistic per tile row: (1, 1) for a single-row tile, (N, 1) when
        # a narrow row packs N rows into one 32-element tile.
        shape = tuple(map(str, context.value_types[value].shape))
        if len(shape) != 2 or shape[1] != "1" or not shape[0].isdecimal():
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
        if os.environ.get("NINETOOTHED_DEBUG_SOFTMAX"):
            raise
        return None

    # A float32 input still arrives through an identity `tensor.cast`, which is
    # dropped on the way to the DMA; anything that really widens is declined
    # because the template moves the source as raw float32.
    cast = producers.get(str(source))

    if cast is not None:
        if (
            cast.opcode != "tensor.cast"
            or normalize_dtype(cast.attrs.get("dtype")) != "float32"
        ):
            return None
        matched.add(str(source))
        (source,) = cast.operands
        source = str(source)
        if normalize_dtype(context.value_types[source].dtype) != "float32":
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
    if len(shape) != 2 or not shape[0].isdecimal() or shape[1] not in {"8", "16", "32", "64"}:
        return None
    rows, width = shape[0], int(shape[1])
    # The kernel tiles a (tile_rows, width) window, so one outer index covers
    # ``tile_rows`` contiguous rows and the column index stays inside a row.
    rows_per_unit = max(1, 32 // width)
    import sympy

    row, lane, column = sympy.symbols("outer_index value_0 value_1", integer=True)
    symbols = {str(symbol): symbol for symbol in (row, lane, column)}
    tile_rows = None
    for name in (source, output):
        tensor = context.tensors[name]
        attrs = tensor.attrs or {}
        templates = attrs.get("access_templates", ())
        if (
            normalize_dtype(tensor.dtype) != "float32"
            or tuple(map(str, tensor.source_shape)) != shape
            or tuple(attrs.get("layout_operations", ())) != ("tile",)
            or attrs.get("custom_tiling")
            or len(templates) != 1
        ):
            return None
        application_shape = tuple(map(str, attrs.get("application_shape", ())))
        if (
            len(application_shape) != 2
            or application_shape[1] != str(width)
            or not application_shape[0].isdecimal()
        ):
            return None
        if tile_rows is None:
            tile_rows = int(application_shape[0])
        elif int(application_shape[0]) != tile_rows:
            return None
        expected = (
            row * tile_rows + lane,
            column,
        )
        offsets = tuple(map(str, templates[0].get("offsets", ())))
        try:
            coordinates = tuple(sympy.sympify(offset, locals=symbols) for offset in offsets)
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return None
        if len(coordinates) != 2 or any(
            sympy.simplify(got - want) != 0 for got, want in zip(coordinates, expected)
        ):
            return None
    # The outer axis walks whole tiles and the column axis never leaves a row;
    # a narrow row therefore reports a taller application axis.
    if tuple(map(str, context.axes)) != (str(tile_rows), str(width)):
        return None
    outer_axes = tuple(map(str, context.outer_axes))
    if len(outer_axes) != 2 or outer_axes[1] != "1":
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> stats_buffer, broadcast_buffer, compact_buffer;
    pipe.InitBuffer(input_queue, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(output_queue, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(stats_buffer, {batch} * sizeof(float));
    pipe.InitBuffer(broadcast_buffer, {batch * 8} * sizeof(float));
    pipe.InitBuffer(compact_buffer, {batch} * sizeof(float));
    AscendC::GlobalTensor<float> input, output;
    input.SetGlobalBuffer((__gm__ float*){gm[source]}, ({rows}) * {width}LL);
    output.SetGlobalBuffer((__gm__ float*){gm[output]}, ({rows}) * {width}LL);
    auto stat = stats_buffer.Get<float>();
    auto broadcast = broadcast_buffer.Get<float>();
    auto compact = compact_buffer.Get<float>();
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


def _value_name(value):
    return getattr(value, "name", None) or str(value)


def _softmax_entropy_input(context, output):
    """Recognize ``-(p * log(p + eps)).sum(1)`` with ``p = softmax(x, 1)``."""
    program = context.kernel.ssa
    if program is None or len(program.blocks) != 1:
        return None

    operations = program.blocks[0].operations
    if any(op.regions for op in operations):
        return None

    fingerprint = (
        "reduce.max",
        "tensor.view",
        "arith.sub",
        "math.exp",
        "reduce.sum",
        "tensor.view",
        "arith.div",
        "arith.constant",
        "arith.constant",
        "arith.add",
        "math.log",
        "arith.mul",
        "reduce.sum",
        "arith.sub",
        "mem.store",
    )
    opcodes = [op.opcode for op in operations]
    body = opcodes[1:] if opcodes[:1] == ["tensor.cast"] else opcodes

    if tuple(body) != fingerprint:
        return None

    offset = len(operations) - len(fingerprint)
    maximum, first_sum, zero, epsilon, final_sum, difference, store = (
        operations[offset],
        operations[offset + 4],
        operations[offset + 7],
        operations[offset + 8],
        operations[offset + 12],
        operations[offset + 13],
        operations[-1],
    )
    source = str(
        operations[0].operands[0]
        if opcodes[:1] == ["tensor.cast"]
        else maximum.operands[0]
    )

    if str(store.operands[1]) != output:
        return None
    # ``operands`` stringifies to the value name, ``results`` to the full value,
    # so the zero constant is compared through ``name``.
    if _value_name(difference.operands[0]) != _value_name(zero.results[0]):
        return None
    if any(str(op.attrs.get("axis")) != "1" for op in (maximum, first_sum, final_sum)):
        return None
    if float(zero.attrs.get("value", 1.0)) != 0.0:
        return None

    epsilon = float(epsilon.attrs.get("value", 0.0))

    if not 0.0 < epsilon < 1.0e-3:
        return None

    return source, epsilon


def render_row_softmax_entropy(context, gm, total):
    """Fuse a whole row softmax into a per-row Shannon entropy.

    Not wired into the emitter: the fused version measured slower than the
    scalar fallback (1.53 ms vs 0.77 ms at width 32, 6.07 ms at width 64),
    because the software ``Exp``/``Log`` approximations dominate once the
    three row reductions are added.  Kept as the starting point for a version
    that shares the exponentials with the softmax output.
    """
    if len(context.outputs) != 1:
        return None
    output = context.outputs[0]
    match = _softmax_entropy_input(context, output)
    if match is None:
        return None

    source, epsilon = match
    if source not in gm or output not in gm or source == output:
        return None

    shape = tuple(map(str, context.tensors[output].source_shape))
    source_shape = tuple(map(str, context.tensors[source].source_shape))
    if len(shape) != 1 or not shape[0].isdecimal() or source_shape[0] != shape[0]:
        return None
    if len(source_shape) != 2 or not source_shape[1].isdecimal():
        return None

    rows, width = shape[0], int(source_shape[1])
    if width not in {8, 16, 32, 64} or int(rows) % 8:
        return None

    tile_rows = None
    import sympy

    row, lane, column = sympy.symbols("outer_index value_0 value_1", integer=True)
    symbols = {str(symbol): symbol for symbol in (row, lane, column)}

    for name, rank in ((source, 2), (output, 1)):
        tensor = context.tensors[name]
        attrs = tensor.attrs or {}
        templates = attrs.get("access_templates", ())
        if (
            normalize_dtype(tensor.dtype) != "float32"
            or tuple(attrs.get("layout_operations", ())) != ("tile",)
            or attrs.get("custom_tiling")
            or len(templates) != 1
        ):
            return None
        application = tuple(map(str, attrs.get("application_shape", ())))
        if len(application) != rank or not application[0].isdecimal():
            return None
        if rank == 2:
            if application[1] != str(width):
                return None
            if tile_rows is None:
                tile_rows = int(application[0])
            elif int(application[0]) != tile_rows:
                return None
            expected = (row * tile_rows + lane, column)
        else:
            if application[0] != "1":
                return None
            expected = (row + lane,)
        offsets = tuple(map(str, templates[0].get("offsets", ())))
        try:
            coordinates = tuple(sympy.sympify(value, locals=symbols) for value in offsets)
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return None
        if len(coordinates) != len(expected) or any(
            sympy.simplify(got - want) != 0 for got, want in zip(coordinates, expected)
        ):
            return None

    # The application axes describe the stored tensor, which here is the
    # one-dimensional entropy, so only their extent is checked.
    axes = tuple(map(str, context.axes))
    if len(axes) not in (1, 2) or not all(value.isdecimal() for value in axes):
        return None
    outer_axes = tuple(map(str, context.outer_axes))
    if len(outer_axes) != 1:
        return None

    guard = dense_staging_memory_guard(context, (source,), (output,))
    if guard == "false":
        return None

    # 248 rows keeps the three float slabs inside 96 KiB at width 64.
    batch = 248
    stride = width // 8
    # Every block owns a multiple of eight rows so the compacted statistics are
    # always a whole number of 32-byte blocks.
    rows_per_unit = 8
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> stats_buffer, broadcast_buffer, compact_buffer;
    pipe.InitBuffer(input_queue, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(output_queue, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(stats_buffer, {batch} * sizeof(float));
    pipe.InitBuffer(broadcast_buffer, {batch * 8} * sizeof(float));
    pipe.InitBuffer(compact_buffer, {batch} * sizeof(float));
    AscendC::GlobalTensor<float> input, output;
    input.SetGlobalBuffer((__gm__ float*){gm[source]}, ({rows}) * {width}LL);
    output.SetGlobalBuffer((__gm__ float*){gm[output]}, ({rows}LL));
    auto stat = stats_buffer.Get<float>();
    auto broadcast = broadcast_buffer.Get<float>();
    auto compact = compact_buffer.Get<float>();
    const AscendC::BrcbRepeatParams broadcast_params(1, 8);
    const AscendC::BinaryRepeatParams row_params(1, 1, 0, {stride}, {stride}, 1);
    const AscendC::UnaryRepeatParams stat_params(1, 1, 1, 1);
    for (int64_t row = begin; row < end; row += {batch}) {{
        const int32_t count = end - row < {batch} ? (int32_t)(end - row) : {batch};
        const int32_t padded = (count + 7) / 8 * 8;
        auto x = input_queue.AllocTensor<float>();
        AscendC::DataCopy(x, input[row * {width}], count * {width});
        input_queue.EnQue(x);
        x = input_queue.DeQue<float>();
        auto y = output_queue.AllocTensor<float>();
        AscendC::WholeReduceMax(stat, x, {width}, count, 1, 1, {stride}, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::Brcb(broadcast, stat, padded / 8, broadcast_params);
        AscendC::Sub(y, x, broadcast, (uint64_t){width}, count, row_params);
        AscendC::Exp(y, y, count * {width});
        AscendC::WholeReduceSum(stat, y, {width}, count, 1, 1, {stride});
        AscendC::Brcb(broadcast, stat, padded / 8, broadcast_params);
        AscendC::Div(y, y, broadcast, (uint64_t){width}, count, row_params);
        AscendC::Adds(x, y, {epsilon!r}f, count * {width});
        AscendC::Log(x, x, count * {width});
        AscendC::Mul(x, x, y, count * {width});
        AscendC::WholeReduceSum(stat, x, {width}, count, 1, 1, {stride});
        AscendC::Muls(stat, stat, -1.0f, (uint64_t)8, count, stat_params);
        // The reduce leaves one value per 32-byte block; GatherMask packs them
        // so a single DMA can move one float per row.
        uint64_t nt_kept = 0;
        AscendC::GatherMask(compact, stat, (uint8_t)1, false, (uint32_t)8,
                            AscendC::GatherMaskParams(1, (uint16_t)count, 1, 1), nt_kept);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(output[row], compact, count);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        output_queue.FreeTensor(y);
        input_queue.FreeTensor(x);
    }}
}} else {{
ROW_SOFTMAX_ENTROPY_FALLBACK
}}"""
