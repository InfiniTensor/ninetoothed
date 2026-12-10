"""Recognize and render stable log-softmax / log-sum-exp rows on AscendC.

Both kernels share one chain: a row maximum, the shifted row, its exponential,
the row sum of that exponential, and the log of the sum.

* ``log_softmax`` stores ``(x - m) - log(sum)`` across the full row;
* ``logsumexp`` stores ``m + log(sum)`` into the compact one-value-per-row
  output, so the shifted row never leaves UB.

The scalar lowering serialises one element per iteration, which is why those
operators cost hundreds of microseconds.  This renderer keeps a slab of rows
in UB and uses the hardware reduce pipe plus a Brcb broadcast instead.
"""

import math

from ninetoothed.backends.emitters.expressions import normalize_dtype
from ninetoothed.backends.emitters.memory_guard import dense_staging_memory_guard

_log = math.log


def _match_chain(operations, constants=None):
    """Match the shared stable-softmax chain; return (kind, source, output)."""
    ops = list(operations)

    if not ops or ops[-1].opcode != "mem.store" or any(op.regions for op in ops):
        return None
    if any(op.opcode == "mem.store" for op in ops[:-1]):
        return None

    allowed_prefix = {"arith.constant", "dtype.constant", "tensor.cast"}
    cursor = next(
        (index for index, op in enumerate(ops) if op.opcode == "reduce.max"),
        None,
    )

    if cursor is None or any(op.opcode not in allowed_prefix for op in ops[:cursor]):
        return None

    casts = [op for op in ops[:cursor] if op.opcode == "tensor.cast"]

    if len(casts) > 1:
        return None
    if casts:
        source = str(casts[0].operands[0])
        value = str(casts[0].results[0].name)
    else:
        if cursor != 0 or len(ops[0].operands) != 1:
            return None
        value = str(ops[0].operands[0])
        source = value

    expected = (
        "reduce.max",
        "tensor.view",
        "arith.sub",
        "math.exp",
        "reduce.sum",
        "math.log",
    )

    if len(ops) < cursor + len(expected) + 2:
        return None

    # ``log_mean_exp`` divides the row sum before the logarithm.  ``log(s / d)``
    # is ``log(s) - log(d)`` with a constant ``d``, so the division can be folded
    # into the logarithm's scalar offset instead of blocking the match.
    scale = None
    folded_value = None
    folded = []

    for index, op in enumerate(ops):
        if (
            op.opcode == "arith.div"
            and index + 1 < len(ops)
            and ops[index + 1].opcode == "math.log"
            and len(op.operands) == 2
        ):
            divisor = str(op.operands[1])
            quotient = None

            if divisor.isdecimal():
                quotient = float(divisor)
            elif constants:
                candidate = constants.get(divisor)

                if isinstance(candidate, (int, float)):
                    quotient = float(candidate)
                else:
                    # ``isdecimal`` rejects anything with a decimal point, so a
                    # constexpr recorded as "0.125" never folded.  Parse it.
                    try:
                        quotient = float(candidate)
                    except (TypeError, ValueError):
                        quotient = None

            if quotient:
                scale = -_log(quotient)
                folded_value = str(op.results[0].name)
                folded.append(None)
                continue
        folded.append(op)

    ops = [op for op in folded if op is not None]

    for offset, opcode in enumerate(expected):
        if ops[cursor + offset].opcode != opcode:
            return None

    maximum, view, shifted, exponential, total, logarithm = ops[
        cursor : cursor + len(expected)
    ]
    tail = ops[cursor + len(expected) :]

    if str(maximum.attrs.get("axis")) != "1" or str(total.attrs.get("axis")) != "1":
        return None
    if str(view.attrs.get("subscript")) != "(:, None)":
        return None
    if [str(item) for item in maximum.operands] != [value]:
        return None
    if [str(item) for item in view.operands] != [str(maximum.results[0].name)]:
        return None
    if [str(item) for item in shifted.operands] != [
        value,
        str(view.results[0].name),
    ]:
        return None
    if [str(item) for item in exponential.operands] != [
        str(shifted.results[0].name)
    ]:
        return None
    if [str(item) for item in total.operands] != [str(exponential.results[0].name)]:
        return None
    expected_operand = folded_value or str(total.results[0].name)

    if [str(item) for item in logarithm.operands] != [expected_operand]:
        return None

    store = tail[-1]
    if store.opcode != "mem.store" or len(store.operands) != 2:
        return None

    middle = tail[:-1]
    log_name = str(logarithm.results[0].name)
    shift_name = str(shifted.results[0].name)
    max_name = str(maximum.results[0].name)

    if len(middle) == 2 and middle[0].opcode == "tensor.view":
        # `(x - m) - log(sum)` with the broadcast view left implicit.
        rebroadcast, combine = middle
        if (
            str(rebroadcast.attrs.get("subscript")) != "(:, None)"
            or [str(item) for item in rebroadcast.operands] != [log_name]
            or combine.opcode != "arith.sub"
            or [str(item) for item in combine.operands]
            != [shift_name, str(rebroadcast.results[0].name)]
        ):
            return None
        kind = "log_softmax"
    elif len(middle) == 3 and middle[0].opcode == "tensor.view":
        # `(x - m) - log(sum)`
        rebroadcast, combine, _ = middle
        if (
            str(rebroadcast.attrs.get("subscript")) != "(:, None)"
            or [str(item) for item in rebroadcast.operands] != [log_name]
            or combine.opcode != "arith.sub"
            or [str(item) for item in combine.operands]
            != [shift_name, str(rebroadcast.results[0].name)]
        ):
            return None
        kind = "log_softmax"
    elif len(middle) == 3 and middle[0].opcode == "arith.add":
        # `x - (m + log(sum))`, the fused spelling of the same row.
        combined, rebroadcast, combine = middle
        if (
            [str(item) for item in combined.operands] != [max_name, log_name]
            or str(rebroadcast.attrs.get("subscript")) != "(:, None)"
            or [str(item) for item in rebroadcast.operands]
            != [str(combined.results[0].name)]
            or combine.opcode != "arith.sub"
            or [str(item) for item in combine.operands]
            != [value, str(rebroadcast.results[0].name)]
        ):
            return None
        kind = "log_softmax"
    elif len(middle) == 1:
        combine = middle[0]
        if (
            combine.opcode != "arith.add"
            or [str(item) for item in combine.operands] != [max_name, log_name]
        ):
            return None
        kind = "logsumexp"
    else:
        return None

    if str(store.operands[0]) != str(combine.results[0].name):
        return None
    return kind, source, str(store.operands[1]), store, shift_name, scale


def _row_geometry(context, source, width):
    """Validate the dense short-row layout of the reduced source."""
    import sympy

    row, lane, column = sympy.symbols("outer_index value_0 value_1", integer=True)
    symbols = {str(symbol): symbol for symbol in (row, lane, column)}
    tile_rows = None

    for name in (source,):
        tensor = context.tensors[name]
        attrs = tensor.attrs or {}
        templates = attrs.get("access_templates", ())
        application_shape = tuple(map(str, attrs.get("application_shape", ())))

        if (
            normalize_dtype(tensor.dtype) != "float32"
            or len(application_shape) != 2
            or application_shape[1] != str(width)
            or not application_shape[0].isdecimal()
            or tuple(attrs.get("layout_operations", ())) != ("tile",)
            or attrs.get("custom_tiling")
            or len(templates) != 1
        ):
            return None

        # A narrow row makes the application axis taller than one row: the
        # outer index walks whole blocks of ``tile_rows`` rows and the lane
        # stays inside the block.  The renderer below copies row-major slabs,
        # so a wider block is laid out exactly like this.
        if tile_rows is None:
            tile_rows = int(application_shape[0])
        elif int(application_shape[0]) != tile_rows:
            return None

        offsets = tuple(map(str, templates[0].get("offsets", ())))
        try:
            coordinates = tuple(
                sympy.sympify(offset, locals=symbols) for offset in offsets
            )
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return None

        expected = (row * tile_rows + lane, column)

        if len(coordinates) != len(expected) or any(
            sympy.simplify(got - want) != 0
            for got, want in zip(coordinates, expected)
        ):
            return None

    return tuple(map(str, context.tensors[source].source_shape or ()))


def render_stable_row_softmax(context, gm, total):
    """Render log_softmax / logsumexp over contiguous short rows, or None."""
    if len(context.outputs) != 1 or context.kernel.ssa is None:
        return None
    if len(context.kernel.ssa.blocks) != 1:
        return None

    constants = {
        name: (info.attrs or {}).get("constexpr_value")
        for name, info in context.tensors.items()
        if (info.attrs or {}).get("constexpr_value") is not None
    }
    match = _match_chain(context.kernel.ssa.blocks[0].operations, constants)

    if match is None:
        return None

    kind, source, output, store, _shift, scale = match

    if source not in gm or output not in gm or source == output:
        return None

    input_shape = tuple(map(str, context.tensors[source].source_shape or ()))

    if len(input_shape) != 2 or not input_shape[1].isdecimal():
        return None

    width = int(input_shape[1])

    if width not in {8, 16, 32, 64}:
        return None

    rows = input_shape[0]
    output_shape = tuple(map(str, context.tensors[output].source_shape or ()))

    if kind == "log_softmax":
        if output_shape != input_shape:
            return None
    else:
        if len(output_shape) == 2 and output_shape[1] == "1":
            output_shape = (output_shape[0],)
        if len(output_shape) != 1 or output_shape[0] != rows:
            return None

    if _row_geometry(context, source, width) != input_shape:
        return None

    if kind == "log_softmax":
        if _row_geometry(context, output, width) != input_shape:
            return None
    else:
        from ninetoothed.backends.emitters.ascendc import _is_flat_row_major_output

        if not _is_flat_row_major_output(context, context.tensors[output]):
            return None
    guard = dense_staging_memory_guard(context, (source,), (output,))

    if guard == "false":
        return None
    if str(store.attrs.get("target")) != output:
        return None

    # Two value tiles (shift and exponential), one broadcast tile, and the
    # statistics tile must fit UB with the 32-byte alignment slack.
    batch = 248 if width <= 32 else 160
    stride = width // 8
    rows_per_unit = max(1, 32 // width)
    context.scheduled_metadata["ascendc_vector_tile"] = 8 * width

    if kind == "log_softmax":
        tail = f"""        auto y = output_queue.AllocTensor<float>();
        AscendC::Sub(y, shifted, broadcast, (uint64_t){width}, count,
                     row_params);
        output_queue.EnQue(y);
        y = output_queue.DeQue<float>();
        AscendC::DataCopy(output[row * {width}], y, count * {width});
        output_queue.FreeTensor(y);"""
    else:
        # The VECOUT queue is what inserts the VECCALC-to-MTE3 sync, so the
        # compact row values must travel through it rather than leave a plain
        # TBuf straight to GM.
        tail = f"""        auto y = output_queue.AllocTensor<float>();
        AscendC::Add(y, stat, prior, padded);
        output_queue.EnQue(y);
        y = output_queue.DeQue<float>();
        AscendC::DataCopyPad(output[row], y,
                             AscendC::DataCopyExtParams{{
                                 1, (uint32_t)(count * sizeof(float)), 0, 0, 0}});
        output_queue.FreeTensor(y);"""

    output_total = (
        f"({rows}) * {width}LL" if kind == "log_softmax" else f"{rows}LL"
    )

    scale_line = (
        "" if scale is None else f"AscendC::Adds(stat, stat, {repr(float(scale))}f, padded);"
    )

    prior_line = (
        f"AscendC::Adds(prior, stat, 0.0f, padded);" if kind == "logsumexp" else ""
    )

    return f"""if (({guard}) && ({total}) == {output_total}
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> shifted_buffer, exponential_buffer, stats_buffer, broadcast_buffer;
    pipe.InitBuffer(input_queue, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(output_queue, 1, {batch * width} * sizeof(float));
    pipe.InitBuffer(shifted_buffer, {batch * width} * sizeof(float));
    pipe.InitBuffer(exponential_buffer, {batch * width} * sizeof(float));
    pipe.InitBuffer(stats_buffer, {batch * 2} * sizeof(float));
    pipe.InitBuffer(broadcast_buffer, {batch * 8} * sizeof(float));
    AscendC::GlobalTensor<float> input, output;
    input.SetGlobalBuffer((__gm__ float*){gm[source]}, ({rows}) * {width}LL);
    output.SetGlobalBuffer((__gm__ float*){gm[output]}, ({rows}) * {width}LL);
    auto shifted = shifted_buffer.Get<float>();
    auto exponential = exponential_buffer.Get<float>();
    auto stat = stats_buffer.Get<float>();
    auto prior = stats_buffer.Get<float>()[{batch}];
    auto broadcast = broadcast_buffer.Get<float>();
    const AscendC::BrcbRepeatParams broadcast_params(1, 8);
    const AscendC::BinaryRepeatParams row_params(1, 1, 0, {stride}, {stride}, 1);
    for (int64_t row = begin; row < end; row += {batch}) {{
        const int32_t count = end - row < {batch} ? (int32_t)(end - row) : {batch};
        const int32_t padded = (count + 7) / 8 * 8;
        auto x = input_queue.AllocTensor<float>();
        AscendC::DataCopy(x, input[row * {width}], count * {width});
        input_queue.EnQue(x);
        x = input_queue.DeQue<float>();
        AscendC::WholeReduceMax(stat, x, {width}, count, 1, 1, {stride}, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        {prior_line}
        AscendC::Brcb(broadcast, stat, padded / 8, broadcast_params);
        AscendC::Sub(shifted, x, broadcast, (uint64_t){width}, count, row_params);
        input_queue.FreeTensor(x);
        AscendC::Exp(exponential, shifted, count * {width});
        AscendC::WholeReduceSum(stat, exponential, {width}, count, 1, 1, {stride});
        AscendC::Ln(stat, stat, padded);
        {scale_line}
        AscendC::Brcb(broadcast, stat, padded / 8, broadcast_params);
{tail}
    }}
}} else {{
STABLE_ROW_SOFTMAX_FALLBACK
}}"""
