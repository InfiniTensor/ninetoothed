"""Lower copies whose dense input elements repeat in the output."""

import math

from ninetoothed.backends.emitters.expressions import normalize_dtype
from ninetoothed.backends.emitters.memory_guard import dense_staging_memory_guard


def render_repeat_copy(context, gm, total):
    program = context.kernel.ssa
    if program is None or len(program.blocks) != 1 or len(context.axes) != 1:
        return None
    operations = program.blocks[0].operations
    if (
        len(operations) != 1
        or operations[0].opcode != "mem.store"
        or len(operations[0].operands) != 2
    ):
        return None
    source, output = operations[0].operands
    if context.variables != (source,) or context.outputs != (output,):
        return None
    if source not in gm or output not in gm:
        return None
    src, dst = context.tensors[source], context.tensors[output]
    dtype = normalize_dtype(src.dtype)
    if dtype not in {"float16", "float32"} or normalize_dtype(dst.dtype) != dtype:
        return None

    shapes = [tuple(map(str, info.source_shape)) for info in (src, dst)]
    if not all(
        shape and all(dim.isdecimal() and int(dim) > 0 for dim in shape)
        for shape in shapes
    ):
        return None
    inputs, outputs = (tuple(map(int, shape)) for shape in shapes)
    if inputs[:-1] != outputs[:-1]:
        return None
    repeats, trailing = divmod(outputs[-1], inputs[-1])
    if trailing or repeats not in (2, 4, 8):
        return None

    import sympy

    outer, lane = sympy.symbols("outer_index value_0", integer=True, nonnegative=True)
    symbols = {str(symbol): symbol for symbol in (outer, lane)}
    try:
        linear = outer * sympy.sympify(str(context.axes[0]), locals=symbols) + lane
        for info, copy_repeat in ((src, repeats), (dst, 1)):
            attrs = info.attrs or {}
            templates = attrs.get("access_templates", ())
            if attrs.get("custom_tiling") or len(templates) != 1:
                return None
            remaining = linear
            expected = []
            for index in range(len(outputs) - 1):
                stride = math.prod(outputs[index + 1 :])
                expected.append(remaining // stride)
                remaining = sympy.Mod(remaining, stride)
            expected.append(remaining // copy_repeat)
            offsets = tuple(
                sympy.sympify(str(offset), locals=symbols)
                for offset in templates[0]["offsets"]
            )
            if len(offsets) != len(expected) or any(
                sympy.simplify(a - b) != 0 for a, b in zip(offsets, expected)
            ):
                return None
    except (KeyError, TypeError, ValueError, SyntaxError, sympy.SympifyError):
        return None

    guard = dense_staging_memory_guard(context, (source,), (output,))
    if guard == "false":
        return None
    element_bytes, storage = (2, "half") if dtype == "float16" else (4, "float")
    elements = math.prod(inputs)
    lanes = 32 // element_bytes
    if elements % lanes:
        return None
    input_tile = 1024
    output_tile = input_tile * repeats
    context.scheduled_metadata["ascendc_vector_tile"] = lanes * repeats
    return f"""if (({guard}) && ({total}) == {elements * repeats}LL
    && ((uintptr_t){gm[source]} % 32ULL) == 0
    && ((uintptr_t){gm[output]} % 32ULL) == 0) {{
    const int64_t blocks = GetBlockNum();
    const int64_t chunk = (({elements // lanes}LL + blocks - 1) / blocks) * {lanes};
    const int64_t begin = GetBlockIdx() * chunk;
    const int64_t end = begin + chunk < {elements}LL ? begin + chunk : {elements}LL;
    if (begin >= end) {{ return; }}
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> input_queue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> output_queue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> indices;
    pipe.InitBuffer(input_queue, 1, {input_tile * element_bytes});
    pipe.InitBuffer(output_queue, 1, {output_tile * element_bytes});
    pipe.InitBuffer(indices, {output_tile * 4});
    auto index = indices.Get<int32_t>();
    const int32_t count = (end - begin < {input_tile} ? end - begin : {input_tile}) * {repeats};
    AscendC::CreateVecIndex(index, (int32_t)0, count);
    AscendC::ShiftRight(index, index, (int32_t){repeats.bit_length() - 1}, count);
    AscendC::ShiftLeft(index, index, (int32_t){element_bytes.bit_length() - 1}, count);
    auto offsets = index.ReinterpretCast<uint32_t>();
    AscendC::GlobalTensor<{storage}> input, output;
    input.SetGlobalBuffer((__gm__ {storage}*){gm[source]}, {elements}LL);
    output.SetGlobalBuffer((__gm__ {storage}*){gm[output]}, {elements * repeats}LL);
    for (int64_t start = begin; start < end; start += {input_tile}) {{
        const int32_t tile_size = end - start < {input_tile} ? end - start : {input_tile};
        auto x = input_queue.AllocTensor<{storage}>();
        auto y = output_queue.AllocTensor<{storage}>();
        AscendC::DataCopy(x, input[start], tile_size);
        input_queue.EnQue(x);
        x = input_queue.DeQue<{storage}>();
        AscendC::Gather(y, x, offsets, 0, tile_size * {repeats});
        output_queue.EnQue(y);
        y = output_queue.DeQue<{storage}>();
        AscendC::DataCopy(output[start * {repeats}], y, tile_size * {repeats});
        output_queue.FreeTensor(y);
        input_queue.FreeTensor(x);
    }}
}} else {{
REPEAT_COPY_FALLBACK
}}"""
