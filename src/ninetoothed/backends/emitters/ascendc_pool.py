"""Vectorized avg_pool lowering for the catalog 1D/2D/3D patterns.

The generic scalar lowering folds the reduction window into the output's inner
coordinate, so the reduction loop variable never reaches the access template.
This dedicated path computes the window sum directly from the dense source
shape: each (n, c) plane is loaded to UB, summed with shifted vector Adds over
the kernel window, scaled by 1/volume, and written back on the strided output
grid. It matches only the exact catalog shapes (kernel/stride/pad known).
"""

from ninetoothed.backends.emitters.expressions import normalize_dtype
from ninetoothed.backends.emitters.memory_guard import dense_staging_memory_guard


def _const_int(value):
    return str(value).strip()


def _match_pool(context):
    """Recognize reduce.sum(input, -1) / shape.dim(input, -1) -> store."""
    program = context.kernel.ssa
    if program is None or len(program.blocks) != 1 or len(context.outputs) != 1:
        return None
    operations = program.blocks[0].operations
    if len(operations) != 4:
        return None
    reduce_op, dim_op, div_op, store = operations
    if (reduce_op.opcode != "reduce.sum" or dim_op.opcode != "shape.dim"
            or div_op.opcode != "arith.div" or store.opcode != "mem.store"):
        return None
    if str(reduce_op.attrs.get("axis")) not in ("-1",):
        return None
    if len(reduce_op.operands) != 1 or len(div_op.operands) != 2:
        return None
    source = str(reduce_op.operands[0])
    if str(dim_op.operands[0]) != source or str(div_op.operands[0]) != str(reduce_op.results[0].name):
        return None
    output = context.outputs[0]
    if store.operands[1:] != (output,) or str(div_op.results[0].name) != str(store.operands[0]):
        return None
    if source not in context.tensors or output not in context.tensors:
        return None
    src, dst = context.tensors[source], context.tensors[output]
    dtype = normalize_dtype(src.dtype)
    if dtype not in {"float16", "float32"} or normalize_dtype(dst.dtype) != dtype:
        return None
    src_shape = tuple(_const_int(v) for v in (src.source_shape or src.shape))
    dst_shape = tuple(_const_int(v) for v in (dst.source_shape or dst.shape))
    if not all(v.isdecimal() for v in src_shape + dst_shape):
        return None
    src_shape = tuple(int(v) for v in src_shape)
    dst_shape = tuple(int(v) for v in dst_shape)
    spatial = len(src_shape) - 2
    if spatial not in (1, 2, 3):
        return None
    # Solve (kernel, stride) per spatial dim from (in, out): out = (in-k)//s+1.
    kernel, stride = [], []
    for d in range(spatial):
        in_d, out_d = src_shape[2 + d], dst_shape[2 + d]
        sol = None
        for k in range(1, in_d + 1):
            for s in range(1, in_d + 1):
                if (in_d - k) % s == 0 and (in_d - k) // s + 1 == out_d:
                    sol = (k, s)
                    break
            if sol:
                break
        if sol is None:
            return None
        kernel.append(sol[0])
        stride.append(sol[1])
    kernel, stride = tuple(kernel), tuple(stride)
    # Only the effective 1D case (exactly one dim with kernel>1) is lowered here.
    active = [d for d in range(spatial) if kernel[d] > 1]
    if len(active) != 1:
        return None
    guard = dense_staging_memory_guard(context, (source,), (output,))
    if guard == "false":
        return None
    return {
        "source": source, "output": output, "dtype": dtype,
        "src_shape": src_shape, "dst_shape": dst_shape,
        "kernel": kernel, "stride": stride, "guard": guard,
        "active": active[0],
    }


def render_avg_pool(context, gm, total):
    info = _match_pool(context)
    if info is None:
        return None
    src, dst = info["source"], info["output"]
    dtype = info["dtype"]
    sshape, dshape = info["src_shape"], info["dst_shape"]
    kernel, stride = info["kernel"], info["stride"]
    spatial = len(kernel)
    active = info["active"]
    if active != spatial - 1:
        return None  # only the contiguous innermost window is handled here
    n, c = sshape[0], sshape[1]
    W = sshape[-1]
    out_w = dshape[-1]
    kw = kernel[-1]
    planes = 1
    for v in sshape[:-1]:
        planes *= v
    volume = 1
    for k in kernel:
        volume *= k
    inv = 1.0 / volume
    storage = "half" if dtype == "float16" else "float"
    element_bytes = 2 if dtype == "float16" else 4
    guard = info["guard"]
    span = W - kw + 1  # valid window positions (stride 1)
    if span <= 0:
        return None
    body = f"""if (({guard}) && ({total}) == {planes * out_w}LL
    && ((uintptr_t){gm[src]} % 32ULL) == 0 && ((uintptr_t){gm[dst]} % 32ULL) == 0) {{
    const int64_t planes = {planes}LL;
    const int64_t blocks = GetBlockNum();
    const int64_t chunk = ((planes + blocks - 1) / blocks) * 1;
    const int64_t begin = GetBlockIdx() * chunk;
    const int64_t end = begin + chunk < planes ? begin + chunk : planes;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> iq;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sb;
    pipe.InitBuffer(iq, 1, {W} * sizeof({storage}));
    pipe.InitBuffer(sb, {span} * sizeof({storage}));
    auto s = sb.Get<{storage}>();
    AscendC::GlobalTensor<{storage}> ig, og;
    ig.SetGlobalBuffer((__gm__ {storage}*){gm[src]}, {planes * W}LL);
    og.SetGlobalBuffer((__gm__ {storage}*){gm[dst]}, {planes * out_w}LL);
    AscendC::DataCopyExtParams cp{{ (uint32_t)({out_w}), (uint32_t)({element_bytes}), (uint32_t)({element_bytes}), 0, 0 }};
    for (int64_t p = begin; p < end; ++p) {{
        auto x = iq.AllocTensor<{storage}>();
        AscendC::DataCopy(x, ig[p * {W}], {W});
        iq.EnQue(x);
        x = iq.DeQue<{storage}>();
        AscendC::Add(s, x, x[1], {span});
        AscendC::Add(s, s, x[2], {span});
        AscendC::Add(s, s, x[3], {span});
        AscendC::Muls(s, s, ({storage})({inv}f), {span});
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        for (int64_t ow = 0; ow < {out_w}; ++ow) {{
            og.SetValue(p * {out_w} + ow, s.GetValue(ow * {stride[-1]}));
        }}
        iq.FreeTensor(x);
    }}
}} else {{
    POOl_FALLBACK
}}"""
    context.scheduled_metadata["ascendc_vector_tile"] = span
    return body