"""Lower small dense FP16 dot, bias and activation graphs to a single AIV launch."""

from ninetoothed.backends.emitters.ascendc_row_graph import RowInstructions
from ninetoothed.backends.emitters.expressions import normalize_dtype
from ninetoothed.backends.emitters.memory_guard import dense_staging_memory_guard


def _declared_dtype(tensor):
    """Dtype the caller actually stores, not the inference result.

    An implicit FP16 store keeps the dot accumulator in float32, so type
    inference marks the operands float32 even though every buffer is FP16.
    Those graphs never reached the vector matmul path because the dtype gate
    read the inferred type. Matching on the declared source dtype admits them
    without loosening the check for genuine float32 matmuls.
    """
    declared = (getattr(tensor, "attrs", None) or {}).get("source_dtype")

    return normalize_dtype(declared or tensor.dtype)


def _match_graph(context):
    program = context.kernel.ssa
    if program is None or len(program.blocks) != 1 or len(context.outputs) != 1:
        return None
    operations = tuple(
        op for op in program.blocks[0].operations if op.opcode != "dtype.constant"
    )
    # A pure matmul carries no bias and therefore no post-dot operation: the
    # accumulator goes straight to the store. Six operations is the minimal
    # shape (zeros, start, limit, step, loop, store).
    if len(operations) < 6:
        return None
    zero, start, limit, step, loop, *post_dot, store = operations
    if (
        tuple(op.opcode for op in (zero, start, limit, step, loop, store))
        != (
            "tensor.zeros",
            "arith.constant",
            "shape.dim",
            "arith.constant",
            "scf.for",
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
    if store.operands[1:] != (out,) or store.attrs.get("indices"):
        return None
    result = store.operands[0]
    dot_value = loop.results[0].name
    tile_shape = tuple(map(str, loop.results[0].type.shape))
    bias = None
    c_matrix = None
    rounded_bias = False
    epilogue = ()
    if not post_dot:
        # A pure matmul writes the accumulator back directly: no bias, no C
        # matrix, no epilogue. The renderer rounds to FP16 on writeback, so the
        # store is the only conversion. This is the shape bmm/baddbmm lower to.
        if (
            result != dot_value
            or yield_op.operands != (accumulator.name,)
            or tuple(map(str, accumulator.type.shape)) != tile_shape
        ):
            return None
        implicit_store = True
        # The row instructions key their tile values by the value the epilogue
        # consumes, which for this form is the loop result itself.
        bias_value = dot_value
    else:
        # The renderer rounds to FP16 on writeback. The frontend can express
        # that conversion with a final tensor.cast or with the FP16 store itself.
        implicit_store = post_dot[-1].opcode != "tensor.cast"
        cast = None
        if not implicit_store:
            *post_dot, cast = post_dot
            if (
                len(cast.operands) != 1
                or len(cast.results) != 1
                or cast.results[0].name != result
                or normalize_dtype(cast.results[0].type.dtype) != "float16"
            ):
                return None
            result = cast.operands[0]

        if not post_dot:
            # `out = acc.to(float16)`: the cast is the only post-dot operation,
            # so this is a pure matmul with an explicit narrowing on writeback.
            # Its operand is the loop result, which already carries the tile
            # shape; the body may have tightened its dtype at the yield.
            if (
                cast.operands[0] != dot_value
                or yield_op.operands != (accumulator.name,)
            ):
                return None
            bias_value = dot_value
        else:
            if yield_op.operands != (accumulator.name,):
                return None
            # A leading cast narrows the accumulator to FP16 before the rest of
            # the chain runs; the renderer reproduces that with an in-place
            # round trip. `acc.to(float16).to(float32)` pairs the narrowing with
            # a widening that only restores the storage dtype, so it is folded
            # into the same round trip.
            rounded_bias = (
                post_dot[0].opcode == "tensor.cast"
                and post_dot[0].operands[:1] == (dot_value,)
                and normalize_dtype(post_dot[0].results[0].type.dtype) == "float16"
            )
            if rounded_bias:
                convert, *post_dot = post_dot
                dot_value = convert.results[0].name
                if (
                    post_dot
                    and post_dot[0].opcode == "tensor.cast"
                    and post_dot[0].operands[:1] == (dot_value,)
                    and normalize_dtype(post_dot[0].results[0].type.dtype)
                    == "float32"
                ):
                    widen, *post_dot = post_dot
                    dot_value = widen.results[0].name
            if not post_dot:
                return None

            first = post_dot[0]
            activator = (
                next((name for name in first.operands if name != dot_value), None)
                if first.opcode == "arith.add"
                and len(first.operands) == 2
                and dot_value in first.operands
                else None
            )
            if activator is None or activator not in context.variables:
                # No bias: the whole post-dot chain is an epilogue over the
                # accumulator (mm_relu, mm_tanh, ...). Scalar literals may lead
                # the chain, so scan it for a consumer of the dot result.
                if dot_value not in {
                    name for operation in post_dot for name in operation.operands
                }:
                    return None
                bias_value = dot_value
                epilogue = tuple(post_dot)
            else:
                # addmm folds an optional C matrix (beta * C) between the dot and
                # the bias: acc -> acc + C -> (acc + C) + bias -> epilogue.
                # Detect that leading add so the C matrix rides along as an extra
                # per-tile operand.
                if (
                    len(post_dot) >= 2
                    and post_dot[0].opcode == "arith.add"
                    and post_dot[1].opcode == "arith.add"
                    and dot_value in post_dot[0].operands
                ):
                    candidate = next(
                        (name for name in post_dot[0].operands if name != dot_value),
                        None,
                    )
                    if (
                        candidate is not None
                        and candidate in context.variables
                        and candidate not in (a, b)
                    ):
                        c_matrix = candidate
                        dot_value = post_dot[0].results[0].name
                        post_dot = post_dot[1:]

                bias_add, *epilogue = post_dot
                if (
                    bias_add.opcode != "arith.add"
                    or len(bias_add.operands) != 2
                    or dot_value not in bias_add.operands
                    or normalize_dtype(bias_add.results[0].type.dtype)
                    != ("float16" if rounded_bias else "float32")
                ):
                    return None
                bias = next(
                    (name for name in bias_add.operands if name != dot_value), None
                )
                # baddbmm folds beta * C where C has the same 3-D (batch, m, n)
                # shape as the output: that is a per-batch C matrix, not a
                # broadcast bias.
                if bias is not None and len(
                    tuple(map(str, context.tensors[bias].source_shape))
                ) == 3:
                    c_matrix = bias
                    bias = None
                    bias_value = dot_value = bias_add.results[0].name
                else:
                    bias_value = bias_add.results[0].name

    required = {a, b, out} | ({bias} if bias else set())
    expected_vars = ({a, b} | ({bias} if bias else set())) | (
        {c_matrix} if c_matrix else set()
    )
    # A batched store keeps the whole (batch, m, n) output in one tile, so the
    # renderer's single writeback rounding is still the only conversion and a
    # unary epilogue over the FP32 accumulator stays exact.  A leading
    # narrowing cast (`acc.to(float16)`) is also fine: the renderer reproduces
    # it as an in-place round trip, so the epilogue sees exactly the FP16
    # values the reference sees (hardshrink-style thresholds depend on it).
    batched_store = len(tuple(map(str, context.tensors[out].source_shape))) == 3
    if (
        len(required) != (4 if bias else 3)
        or (c_matrix is not None and c_matrix in required)
        or set(context.variables) != expected_vars
        or (
            implicit_store
            and not (batched_store and (epilogue or c_matrix is not None))
            and (
                rounded_bias
                or c_matrix is not None
                or epilogue
                or (
                    bias is not None
                    and tuple(map(str, bias_add.results[0].type.shape)) != tile_shape
                )
            )
        )
    ):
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
        bias_value,
        epilogue,
        result,
        c_matrix,
        implicit_store,
    )


def render_small_matmul(context, gm):
    """Render a vector kernel for a proven single-tile FP16 addmm graph."""
    matched = _match_graph(context)
    if matched is None:
        return None
    (
        a,
        b,
        bias,
        out,
        rounded_bias,
        tile_shape,
        bias_value,
        epilogue,
        result,
        c_matrix,
        implicit_store,
    ) = matched
    names = (a, b, out) + ((bias,) if bias else ()) + ((c_matrix,) if c_matrix else ())
    if any(name not in gm for name in names):
        return None

    tensors = {name: context.tensors[name] for name in names}
    shapes = {
        name: tuple(map(str, tensor.source_shape)) for name, tensor in tensors.items()
    }
    sizes = {"16", "32", "64"}
    if any(_declared_dtype(tensor) != "float16" for tensor in tensors.values()):
        return None
    outer = tuple(map(str, context.outer_axes))
    three_dimensional = len(shapes[a]) == len(shapes[b]) == 3
    # Two different 3-D forms reach this renderer.
    #   * bmm: a, b and out share the (batch, m, n) shape. The batch axis stays
    #     on the outer grid, so every tile is one dense (m, n) matrix.
    #   * addbmm: a permuted (batch, inner, ...) operand is flattened into K
    #     before tiling, so the matmul itself is 2-D with K = batch * inner.
    batched = three_dimensional and shapes[out] == shapes[a]
    folded = three_dimensional and not batched and len(shapes[out]) == 2
    if batched:
        # Every tile must be a whole (m, n) matrix, i.e. the m/n axes carry a
        # single tile; only the batch axis may spread over the outer grid.
        batch, m, inner = shapes[a]
        _, _, n = shapes[b]
        if (
            not batch.isdecimal()
            or int(batch) < 2
            or inner not in sizes
            or shapes[b] != (batch, inner, n)
            or shapes[out] != (batch, m, n)
            or outer != (batch, "1", "1")
            # No bias in the batched form; an optional C matrix (baddbmm) rides
            # along as a per-batch (m, n) tile and is added before the epilogue.
            or bias is not None
            or (c_matrix is not None and shapes[c_matrix] != (batch, m, n))
        ):
            return None
        k = inner
    elif folded:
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
    if outer != ((batch, "1", "1") if batched else ("1", "1")):
        return None
    bias_1d = bias is not None and shapes[bias] == (n,)
    if (
        (bias is not None and shapes[bias] not in ((m, n), (n,)))
        or shapes[out] != (m, n)
    ) and not batched:
        return None
    if c_matrix is not None and shapes[c_matrix] != ((batch, m, n) if batched else (m, n)):
        return None

    import sympy

    i, j = sympy.symbols("value_0 value_1", integer=True)
    # The outer grid of a 3D bmm is (batch, 1, 1): ``outer_index`` *is* the
    # batch coordinate, so it stays a symbol instead of folding to zero.
    batch_symbol = sympy.Symbol("outer_index", integer=True)
    symbols = {
        "outer_index": batch_symbol if batched else 0,
        "extract_0_0": 0,
        "value_0": i,
        "value_1": j,
    }
    tile_offsets = (batch_symbol, i, j) if batched else (i, j)
    tile_layout = ("squeeze", "tile") if batched else ("tile",)
    if implicit_store:
        # The added form stages its bias and output directly. Prove their
        # logical coordinates before using the dense-storage guard below.
        for name in ((bias,) if bias else ()) + (out,):
            attrs = tensors[name].attrs or {}
            templates = attrs.get("access_templates", ())
            if (
                len(templates) != 1
                or attrs.get("custom_tiling")
                or tuple(attrs.get("layout_operations", ())) != tile_layout
            ):
                return None
            try:
                offsets = tuple(
                    sympy.sympify(str(offset), locals=symbols)
                    for offset in templates[0].get("offsets", ())
                )
            except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
                return None
            if offsets != tile_offsets:
                return None

    layouts = {}
    if batched:
        for name, logical in ((a, (m, inner)), (b, (inner, n))):
            layouts[name] = (
                ("expand", "squeeze", "tile"),
                (batch_symbol, i, j),
                logical,
            )
    elif folded:
        # addbmm folds the batch axis into K, so both operands keep the
        # flatten/permute chain that produced their 2-D view.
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
    # Only the matmul operands need their access template validated; the bias
    # (full tile or 1-D column broadcast) and the C matrix are staged by direct
    # DMA with a fixed layout, so their templates are irrelevant here.
    for name in (a, b):
        tensor = tensors[name]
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

    guard = dense_staging_memory_guard(
        context,
        (a, b)
        + ((bias,) if bias else ())
        + ((c_matrix,) if c_matrix else ()),
        (out,),
    )
    if guard == "false":
        return None
    rows, columns, depth = int(m), int(n), int(k)
    elements = 128 if not epilogue and columns == depth == 32 else 64
    rows_per_tile = elements // columns
    # Batching runs the row loop over the flattened (batch, m) domain, so a
    # block chunk must not straddle a batch boundary.
    if batched and rows % rows_per_tile:
        return None
    total_rows = rows * int(batch) if batched else rows
    # ``bias_value`` is the value carried by the ``sum`` buffer: the bias add's
    # result for the added form, the accumulator itself for a pure matmul.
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

    buffer_names = ("left", "right", "bias", "output") + (("c",) if c_matrix else ())
    for name in buffer_names:
        count = {"left": rows_per_tile * depth, "right": depth * columns}.get(
            name, elements
        )
        allocate(name, "half", count)
    allocate("right_t", "half", depth * columns)
    allocate("af", "float", rows_per_tile * depth)
    allocate("products", "float", min(depth, 64) * columns)
    allocate("bf", "float", depth * columns)
    allocate("cf", "float", elements)
    if c_matrix:
        allocate("cdf", "float", elements)
    if bias_1d:
        allocate("bdf", "float", columns)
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
    context.scheduled_metadata["ascendc_vector_total"] = total_rows * columns
    alignment = " && ".join(
        f"((uintptr_t){gm[name]} % 32ULL) == 0"
        for name in (a, b)
        + ((bias,) if bias else ())
        + ((c_matrix,) if c_matrix else ())
    )
    if c_matrix:
        # A batched C is dense in (batch, m, n), so the flattened row index
        # walks it linearly exactly like the A rows.
        c_span = "nt_rows * N" if batched else "M * N"
        c_global = (
            f"    AscendC::GlobalTensor<half> c_g;\n"
            f"    c_g.SetGlobalBuffer((__gm__ half*){gm[c_matrix]}, {c_span});\n"
        )
        c_copy = "        AscendC::DataCopy(c, c_g[first * N], ROWS * N);\n"
        c_cast = "        AscendC::Cast(cdf, c, AscendC::RoundMode::CAST_NONE, ROWS * N);\n"
        c_add = "        AscendC::Add(sum, sum, cdf, nt_elements);\n"
    else:
        c_global = c_copy = c_cast = c_add = ""
    if bias is not None and bias_1d:
        # A 1-D [N] bias is broadcast across the ROWS rows of the tile.
        bias_copy = (
            "        if (first == begin) {\n"
            "            AscendC::DataCopy(bias, bias_g, N);\n"
            "        }\n"
        )
        bias_cast = (
            "        if (first == begin) {\n"
            "            AscendC::Cast(bdf, bias, AscendC::RoundMode::CAST_NONE, N);\n"
            "        }\n"
        )
        bias_add = (
            "        for (int row = 0; row < ROWS; ++row) {\n"
            "            AscendC::Add(sum[row * N], sum[row * N], bdf, N);\n"
            "        }\n"
        )
    elif bias is not None:
        bias_copy = "        AscendC::DataCopy(bias, bias_g[first * N], ROWS * N);\n"
        bias_cast = (
            "        AscendC::Cast(cf, bias, AscendC::RoundMode::CAST_NONE, ROWS * N);\n"
        )
        bias_add = "        AscendC::Add(sum, sum, cf, nt_elements);\n"
    else:
        # A pure matmul has no bias: ``sum`` already holds the reduction result.
        bias_copy = bias_cast = bias_add = ""
    bias_global = (
        f"    bias_g.SetGlobalBuffer((__gm__ half*){gm[bias]}, "
        f"{n if bias_1d else 'M * N'});\n"
        if bias is not None
        else ""
    )
    if batched:
        a_span, b_span, o_span = "nt_rows * K", "batch * K * N", "nt_rows * N"
        right_global = "    int nt_loaded_batch = -1;\n"
        row_decode = (
            "        // Rows are batch-major and ROWS divides M, so a chunk never\n"
            "        // straddles a batch: B reloads once per batch boundary.\n"
            "        const int nt_row_batch = first / M;\n"
            "        const bool nt_reload = nt_row_batch != nt_loaded_batch;\n"
        )
        right_copy = (
            "        if (nt_reload) {\n"
            "            AscendC::DataCopy(right, right_g[nt_row_batch * K * N], K * N);\n"
            "            nt_loaded_batch = nt_row_batch;\n"
            "        }\n"
        )
        left_copy = (
            "        // The dense guard proves stride_1 == K inside a batch and\n"
            "        // stride_0 == M * K across batches, so ``first * K`` is linear.\n"
            "        AscendC::DataCopy(left, left_g[first * K], ROWS * K);\n"
        )
    else:
        a_span, b_span, o_span = "M * K", "K * N", "M * N"
        right_global = ""
        row_decode = "        const bool nt_reload = first == begin;\n"
        right_copy = (
            "        if (nt_reload) {\n"
            "            AscendC::DataCopy(right, right_g, K * N);\n"
            "        }\n"
        )
        if int(k) == 1:
            left_copy = (
                "        AscendC::DataCopyPad(left, left_g[first],\n"
                "                            AscendC::DataCopyExtParams{1, ROWS * sizeof(half), 0, 0, 0},\n"
                "                            AscendC::DataCopyPadExtParams<half>{false, 0, 0, (half)0});\n"
            )
        elif folded and int(batch) > 1:
            # The flattened K axis interleaves batches, so gather one row at a
            # time with the block-strided copy the permuted view needs.
            left_copy = (
                "        constexpr int blocks_per_batch = inner * sizeof(half) / 32;\n"
                "        for (int row = 0; row < ROWS; ++row) {\n"
                "            AscendC::DataCopy(left[row * K], left_g[(first + row) * inner],\n"
                "                              AscendC::DataCopyParams(batch, blocks_per_batch,\n"
                "                                                      (M - 1) * blocks_per_batch, 0));\n"
                "        }\n"
            )
        else:
            left_copy = "        AscendC::DataCopy(left, left_g[first * K], ROWS * K);\n"
    return f"""if (({guard}) && ({alignment}) && ((uintptr_t){gm[out]} % 128ULL) == 0) {{
    constexpr int M = {m}, N = {n}, K = {k};
    constexpr int batch = {batch}, inner = {inner};
    constexpr int dot_width = K > 64 ? 64 : K;
    constexpr int nt_elements = {elements};
    constexpr int nt_mask_elements = nt_elements;
    constexpr int nt_rows = {total_rows};
    constexpr int ROWS = nt_elements / N;
    const int block = (int)GetBlockIdx();
    const int blocks = (int)GetBlockNum();
    const int begin = block * ROWS;
    const int stride = blocks * ROWS;
    if (block >= blocks || begin >= nt_rows) {{ return; }}
    AscendC::InitSocState();
    {chr(10).join(buffers)}
    AscendC::GlobalTensor<half> left_g, right_g, bias_g, output_g;
    left_g.SetGlobalBuffer((__gm__ half*){gm[a]}, {a_span});
    right_g.SetGlobalBuffer((__gm__ half*){gm[b]}, {b_span});
{bias_global}    output_g.SetGlobalBuffer((__gm__ half*){gm[out]}, {o_span});
{c_global}{right_global}    for (int first = begin; first < nt_rows; first += stride) {{
{row_decode}{right_copy}{left_copy}
{c_copy}{bias_copy}        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if (nt_reload) {{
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
{bias_cast}{c_cast}        if constexpr (K == 1) {{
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
{c_add}{bias_add}        {cast_sum_to_half}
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
