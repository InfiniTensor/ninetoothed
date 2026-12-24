"""Pure expression helpers shared by backend emitters."""

import ast
import os
import re
from collections.abc import Mapping

from ninetoothed.dtype import normalize_dtype as _normalize_dtype


def default_strides(shape: tuple[str, ...]) -> tuple[str, ...]:
    strides: list[str] = []
    acc = "1"

    for dim in reversed(shape):
        strides.append(acc)
        acc = dim if is_one_expr(acc) else f"({dim}) * ({acc})"
    return tuple(reversed(strides))


def is_zero_expr(expr: str) -> bool:
    return expr.strip("() ") == "0"


def is_one_expr(expr: str) -> bool:
    return expr.strip("() ") == "1"


def replace_index_symbol(expr: str, value: str) -> str:
    return re.sub(r"\bindex\b", f"({value})", expr)


def replace_symbols(expr: str, replacements: Mapping[str, str]) -> str:
    for name in sorted(replacements, key=len, reverse=True):
        expr = re.sub(rf"\b{re.escape(name)}\b", f"({replacements[name]})", expr)
    return expr


def shape_dim(axes: tuple[str, ...], dim) -> str:
    dim = int(dim or 0)

    if dim < 0:
        dim += len(axes)
    return axes[dim]


def stride_dim(axes: tuple[str, ...], dim) -> str:
    dim = int(dim or 0)

    if dim < 0:
        dim += len(axes)

    if dim >= len(axes):
        return "1"
    return product(axes[dim + 1 :])


def linearized_index(indices: tuple[str, ...], axes: tuple[str, ...]) -> str:
    if len(indices) == 1 and len(axes) <= 1:
        return indices[0]

    terms: list[str] = []

    for position, index in enumerate(indices):
        stride = product(axes[position + 1 :])
        terms.append(f"({index}) * ({stride})" if stride != "1" else f"({index})")
    return " + ".join(terms) if terms else "index"


def product(terms: tuple[str, ...]) -> str:
    items = tuple(str(term) for term in terms if str(term) not in {"", "1"})

    return " * ".join(factor(item) for item in items) if items else "1"


def factor(term: str) -> str:
    return term if valid_symbol(term) or term.isdecimal() else f"({term})"


def rewrite_index_math(expr: str, *, c_style: bool) -> str:
    previous = None
    current = expr

    while current != previous:
        previous = current
        current = _rewrite_named_call(
            current,
            "Mod",
            lambda args: f"(({args[0]}) % ({args[1]}))" if len(args) == 2 else None,
        )
        current = _rewrite_named_call(
            current,
            "floor",
            lambda args: (
                _rewrite_floor_arg(args[0], c_style=c_style) if len(args) == 1 else None
            ),
        )
    return current


def _rewrite_floor_arg(arg: str, *, c_style: bool) -> str:
    split = split_top_level_binary(arg, "/")

    if split is None:
        return f"floor({arg})"

    lhs, rhs = split
    operator = "/" if c_style else "//"

    return f"(({lhs}) {operator} ({rhs}))"


def _rewrite_named_call(expr: str, name: str, render) -> str:
    result: list[str] = []
    cursor = 0
    prefix = f"{name}("

    while True:
        start = expr.find(prefix, cursor)

        if start < 0:
            result.append(expr[cursor:])
            break

        result.append(expr[cursor:start])
        args_start = start + len(prefix)
        args_end = _matching_paren(expr, args_start - 1)

        if args_end is None:
            result.append(expr[start:])
            break

        args = _split_call_args(expr[args_start:args_end])
        rendered = render(args)
        result.append(expr[start : args_end + 1] if rendered is None else rendered)
        cursor = args_end + 1
    return "".join(result)


def _matching_paren(expr: str, open_index: int) -> int | None:
    depth = 0

    for index in range(open_index, len(expr)):
        if expr[index] == "(":
            depth += 1
        elif expr[index] == ")":
            depth -= 1

            if depth == 0:
                return index
    return None


def _split_call_args(args: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0

    for index, char in enumerate(args):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(args[start:index].strip())
            start = index + 1

    tail = args[start:].strip()

    if tail:
        parts.append(tail)
    return parts


def split_top_level_binary(expr: str, operator: str) -> tuple[str, str] | None:
    depth = 0

    for index, char in enumerate(expr):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == operator and depth == 0:
            return expr[:index].strip(), expr[index + 1 :].strip()
    return None


def integer_expr(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+", value))


def valid_symbol(value: str) -> bool:
    return value.isidentifier()


def symbols_in_text(value: str) -> tuple[str, ...]:
    excluded = {
        "True",
        "False",
        "None",
        "index",
        "outer_index",
        "floor",
        "ceil",
        "ceiling",
        "Mod",
    }

    return tuple(
        symbol
        for symbol in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", value)
        if symbol not in excluded
        and not re.fullmatch(r"value_\d+", symbol)
        and not re.fullmatch(r"extract_\d+_\d+", symbol)
    )


def normalize_dtype(dtype: str | None) -> str:
    return _normalize_dtype(dtype) or "float32"


__all__ = [
    "default_strides",
    "integer_expr",
    "is_one_expr",
    "is_zero_expr",
    "linearized_index",
    "normalize_dtype",
    "product",
    "replace_index_symbol",
    "replace_symbols",
    "rewrite_index_math",
    "shape_dim",
    "split_top_level_binary",
    "stride_dim",
    "symbols_in_text",
    "valid_symbol",
]


def c_integer_expr(expr: str) -> str:
    previous = None
    current = rewrite_index_math(expr, c_style=True).replace("//", "/")
    current = re.sub(r"\bTrue\b", "true", current)
    current = re.sub(r"\bFalse\b", "false", current)
    pattern = re.compile(r"floor\(\(([^()]+)\)/([A-Za-z_][A-Za-z0-9_]*)\)")

    while current != previous:
        previous = current
        current = pattern.sub(r"((\1)/(\2))", current)
    return current


#: 平铺下标折叠：把 ``(x % T) + T * (x // T)`` 换回 ``x``（T > 0，数学恒等）。
#:
#: 平铺会把一维线性下标拆成 (行, 列) 再拼回去，于是**每个元素**都要两次整数除/模；
#: GPU 没有整数除法指令（一次约 20-30 周期），1 M 元素的点式算子会因此掉出带宽上限。
#:
#: 实现要点：
#: 1. 用 AST 匹配，不用正则——括号在 AST 里已经消掉，加法左结合也能摊平；
#: 2. ``col_offset`` 是 **UTF-8 字节偏移**且**不含外层括号**，所以按字节切片，
#:    再把跨度向外扩到配对的 ``(``/``)``，保证替换后不残留半截括号；
#: 3. 按偏移从后往前替换，不改变任何优先级。
#: ``NINETOOTHED_FLAT_INDEX_COLLAPSE=0`` 可关。
_FLAT_INDEX_COLLAPSE = os.environ.get("NINETOOTHED_FLAT_INDEX_COLLAPSE", "1") != "0"


def _flatten_add(node: "ast.AST") -> list["ast.AST"]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _flatten_add(node.left) + _flatten_add(node.right)

    return [node]


def _module_term(node: "ast.AST") -> tuple[str, int] | None:
    """``x % T`` → ``("x", T)``。"""

    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod)):
        return None

    if not (isinstance(node.left, ast.Name) and isinstance(node.right, ast.Constant)):
        return None

    tile = node.right.value

    if not isinstance(tile, int) or isinstance(tile, bool) or tile <= 0:
        return None

    return node.left.id, tile


def _product_term(node: "ast.AST") -> tuple[str, int] | None:
    """``T * (x // T)`` 或 ``(x // T) * T`` → ``("x", T)``。"""

    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)):
        return None

    for factor, divisor in ((node.left, node.right), (node.right, node.left)):
        if not (isinstance(divisor, ast.BinOp) and isinstance(divisor.op, ast.FloorDiv)):
            continue

        if not (isinstance(divisor.left, ast.Name) and isinstance(divisor.right, ast.Constant)):
            continue

        if not isinstance(factor, ast.Constant):
            continue

        tile = divisor.right.value

        if not isinstance(tile, int) or isinstance(tile, bool) or tile <= 0:
            continue

        if factor.value == tile:
            return divisor.left.id, tile

    return None


def _node_offsets(node: "ast.AST", line_offsets: list[int]) -> tuple[int, int] | None:
    if node.end_lineno is None or node.end_col_offset is None:
        return None

    return (
        line_offsets[node.lineno - 1] + node.col_offset,
        line_offsets[node.end_lineno - 1] + node.end_col_offset,
    )


def collapse_flat_index(source: str) -> str:
    """对整份生成的源码做一次平铺下标折叠；无法解析时原样返回。"""

    if not _FLAT_INDEX_COLLAPSE or "//" not in source:
        return source

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source

    raw = source.encode("utf-8")
    line_offsets = [0]
    accumulated = 0

    for line in raw.split(b"\n"):
        accumulated += len(line) + 1
        line_offsets.append(accumulated)

    spans: list[tuple[int, int, str]] = []

    for node in ast.walk(tree):
        terms = _flatten_add(node)

        if len(terms) < 2:
            continue

        for index in range(len(terms) - 1):
            left, right = terms[index], terms[index + 1]

            for module_hit, product_hit in (
                (_module_term(left), _product_term(right)),
                (_product_term(left), _module_term(right)),
            ):
                if module_hit is None or product_hit is None or module_hit != product_hit:
                    continue

                start = _node_offsets(left, line_offsets)
                end = _node_offsets(right, line_offsets)

                if start is None or end is None:
                    continue

                begin, finish = start[0], end[1]

                # AST 的列偏移不含外层括号，且可能落在括号内侧——
                # 用括号收支把跨度补平：多一个 `)` 就往左吃一个 `(`，反之往右吃 `)`。
                balance = raw[begin:finish].count(b"(") - raw[begin:finish].count(b")")

                while balance < 0 and begin > 0:
                    begin -= 1
                    balance += 1 if raw[begin : begin + 1] == b"(" else -1

                while balance > 0 and finish < len(raw):
                    balance += 1 if raw[finish : finish + 1] == b"(" else -1
                    finish += 1

                spans.append((begin, finish, module_hit[0]))
                break


    if not spans:
        return source

    spans.sort()
    kept: list[tuple[int, int, str]] = []

    for span in spans:
        if kept and span[0] < kept[-1][1]:
            continue

        kept.append(span)

    for begin, finish, name in reversed(kept):
        raw = raw[:begin] + name.encode("utf-8") + raw[finish:]

    return raw.decode("utf-8")
