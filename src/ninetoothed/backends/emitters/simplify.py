"""Integer expression simplification for emitters.

生成代码里经常出现形如

    (N - (N - 1) - 1 + N - 1) // N + 1

的表达式，它是"分块数"之类的推导式，代数上恒等于 1，但会以字符串形式
原样进入掩码和索引，导致单行源码可达 8 KB，且多次重复。

本模块提供一个**保守**的化简器：只做代数上绝对安全的变换
（常数折叠、线性项合并、乘 1 / 加 0 / 整除 1 等恒等式、重复合取项去重），
解析不了的一律原样返回，保证不会改变语义。
"""

from __future__ import annotations

import re

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER = re.compile(r"\d+")
_COMPARISONS = (">=", "<=", "==", "!=", ">", "<")
_TOKEN = re.compile(
    r"\s*(?:(?P<number>\d+)"
    r"|(?P<ident>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
    r"|(?P<op>//|\*\*|[-+*/%()<>=!&|,]))"
)


class Unsupported(Exception):
    """表达式超出本化简器的安全范围。"""


# --------------------------------------------------------------------------- #
# 词法
# --------------------------------------------------------------------------- #
def _tokenize(text: str) -> list[tuple[str, str]]:
    text = text.strip()
    tokens: list[tuple[str, str]] = []
    position = 0

    while position < len(text):
        match = _TOKEN.match(text, position)

        if match is None:
            raise Unsupported(f"无法识别：{text[position:position + 16]!r}")

        position = match.end()

        if match.group("number") is not None:
            tokens.append(("number", match.group("number")))
        elif match.group("ident") is not None:
            tokens.append(("ident", match.group("ident")))
        else:
            tokens.append(("op", match.group("op")))

    tokens.append(("end", ""))
    return tokens


# --------------------------------------------------------------------------- #
# 语法树
# --------------------------------------------------------------------------- #
class Node:
    __slots__ = ()


class Int(Node):
    __slots__ = ("value",)

    def __init__(self, value: int):
        self.value = value


class Sym(Node):
    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = name


class Call(Node):
    __slots__ = ("name", "args")

    def __init__(self, name: str, args: tuple[Node, ...]):
        self.name = name
        self.args = args


class Sum(Node):
    __slots__ = ("terms", "constant")

    def __init__(self, terms: dict[str, tuple[int, Node]], constant: int):
        self.terms = terms
        self.constant = constant


class Prod(Node):
    __slots__ = ("left", "right")

    def __init__(self, left: Node, right: Node):
        self.left = left
        self.right = right


class FloorDiv(Node):
    __slots__ = ("left", "right")

    def __init__(self, left: Node, right: Node):
        self.left = left
        self.right = right


class Mod(Node):
    __slots__ = ("left", "right")

    def __init__(self, left: Node, right: Node):
        self.left = left
        self.right = right


class Compare(Node):
    __slots__ = ("op", "left", "right")

    def __init__(self, op: str, left: Node, right: Node):
        self.op = op
        self.left = left
        self.right = right


# --------------------------------------------------------------------------- #
# 渲染（尽量少括号）
# --------------------------------------------------------------------------- #
_ATOMIC_TEXT = re.compile(r"-?\d+\Z|[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]*\])?\Z|"
                          r"[A-Za-z_][A-Za-z0-9_]*\(.*\)\Z")


def _wrap(node: Node) -> str:
    """原子（常量/符号/调用）不加括号；复合表达式加括号。

    ``FloorDiv`` / ``Mod`` / ``Compare`` 的 ``render`` **本身已经带一层括号**，
    所以这里不能无条件再包一层——否则会渲染出 ``((2 % N))`` 这种冗余括号，
    使得"化简两次"和"化简一次"结果不同（幂等性被破坏）。
    退化成一个原子的复合节点（例如只剩一项的求和）同样不加括号。
    """
    text = render(node, top=True)

    if isinstance(node, (Int, Sym, Call)):
        return text

    if _is_single_group(text) or _ATOMIC_TEXT.match(text):
        return text

    return f"({text})"


def _negative(term: Node, body: str) -> str:
    """给操作数加负号，用尽量少的括号（``body`` 可能已经自带一层）。"""
    if _is_atom(term) or _is_single_group(body):
        return f"-{body}"
    return f"-({body})"


def render(node: Node, top: bool = True) -> str:
    if isinstance(node, Int):
        return str(node.value)

    if isinstance(node, Sym):
        return node.name

    if isinstance(node, Call):
        return f"{node.name}({', '.join(render(arg) for arg in node.args)})"

    if isinstance(node, Sum):
        parts: list[str] = []
        items = sorted(node.terms.items())

        for _, (coefficient, term) in items:
            body = _wrap(term)

            if coefficient == 1:
                parts.append(body)
            elif coefficient == -1:
                parts.append(_negative(term, body))
            elif coefficient < 0:
                parts.append(f"-{abs(coefficient)}*{body}")
            else:
                parts.append(f"{coefficient}*{body}")

        if node.constant != 0 or not parts:
            if not parts:
                parts.append(str(node.constant))
            elif node.constant > 0:
                parts.append(str(node.constant))
            elif node.constant < 0:
                parts.append(f"- {-node.constant}")

        text = " + ".join(parts)
        text = text.replace("+ -(", "- (").replace("+ - ", "- ")
        return f"({text})" if not top else text

    if isinstance(node, Prod):
        return f"{_wrap(node.left)} * {_wrap(node.right)}"

    if isinstance(node, FloorDiv):
        return f"({_wrap(node.left)} // {_wrap(node.right)})"

    if isinstance(node, Mod):
        return f"({_wrap(node.left)} % {_wrap(node.right)})"

    if isinstance(node, Compare):
        return f"({_wrap(node.left)} {node.op} {_wrap(node.right)})"

    raise Unsupported("未知节点")


def _is_atom(node: Node) -> bool:
    return isinstance(node, (Int, Sym, Call))


# --------------------------------------------------------------------------- #
# 智能构造器（化简的核心）
# --------------------------------------------------------------------------- #
def make_int(value: int) -> Node:
    return Int(value)


def make_sum(left: Node, right: Node) -> Node:
    terms: dict[str, tuple[int, Node]] = {}
    constant = 0

    for node, sign in ((left, 1), (right, 1)):
        if isinstance(node, Int):
            constant += sign * node.value
        elif isinstance(node, Sum):
            constant += sign * node.constant

            for key, (coefficient, term) in node.terms.items():
                previous = terms.get(key)
                merged = sign * coefficient + (previous[0] if previous else 0)

                if merged == 0:
                    terms.pop(key, None)
                else:
                    terms[key] = (merged, previous[1] if previous else term)
        else:
            key = render(node)
            previous = terms.get(key)
            merged = sign + (previous[0] if previous else 0)

            if merged == 0:
                terms.pop(key, None)
            else:
                terms[key] = (merged, node)

    terms = _cancel_div_mod(terms)

    if not terms:
        return Int(constant)

    if len(terms) == 1 and constant == 0:
        (coefficient, term), = terms.values()

        if coefficient == 1:
            return term

    return Sum(terms, constant)


def _cancel_div_mod(terms: dict[str, tuple[int, Node]]) -> dict[str, tuple[int, Node]]:
    """重写 ``(a // b) * b + a % b`` 为 ``a``。

    这是 Python floor 除法的定义式：对**任意整数** ``a`` 和任意 ``b != 0`` 都精确成立
    （负数也一样），所以是恒等变换而不是近似。发射器生成的线性化地址恰好是这一形态
    （把一维下标拆成行列再拼回来），化简掉之后地址里不再有除法和取模。

    只在 ``b`` 是符号时处理：``b`` 是常量时 ``make_floor_div`` / ``make_mod`` 已经折叠过。
    除法/取模本身要求 ``b != 0`` 才有定义，所以这条前提不额外增加假设。
    """
    if len(terms) < 2:
        return terms

    keys = list(terms)

    for index, first in enumerate(keys):
        for second in keys[index + 1 :]:
            inner = _scaled_floor_of(terms[first], terms[second])

            if inner is None:
                continue

            del terms[first]
            del terms[second]

            key = render(inner)
            previous = terms.get(key)
            merged = 1 + (previous[0] if previous else 0)

            if merged == 0:
                terms.pop(key, None)
            else:
                terms[key] = (merged, previous[1] if previous else inner)
            return terms

    return terms


def _scaled_floor_of(
    left: tuple[int, Node], right: tuple[int, Node]
) -> Node | None:
    """若 ``left``/``right`` 合起来是 ``(a // b) * b + a % b``，返回 ``a``。"""
    for packed, remainder in (left, right), (right, left):
        if packed[0] != 1 or remainder[0] != 1:
            continue

        product, mod = packed[1], remainder[1]

        if not isinstance(product, Prod) or not isinstance(mod, Mod):
            continue

        divisor = product.right

        if not isinstance(divisor, Sym) or isinstance(mod.right, Sym) is False:
            continue

        if render(mod.right) != render(divisor):
            continue

        if not isinstance(product.left, FloorDiv):
            continue

        if render(product.left.right) != render(divisor):
            continue

        if render(product.left.left) != render(mod.left):
            continue
        return mod.left
    return None


def negate(node: Node) -> Node:
    return make_mul(Int(-1), node)


def make_mul(left: Node, right: Node) -> Node:
    if isinstance(left, Int) and isinstance(right, Int):
        return Int(left.value * right.value)

    if isinstance(left, Int) and left.value == 1:
        return right

    if isinstance(right, Int) and right.value == 1:
        return left

    # 注意：这里**不做** ``0 * x -> 0`` 化简。
    # 上游 #99（2025-11-04 合并）专门撤销了 Symbol 乘零的化简，
    # 因为它会让某些零长度/广播场景丢失符号依赖（tests/test_expand.py）。
    # 保持与上游一致，避免把已修复的问题再引回来。
    #
    # ``0 * (a + b)`` 也必须保持乘积形态，不能再摊开成 ``0*a + 0*b``：
    # 摊开后的零系数项会在下一轮被 ``make_sum`` 当成抵消掉，于是
    # ``simplify`` 迭代两次的结果不同（第二遍直接变成 0），正是 #99 要防的。
    # 左右两侧的零都要走这里，否则 ``b * 0`` 与 ``0 * b`` 会渲染成不同形态。
    if (isinstance(left, Int) and left.value == 0) or (
        isinstance(right, Int) and right.value == 0
    ):
        return Prod(left, right)

    if isinstance(left, Int) and isinstance(right, Sum):
        terms = {
            key: (left.value * coefficient, term)
            for key, (coefficient, term) in right.terms.items()
        }

        if not terms:
            return Int(left.value * right.constant)

        return Sum(terms, left.value * right.constant)

    if isinstance(right, Int) and isinstance(left, Sum):
        return make_mul(right, left)

    # 整数 × 普通节点 → 单系数项（保证 x 与 -x 能合并）
    if isinstance(left, Int):
        return Sum({render(right): (left.value, right)}, 0)

    if isinstance(right, Int):
        return Sum({render(left): (right.value, left)}, 0)

    return Prod(left, right)


def make_floor_div(left: Node, right: Node) -> Node:
    if isinstance(right, Int):
        if right.value == 1:
            return left

        if right.value <= 0:
            raise Unsupported("非正除数的整除")

        if isinstance(left, Int):
            return Int(left.value // right.value)

    if isinstance(left, Int) and left.value == 0:
        if isinstance(right, Int) and right.value > 0:
            return Int(0)

    # Tensor extents are positive: ``n // n == 1`` and ``(n - 1) // n == 0``.
    # Generated tile masks contain ``ceil(n / n)`` as ``(n - 1) // n + 1``;
    # folding it removes the division and lets the surrounding mask collapse.
    if isinstance(right, Sym):
        if render(left) == right.name:
            return Int(1)

        if isinstance(left, Sum) and left.constant == -1 and len(left.terms) == 1:
            coefficient, term = next(iter(left.terms.values()))

            if coefficient == 1 and render(term) == right.name:
                return Int(0)

    return FloorDiv(left, right)


def make_mod(left: Node, right: Node) -> Node:
    if isinstance(right, Int):
        if right.value == 1:
            return Int(0)

        if right.value <= 0:
            raise Unsupported("非正除数的取模")

        if isinstance(left, Int):
            return Int(left.value % right.value)

    if isinstance(right, Sym) and render(left) == right.name:
        return Int(0)

    return Mod(left, right)


# --------------------------------------------------------------------------- #
# 解析
# --------------------------------------------------------------------------- #
class _Parser:
    def __init__(self, text: str):
        self.tokens = _tokenize(text)
        self.index = 0

    def peek(self) -> tuple[str, str]:
        return self.tokens[self.index]

    def take(self) -> tuple[str, str]:
        token = self.tokens[self.index]
        self.index += 1
        return token

    def expect(self, value: str) -> None:
        kind, token = self.take()

        if token != value:
            raise Unsupported(f"期望 {value!r}，实际 {token!r}")

    # ---- 表达式 ---------------------------------------------------------- #
    def parse_expression(self) -> Node:
        node = self.parse_term()

        while True:
            kind, token = self.peek()

            if kind == "op" and token == "+":
                self.take()
                node = make_sum(node, self.parse_term())
            elif kind == "op" and token == "-":
                self.take()
                node = make_sum(node, negate(self.parse_term()))
            else:
                return node

    def parse_term(self) -> Node:
        node = self.parse_unary()

        while True:
            kind, token = self.peek()

            if kind == "op" and token == "*":
                self.take()
                node = make_mul(node, self.parse_unary())
            elif kind == "op" and token == "//":
                self.take()
                node = make_floor_div(node, self.parse_unary())
            elif kind == "op" and token == "%":
                self.take()
                node = make_mod(node, self.parse_unary())
            elif kind == "op" and token == "/":
                raise Unsupported("真除法不在整数表达式范围内")
            else:
                return node

    def parse_unary(self) -> Node:
        kind, token = self.peek()

        if kind == "op" and token == "-":
            self.take()
            return negate(self.parse_unary())

        if kind == "op" and token == "+":
            self.take()
            return self.parse_unary()

        return self.parse_atom()

    def parse_atom(self) -> Node:
        kind, token = self.take()

        if kind == "number":
            return Int(int(token))

        if kind == "ident":
            if self.peek() == ("op", "("):
                self.take()
                args: list[Node] = []

                if self.peek() != ("op", ")"):
                    args.append(self.parse_expression())

                    while self.peek() == ("op", ","):
                        self.take()
                        args.append(self.parse_expression())

                self.expect(")")
                return Call(token, tuple(args))

            return Sym(token)

        if kind == "op" and token == "(":
            node = self.parse_expression()
            self.expect(")")
            return node

        raise Unsupported(f"意外的记号 {token!r}")


def parse(text: str) -> Node:
    parser = _Parser(text)
    node = parser.parse_expression()

    if parser.peek()[0] != "end":
        raise Unsupported("表达式未完全解析")

    return node


# --------------------------------------------------------------------------- #
# 对外接口
# --------------------------------------------------------------------------- #
def simplify_arithmetic(text: str) -> str:
    """化简一段纯算术表达式；失败时原样返回。"""
    original = text.strip()

    if not original:
        return text

    try:
        simplified = render(parse(original), top=True)
    except (Unsupported, RecursionError):
        return text

    return simplified if simplified else text


_AND_SPLIT = re.compile(r"\s&\s")


def _strip_outer_parens(text: str) -> str:
    """去掉整体包裹的括号：``((a) & (b))`` -> ``(a) & (b)``。"""
    stripped = text.strip()

    while stripped.startswith("(") and stripped.endswith(")"):
        depth = 0
        balanced = True

        for index, char in enumerate(stripped):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1

                if depth == 0 and index != len(stripped) - 1:
                    balanced = False
                    break

        if not balanced:
            break

        stripped = stripped[1:-1].strip()

    return stripped


def _split_top_level(text: str, operator: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0

    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == operator and depth == 0:
            parts.append(text[start:index])
            start = index + 1

    parts.append(text[start:])

    return [part.strip() for part in parts if part.strip()]


def _simplify_condition(text: str) -> str:
    """递归化简条件表达式：支持 ``a & (b & c)`` 这样的嵌套结构。

    逐项容错：某个合取项解析不了（例如含下标 ``x[:, None]``）时，
    保留该项原文，其余项照常化简——避免一个坏项让 8KB 的掩码整体放弃。
    """
    body = _strip_outer_parens(text)

    if "|" in body:
        raise Unsupported("含析取，保持原样")

    parts = _split_top_level(body, "&")

    if len(parts) > 1:
        simplified: list[str] = []
        any_failed = False

        for part in parts:
            try:
                result = _simplify_condition(part)
            except (Unsupported, RecursionError):
                any_failed = True
                result = part.strip()

            if result == "False":
                return "False"

            if result == "True":
                continue

            if result not in simplified:
                simplified.append(result)

        if not simplified:
            return "True"

        if len(simplified) == 1:
            # A lone survivor *is* the whole condition, so re-wrapping it would
            # make the result depend on how many simplification passes ran.
            return simplified[0]

        joined = " & ".join(_parenthesize(item) for item in simplified)

        if any_failed and joined == text.strip():
            raise Unsupported("没有任何一项被化简")

        return joined

    for operator in _COMPARISONS:
        position = _find_top_level(body, operator)

        if position is None:
            continue

        left = body[:position]
        right = body[position + len(operator) :]
        left_node = parse(left)
        right_node = parse(right)
        left_text = render(left_node, top=True)
        right_text = render(right_node, top=True)

        if isinstance(left_node, Int) and isinstance(right_node, Int):
            value = {
                ">=": left_node.value >= right_node.value,
                "<=": left_node.value <= right_node.value,
                ">": left_node.value > right_node.value,
                "<": left_node.value < right_node.value,
                "==": left_node.value == right_node.value,
                "!=": left_node.value != right_node.value,
            }[operator]
            return "True" if value else "False"

        return f"({left_text}) {operator} ({right_text})"

    node = parse(body)

    if isinstance(node, Int):
        return "True" if node.value != 0 else "False"

    return render(node, top=True)


def simplify_conditional(text: str) -> str:
    """化简条件表达式；失败时原样返回。"""
    original = text.strip()

    if not original:
        return text

    try:
        return _simplify_condition(original)
    except (Unsupported, RecursionError):
        return text


def _simplify_conjunct(part: str) -> str:
    part = _strip_outer_parens(part)

    for operator in _COMPARISONS:
        position = _find_top_level(part, operator)

        if position is None:
            continue

        left = part[:position]
        right = part[position + len(operator) :]
        left_node = parse(left)
        right_node = parse(right)
        left_text = render(left_node, top=True)
        right_text = render(right_node, top=True)

        if isinstance(left_node, Int) and isinstance(right_node, Int):
            value = {
                ">=": left_node.value >= right_node.value,
                "<=": left_node.value <= right_node.value,
                ">": left_node.value > right_node.value,
                "<": left_node.value < right_node.value,
                "==": left_node.value == right_node.value,
                "!=": left_node.value != right_node.value,
            }[operator]
            return "True" if value else "False"

        return f"({left_text}) {operator} ({right_text})"

    node = parse(part)

    if isinstance(node, Int):
        return "True" if node.value != 0 else "False"

    return render(node, top=True)


def _find_top_level(text: str, operator: str) -> int | None:
    depth = 0
    index = 0

    while index < len(text):
        char = text[index]

        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif depth == 0 and text.startswith(operator, index):
            return index

        index += 1

    return None


def _is_single_group(text: str) -> bool:
    """判断 text 是否恰好被一对括号整体包裹。"""
    if len(text) < 2 or not text.startswith("(") or not text.endswith(")"):
        return False

    depth = 0

    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1

            if depth == 0:
                return index == len(text) - 1

    return False


def _parenthesize(text: str) -> str:
    stripped = text.strip()

    if _is_single_group(stripped):
        return stripped

    # 普通符号、调用、数字不需要括号；其余必须加，否则和 & 的优先级会乱。
    if re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_.]*|[A-Za-z_][A-Za-z0-9_.]*\(.*\)|\d+", stripped, re.S
    ) and _is_single_group(f"({stripped})"):
        return stripped

    return f"({stripped})"


def simplify(expression: str | None) -> str | None:
    """入口：能化简就化简，不能就原样返回。

    区分两种上下文：条件（mask / 谓词）与算术（索引 / 偏移）。
    只有条件上下文才允许把常量折叠成 ``True`` / ``False``；
    算术上下文返回 ``False`` 会生成 ``ptr + False`` 这种错误代码。

    结果按输入字符串记忆化（hash-consing 的简化版）：同一表达式在生成代码里
    往往重复出现几十次，避免重复做词法+语法分析。
    """
    if not expression:
        return expression

    text = expression.strip()
    cached = _cache.get(text)

    if cached is not None:
        return cached

    result = _simplify_uncached(text)

    if len(_cache) < _CACHE_LIMIT:
        _cache[text] = result

    return result


def _simplify_uncached(text: str) -> str:
    # C 系后端（ascendc / bangc / cuda C++）用 ``&&`` / ``||``。
    # 本化简器只认 Python 风格的 ``&``，误拆逻辑与会改变语义，直接放行。
    if "&&" in text or "||" in text:
        return text

    protected, substitutions = _protect_subscripts(text)
    body = _strip_outer_parens(protected)
    conditional = len(_split_top_level(body, "&")) > 1 or any(
        _find_top_level(body, operator) is not None for operator in _COMPARISONS
    )

    try:
        if conditional:
            result = _simplify_condition(protected)
        else:
            result = simplify_arithmetic(protected)
    except (Unsupported, RecursionError):
        return text

    return _restore_subscripts(result, substitutions)


_SUBSCRIPT = re.compile(r"([A-Za-z_][A-Za-z0-9_.]*)((?:\[[^\[\]]*\])+)")


def _protect_subscripts(text: str) -> tuple[str, dict[str, str]]:
    """把 ``x[:, None]`` 这类下标整体替换成占位符，避免解析器拒绝。

    返回 (替换后的文本, 占位符→原文 的映射)。
    """
    substitutions: dict[str, str] = {}

    def replace(match: re.Match) -> str:
        placeholder = f"_ntsub_{len(substitutions)}"
        substitutions[placeholder] = match.group(0)
        return placeholder

    return _SUBSCRIPT.sub(replace, text), substitutions


def _restore_subscripts(text: str, substitutions: dict[str, str]) -> str:
    for placeholder, original in substitutions.items():
        text = re.sub(rf"\b{placeholder}\b", lambda _match, value=original: value, text)

    return text


_CACHE_LIMIT = 65536
_cache: dict[str, str] = {}


def cache_stats() -> dict[str, int]:
    return {"entries": len(_cache), "limit": _CACHE_LIMIT}


def clear_cache() -> None:
    _cache.clear()
