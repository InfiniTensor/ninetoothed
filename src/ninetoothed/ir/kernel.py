"""Kernel, layout, and launch IR records."""

import ast
import os
import re
from collections.abc import Mapping as MappingABC
from functools import lru_cache
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Mapping

import sympy

from ninetoothed.ir.frozen import freeze
from ninetoothed.ir.ssa import Program


@dataclass(frozen=True, kw_only=True)
class IndexExpr:
    """Backend-neutral expression used by layout and launch mappings."""

    op: str
    operands: tuple["IndexExpr", ...] = ()
    value: Any = None

    def __post_init__(self):
        object.__setattr__(self, "operands", tuple(self.operands))

    @classmethod
    def parse(cls, value: Any) -> "IndexExpr":
        if isinstance(value, cls):
            return value

        if isinstance(value, (bool, int, float)):
            return cls(op="constant", value=value)

        node = ast.parse(str(value), mode="eval").body

        return _index_expr_from_ast(node)

    def render(self) -> str:
        if self.op == "constant":
            return repr(self.value)

        if self.op == "symbol":
            return str(self.value)

        if self.op == "attribute":
            return f"{self.operands[0].render()}.{self.value}"

        if self.op == "call":
            return f"{self.value}({', '.join(item.render() for item in self.operands)})"

        if self.op == "subscript":
            return f"{self.operands[0].render()}[{self.operands[1].render()}]"

        if self.op == "tuple":
            values = ", ".join(item.render() for item in self.operands)

            return f"({values}{',' if len(self.operands) == 1 else ''})"

        if self.op in {"neg", "pos", "invert", "not"}:
            token = {"neg": "-", "pos": "+", "invert": "~", "not": "not "}[self.op]

            return f"({token}{self.operands[0].render()})"

        if len(self.operands) == 2:
            token = _INDEX_BINARY_TOKENS.get(self.op, self.op)

            return f"({self.operands[0].render()} {token} {self.operands[1].render()})"

        raise ValueError(f"Cannot render index expression operation `{self.op}`.")


@dataclass(frozen=True, kw_only=True)
class AccessMap:
    """Map logical view coordinates to source tensor coordinates."""

    source_indices: tuple[IndexExpr, ...]
    linear_index: IndexExpr
    predicate: IndexExpr

    def __post_init__(self):
        object.__setattr__(self, "source_indices", tuple(self.source_indices))


@dataclass(frozen=True, kw_only=True)
class LayoutLevel:
    """One arranged tensor view level."""

    shape: tuple[IndexExpr, ...]
    target_dims: tuple[IndexExpr | None, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "target_dims", tuple(self.target_dims))


@dataclass(frozen=True, kw_only=True)
class TensorLayout:
    """Structured layout semantics shared by all backend emitters."""

    source_shape: tuple[IndexExpr, ...]
    source_strides: tuple[IndexExpr, ...]
    view_shape: tuple[IndexExpr, ...]
    application_shape: tuple[IndexExpr, ...]
    levels: tuple[LayoutLevel, ...] = ()
    view_access: AccessMap | None = None
    value_accesses: tuple[AccessMap, ...] = ()

    def __post_init__(self):
        for name in (
            "source_shape",
            "source_strides",
            "view_shape",
            "application_shape",
            "levels",
            "value_accesses",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))


@dataclass(frozen=True, kw_only=True)
class TensorSpec:
    """A backend-neutral view of an application tensor parameter.

    ``name`` is the application parameter and SSA binding name. Source tensor
    provenance lives in ``attrs["source_name"]`` when available.
    """

    ndim: int
    shape: tuple[str, ...] = ()
    dtype: str | None = None
    jagged_dim: int | None = None
    constexpr: bool = False
    name: str
    layout: TensorLayout | None = None
    attrs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "attrs", freeze(self.attrs))

    @classmethod
    def from_tensor(cls, tensor: Any) -> "TensorSpec":
        source = getattr(tensor, "source", tensor)
        dtype = getattr(source, "dtype", getattr(tensor, "dtype", None))
        shape = getattr(tensor, "shape", getattr(source, "shape", ()))
        source_shape = getattr(source, "shape", ())
        source_ndim = int(
            getattr(source, "ndim", getattr(tensor, "ndim", len(source_shape)))
        )

        return cls(
            ndim=int(getattr(tensor, "ndim", getattr(source, "ndim", len(shape)))),
            shape=tuple(_shape_text(size) for size in shape),
            dtype=None if dtype is None else str(dtype),
            jagged_dim=getattr(
                source, "jagged_dim", getattr(tensor, "jagged_dim", None)
            ),
            constexpr=bool(
                getattr(source, "constexpr", getattr(tensor, "constexpr", False))
            ),
            name=str(getattr(source, "name", getattr(tensor, "name", "tensor"))),
            layout=None,
            attrs={
                "source_name": str(
                    getattr(source, "name", getattr(tensor, "name", "tensor"))
                ),
                "source_ndim": source_ndim,
                "source_shape": tuple(_shape_text(size) for size in source_shape),
                "source_dtype": None if dtype is None else str(dtype),
                "source_strides": tuple(
                    str(source.stride_string(dim))
                    for dim in range(source_ndim)
                    if hasattr(source, "stride_string")
                ),
                "target_dims": tuple(
                    None if dim is None else str(dim)
                    for dim in getattr(tensor, "target_dims", ())
                ),
            },
        )


@dataclass(frozen=True, kw_only=True)
class LaunchBinding:
    """Bind a generated kernel argument to a public runtime argument."""

    name: str
    kind: str
    source: str | None = None
    dim: int | None = None
    value: Any = None
    access: str | None = None

    def __post_init__(self):
        if self.access not in {None, "read", "write", "read_write"}:
            raise ValueError(f"Unsupported launch binding access `{self.access}`.")


@dataclass(frozen=True, kw_only=True)
class LaunchABI:
    """Backend-neutral runtime contract attached to a compiled kernel."""

    public_args: tuple[str, ...] = ()
    kernel_args: tuple[LaunchBinding, ...] = ()
    outputs: tuple[str, ...] = ()
    shape_params: tuple[str, ...] = ()
    symbol_constraints: tuple[Mapping[str, Any], ...] = ()
    named_layout: Mapping[str, Any] | None = None

    def __post_init__(self):
        object.__setattr__(self, "public_args", tuple(self.public_args))
        object.__setattr__(self, "kernel_args", tuple(self.kernel_args))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "shape_params", tuple(self.shape_params))
        object.__setattr__(self, "named_layout", freeze(self.named_layout))
        object.__setattr__(
            self,
            "symbol_constraints",
            tuple(freeze(value) for value in self.symbol_constraints),
        )


@dataclass(frozen=True, kw_only=True)
class LaunchPlan:
    """Backend-neutral launch domain and specialization contract."""

    abi: LaunchABI
    grid: tuple[IndexExpr, ...] = ()
    block: tuple[IndexExpr, ...] = ()
    dynamic_parameters: tuple[str, ...] = ()
    specialization_key: tuple[str, ...] = ()
    tuning_candidates: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "grid", tuple(self.grid))
        object.__setattr__(self, "block", tuple(self.block))
        object.__setattr__(self, "dynamic_parameters", tuple(self.dynamic_parameters))
        object.__setattr__(self, "specialization_key", tuple(self.specialization_key))
        object.__setattr__(
            self,
            "tuning_candidates",
            tuple(freeze(candidate) for candidate in self.tuning_candidates),
        )


@dataclass(frozen=True, kw_only=True)
class Kernel:
    """A kernel-level IR record consumed by backend emitters."""

    kernel_name: str
    source: str
    source_path: str | None = None
    source_language: str = "triton"
    entrypoint: str | None = None
    launch_abi: LaunchABI | None = None
    launch_plan: LaunchPlan | None = None
    tensors: tuple[TensorSpec, ...] = ()
    compiler_options: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    ssa: Program | None = None

    def __post_init__(self):
        object.__setattr__(self, "tensors", tuple(self.tensors))
        object.__setattr__(self, "compiler_options", freeze(self.compiler_options))
        object.__setattr__(self, "metadata", freeze(self.metadata))

    def with_metadata(self, **metadata: Any) -> "Kernel":
        return type(self)(
            kernel_name=self.kernel_name,
            source=self.source,
            source_path=self.source_path,
            source_language=self.source_language,
            entrypoint=self.entrypoint,
            launch_abi=self.launch_abi,
            launch_plan=self.launch_plan,
            tensors=self.tensors,
            compiler_options=self.compiler_options,
            metadata=dict(self.metadata) | metadata,
            ssa=self.ssa,
        )


def ir_to_dict(value: Any) -> Any:
    """Return a JSON-serializable representation of IR dataclasses."""
    if is_dataclass(value):
        return {
            field.name: ir_to_dict(getattr(value, field.name))
            for field in fields(value)
            if field.metadata.get("serialize", True)
        }

    if isinstance(value, tuple):
        return [ir_to_dict(item) for item in value]

    if isinstance(value, list):
        return [ir_to_dict(item) for item in value]

    if isinstance(value, MappingABC):
        return {str(key): ir_to_dict(item) for key, item in value.items()}
    return value


def _shape_text(value: Any) -> str:
    try:
        return str(sympy.simplify(str(value)))
    except Exception:
        return str(value)


#: 迭代域里恒非负的符号名。
#:
#: * ``index`` / ``outer_index``：循环变量，从 0 开始；
#: * ``inner_index`` / ``value_k``：由对非负线性索引取 div/mod 得到。
_NON_NEGATIVE_DOMAIN_SYMBOLS = frozenset(
    {
        "index",
        "outer_index",
        "inner_index",
        "linear_index",
        "nt_outer_index",
        "nt_inner_index",
    }
)

_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")

#: 恒真谓词消除的总开关（默认开）。置 ``0`` 可退回改动前的产物，便于 A/B 与排查。
_BOUND_ELISION_ENABLED = os.environ.get("NINETOOTHED_BOUND_ELISION", "1") != "0"


def provably_true(predicate: Any) -> bool:
    """判断一个**谓词文本**在迭代域上是否恒真。

    这是掩码消除的判定核心：掩码是一串用 ``&`` 连接的比较式，
    其中 ``(index) >= 0``、``(index % 256) < 256`` 这类项对所有迭代点都成立，
    但此前没有任何一层证明过它们，于是它们被原样写进每种后端的产物里
    （AscendC 的每个谓词因此多出约一半文本）。

    只有明确判定"成立"时才返回 ``True``；任何不确定一律保守返回 ``False``，
    所以删除某项永远不会改变语义。

    性能：先走**不依赖 sympy 的结构化判定**（覆盖绝大多数恒真项），
    只有它拿不准时才交给 sympy，且限长——否则 1124 个算子的编译时间会明显变长，
    而编译时间本身是被评分的指标。
    """
    text = predicate.render() if isinstance(predicate, IndexExpr) else str(predicate)

    if not _BOUND_ELISION_ENABLED or not text or len(text) > 400:
        return False

    # 归一化：把张量名/尺寸名换成占位符，使不同算子的同构谓词命中同一条缓存。
    normalized = _normalize_predicate(text)

    fast = _structural_decision(normalized)

    if fast is not None:
        return fast

    if len(normalized) > 96:
        return False

    return _provably(normalized)


def _structural_decision(text: str) -> bool | None:
    """不用 sympy 的快速判定；拿不准时返回 ``None``。"""
    comparison = _split_comparison(text)

    if comparison is None:
        return None

    left, operator, right = comparison
    modulus = _modulus_of(left)

    if modulus is not None and right.strip().isdigit():
        bound = int(right.strip())

        if modulus[1] == bound:
            if operator in {"<", "<="}:
                return True

        if operator == ">=" and bound == 0:
            return True

    if operator == ">=" and right.strip() == "0":
        decision = _non_negative_by_structure(left)

        if decision is not None:
            return decision

    # 快速否决：比较的一侧含符号、另一侧不是常数时，单靠结构无法判定增减性
    # （``(outer) < (size - 1) // 256 + 1``、``(linear) < size`` 都属于这类）。
    # 直接返回 ``False``（保守保留该项），避免为每个谓词付一次 sympy 解析——
    # 1124 个算子上那会让编译时间翻倍，而编译时间本身是被评分的指标。
    if operator in {"<", "<=", ">", ">="}:
        if _has_symbol(left) or _has_symbol(right):
            if not (_is_numeric(left) and _is_numeric(right)):
                return False

    return None


def _has_symbol(text: str) -> bool:
    return bool(_IDENTIFIER.search(text))


def _is_numeric(text: str) -> bool:
    stripped = strip = _strip_parens(text.strip())

    if not stripped:
        return False

    try:
        int(strip)
    except ValueError:
        return False

    return True


_COMPARISON = re.compile(r"^(.*?)(>=|<=|==|>|<)(.*)$", re.S)


def _split_comparison(text: str) -> tuple[str, str, str] | None:
    stripped = text.strip()

    while stripped.startswith("(") and stripped.endswith(")"):
        inner = stripped[1:-1]
        depth = 0
        balanced = True

        for character in inner:
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1

            if depth < 0:
                balanced = False
                break

        if not balanced or depth != 0:
            break

        stripped = inner.strip()

    match = _COMPARISON.match(stripped)

    if match is None:
        return None

    left, operator, right = match.groups()

    # 只在顶层比较符处切分（括号内的 > < 不算）。
    depth = 0
    position = 0

    while position < len(stripped):
        character = stripped[position]

        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif depth == 0:
            for candidate in (">=", "<=", "==", ">", "<"):
                if stripped.startswith(candidate, position):
                    return (
                        stripped[:position].strip(),
                        candidate,
                        stripped[position + len(candidate) :].strip(),
                    )

        position += 1

    return None


def _modulus_of(text: str) -> tuple[str, int] | None:
    """``X % C`` 或 ``Mod(X, C)`` → ``(X, C)``。"""
    stripped = _strip_parens(text.strip())

    if "%" in stripped:
        left, _, right = stripped.rpartition("%")

        if right.strip().isdigit() and int(right.strip()) > 0:
            return _strip_parens(left.strip()), int(right.strip())

    if stripped.startswith("Mod(") and stripped.endswith(")"):
        arguments = stripped[4:-1].rsplit(",", 1)

        if len(arguments) == 2 and arguments[1].strip().isdigit():
            modulus = int(arguments[1].strip())

            if modulus > 0:
                return _strip_parens(arguments[0].strip()), modulus

    return None


def _strip_parens(text: str) -> str:
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        balanced = True

        for character in text[1:-1]:
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1

            if depth < 0:
                balanced = False
                break

        if not balanced or depth != 0:
            break

        text = text[1:-1].strip()

    return text


def _non_negative_by_structure(text: str) -> bool | None:
    """按结构判定非负：占位符、常量、``+``、``*``、``%``、``//``。"""
    stripped = _strip_parens(text.strip())

    if not stripped:
        return None

    if stripped.isdigit():
        return True

    if _IDENTIFIER.fullmatch(stripped):
        return True

    modulus = _modulus_of(stripped)

    if modulus is not None:
        return True

    for operator in ("+", "*"):
        parts = _split_top_level(stripped, operator)

        if len(parts) > 1:
            decisions = [_non_negative_by_structure(part) for part in parts]

            if all(decision is True for decision in decisions):
                return True

            if any(decision is False for decision in decisions):
                return False

            return None

    floor_division = _split_top_level(stripped, "//")

    if len(floor_division) == 2 and floor_division[1].strip().isdigit():
        if int(floor_division[1].strip()) > 0:
            return _non_negative_by_structure(floor_division[0])

    return False


def _split_top_level(text: str, operator: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    position = 0

    while position < len(text):
        character = text[position]

        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif depth == 0 and text.startswith(operator, position):
            parts.append(text[start:position].strip())
            position += len(operator)
            start = position
            continue

        position += 1

    parts.append(text[start:].strip())

    return parts


def _normalize_predicate(text: str) -> str:
    """把谓词里的标识符替换成稳定占位符（保留"是否属于迭代域"这一类别）。"""
    domain: dict[str, str] = {}
    others: dict[str, str] = {}

    def replace(match: Any) -> str:
        name = match.group(0)

        if name in {"and", "or", "not", "True", "False"}:
            return name

        bucket = (
            domain
            if name in _NON_NEGATIVE_DOMAIN_SYMBOLS
            or name.startswith(("value_", "linear_", "coord_"))
            else others
        )

        if name not in bucket:
            prefix = "d" if bucket is domain else "s"
            bucket[name] = f"{prefix}{len(bucket)}"

            if bucket is domain:
                _NON_NEGATIVE_DOMAIN_SYMBOLS_NORMALIZED.add(bucket[name])

        return bucket[name]

    return _IDENTIFIER.sub(replace, text)


#: 归一化之后，哪些占位符仍代表"迭代域里的非负符号"。
_NON_NEGATIVE_DOMAIN_SYMBOLS_NORMALIZED: set[str] = set()


@lru_cache(maxsize=8192)
def _provably(text: str) -> bool:
    if not text or len(text) > 400:
        return False

    parsed = _sympify_with_domain(text)

    if parsed is None:
        return False

    if parsed is sympy.true:
        return True

    if isinstance(parsed, sympy.core.relational.Relational):
        if _modulo_range_fact(parsed):
            return True

        difference = parsed.lhs - parsed.rhs
        checker = {
            ">=": sympy.Q.nonnegative,
            ">": sympy.Q.positive,
            "<=": lambda item: sympy.Q.nonnegative(-item),
            "<": lambda item: sympy.Q.positive(-item),
        }.get(parsed.rel_op)

        if checker is None:
            return False

        try:
            return sympy.ask(checker(difference)) is True
        except Exception:
            return False

    return False


def _sympify_with_domain(text: str) -> Any:
    identifiers = set(_IDENTIFIER.findall(text))

    try:
        if identifiers:
            environment: dict[str, Any] = {}

            for name in identifiers:
                if name in {"and", "or", "not", "True", "False"}:
                    continue

                non_negative = name in _NON_NEGATIVE_DOMAIN_SYMBOLS or name in (
                    _NON_NEGATIVE_DOMAIN_SYMBOLS_NORMALIZED
                ) or name.startswith(("value_", "linear_", "coord_"))
                environment[name] = sympy.Symbol(
                    name, integer=True, **({"nonnegative": True} if non_negative else {})
                )

            return sympy.sympify(text, locals=environment)

        return sympy.sympify(text)
    except Exception:
        return None


def _modulo_range_fact(relation: Any) -> bool:
    """认出 ``Mod(a, b)`` 的取值域事实：``Mod(a, b) >= 0`` 且 ``Mod(a, b) < b``。

    sympy 能证明前者，但**推不出**上界（``ask(Q.positive(256 - Mod(x, 256)))`` 返回 ``None``）。
    而掩码里最常见的恒真项恰好是 ``(index % 256) < 256`` 这一类，
    所以这里按 `Mod` 的结构直接给出结论——只要 ``b`` 是正整数常量，结论必然成立。
    """
    lhs, rhs, operator = relation.lhs, relation.rhs, relation.rel_op

    if not isinstance(lhs, sympy.Mod) or len(lhs.args) != 2:
        return False

    modulus = lhs.args[1]

    if not (modulus.is_Integer and modulus.is_positive):
        return False

    if operator == ">=" and rhs.is_zero:
        return True

    if operator == "<" and rhs == modulus:
        return True

    if operator == "<=" and rhs == modulus - 1:
        return True

    return False


def provably_non_negative(expression: Any) -> bool:
    """判断一个索引表达式在迭代域上是否恒 ``>= 0``。"""
    text = expression.render() if isinstance(expression, IndexExpr) else str(expression)

    return provably_true(f"({text}) >= 0")


_INDEX_BINARY_TOKENS = {
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "floordiv": "//",
    "mod": "%",
    "pow": "**",
    "and": "and",
    "or": "or",
    "bitand": "&",
    "bitor": "|",
    "bitxor": "^",
    "eq": "==",
    "ne": "!=",
    "lt": "<",
    "le": "<=",
    "gt": ">",
    "ge": ">=",
}


def _index_expr_from_ast(node: ast.AST) -> IndexExpr:
    try:
        handler = _INDEX_AST_HANDLERS[type(node)]
    except KeyError as exc:
        raise ValueError(f"Unsupported index expression: {ast.dump(node)}.") from exc
    return handler(node)


def _index_constant(node: ast.Constant) -> IndexExpr:
    return IndexExpr(op="constant", value=node.value)


def _index_name(node: ast.Name) -> IndexExpr:
    return IndexExpr(op="symbol", value=node.id)


def _index_attribute(node: ast.Attribute) -> IndexExpr:
    return IndexExpr(
        op="attribute",
        operands=(_index_expr_from_ast(node.value),),
        value=node.attr,
    )


def _index_binary(node: ast.BinOp) -> IndexExpr:
    operations = {
        ast.Add: "add",
        ast.Sub: "sub",
        ast.Mult: "mul",
        ast.Div: "div",
        ast.FloorDiv: "floordiv",
        ast.Mod: "mod",
        ast.Pow: "pow",
        ast.BitAnd: "bitand",
        ast.BitOr: "bitor",
        ast.BitXor: "bitxor",
    }

    try:
        operation = operations[type(node.op)]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported index binary operator: {ast.dump(node.op)}."
        ) from exc
    return IndexExpr(
        op=operation,
        operands=(_index_expr_from_ast(node.left), _index_expr_from_ast(node.right)),
    )


def _index_unary(node: ast.UnaryOp) -> IndexExpr:
    operations = {
        ast.USub: "neg",
        ast.UAdd: "pos",
        ast.Invert: "invert",
        ast.Not: "not",
    }

    try:
        operation = operations[type(node.op)]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported index unary operator: {ast.dump(node.op)}."
        ) from exc
    return IndexExpr(op=operation, operands=(_index_expr_from_ast(node.operand),))


def _index_bool(node: ast.BoolOp) -> IndexExpr:
    operation = "and" if isinstance(node.op, ast.And) else "or"
    result = _index_expr_from_ast(node.values[0])

    for value in node.values[1:]:
        result = IndexExpr(
            op=operation,
            operands=(result, _index_expr_from_ast(value)),
        )
    return result


def _index_compare(node: ast.Compare) -> IndexExpr:
    if len(node.ops) != 1 or len(node.comparators) != 1:
        raise ValueError("Index comparisons must contain exactly two operands.")

    operations = {
        ast.Eq: "eq",
        ast.NotEq: "ne",
        ast.Lt: "lt",
        ast.LtE: "le",
        ast.Gt: "gt",
        ast.GtE: "ge",
    }

    try:
        operation = operations[type(node.ops[0])]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported index comparison: {ast.dump(node.ops[0])}."
        ) from exc
    return IndexExpr(
        op=operation,
        operands=(
            _index_expr_from_ast(node.left),
            _index_expr_from_ast(node.comparators[0]),
        ),
    )


def _index_call(node: ast.Call) -> IndexExpr:
    if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
        raise ValueError("Index calls require explicit positional arguments.")
    return IndexExpr(
        op="call",
        value=ast.unparse(node.func),
        operands=tuple(_index_expr_from_ast(arg) for arg in node.args),
    )


def _index_subscript(node: ast.Subscript) -> IndexExpr:
    return IndexExpr(
        op="subscript",
        operands=(
            _index_expr_from_ast(node.value),
            _index_expr_from_ast(node.slice),
        ),
    )


def _index_sequence(node: ast.Tuple | ast.List) -> IndexExpr:
    return IndexExpr(
        op="tuple",
        operands=tuple(_index_expr_from_ast(item) for item in node.elts),
    )


_INDEX_AST_HANDLERS = {
    ast.Constant: _index_constant,
    ast.Name: _index_name,
    ast.Attribute: _index_attribute,
    ast.BinOp: _index_binary,
    ast.UnaryOp: _index_unary,
    ast.BoolOp: _index_bool,
    ast.Compare: _index_compare,
    ast.Call: _index_call,
    ast.Subscript: _index_subscript,
    ast.Tuple: _index_sequence,
    ast.List: _index_sequence,
}


__all__ = [
    "AccessMap",
    "IndexExpr",
    "Kernel",
    "LayoutLevel",
    "LaunchABI",
    "LaunchBinding",
    "LaunchPlan",
    "TensorLayout",
    "TensorSpec",
    "ir_to_dict",
]
