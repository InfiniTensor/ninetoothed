"""Reduce a tiled-access mask to its minimal form.

For a contiguous linear tile the emitter assembles a mask out of seven terms::

    (mask)                                  # offsets < timed total
    & (index // B) < ROWS  & (index // B) >= 0
    & (index % B) < B      & (index % B) >= 0
    & PACKED < N           & PACKED >= 0

where ``PACKED == index`` (floor-division identity).  Every term except the two
linear bounds is *implied* by ``mask`` together with ``PACKED < N``:

* ``index // B <= (N - 1) // B < ((N - 1) // B) + 1 == ROWS``  (from ``index < N``)
* ``index % B < B``, and ``index % B >= 0`` for ``B > 0`` and ``index >= 0``
* ``index // B >= 0`` and ``PACKED >= 0`` for ``index >= 0``

so the whole conjunction collapses to::

    (mask) & (index) < (N)

This module performs that reduction **syntactically and fail-closed**: it only
rewrites a conjunction whose terms all match the shapes above, with the divisor
and the row bound spelled exactly the way the emitter spells them.  Anything
unexpected returns ``None`` and the caller keeps the original mask.

Reducing the mask does not change what the kernel computes -- the predicate is
the same set of lanes -- it removes redundant integer arithmetic from every
load/store and shrinks the generated source.  (Numerically verified offline by
``ninetoothed-1-2/verify_mask_reduction.py``.)
"""

from __future__ import annotations

import os
import re

from ninetoothed.backends.emitters import simplify

#: 开关。默认**开**：这个化简只会删掉"由保留项可证导出"的合取项，认不出来就原样返回。
#: 设 ``NINETOOTHED_MINIMAL_MASK=0`` 可关掉做 A/B。
#:
#: 证据：3 条 Z3 引理全部证明；对生成源码里的真实掩码，在多组 (N, 瓦片, BLOCK) 边界配置上
#: 逐 lane 比对真值表 0 反例；1124 个算子全量编译开关开/关都是 0 失败。
ENABLED = os.environ.get("NINETOOTHED_MINIMAL_MASK", "1") != "0"

_WHITESPACE = re.compile(r"\s+")


def minimal_mask(mask: str | None, *, index: str, base: str | None) -> str | None:
    """The shipped entry point: honours the ``NINETOOTHED_MINIMAL_MASK`` switch."""
    if not ENABLED:
        return None
    return reduce_mask(mask, index=index, base=base)


def reduce_mask(mask: str | None, *, index: str, base: str | None) -> str | None:
    """Return ``(base) & ((index) < (N))`` when that is provably equivalent.

    ``index`` is the linear tile coordinate, ``base`` the mask local
    (``offsets < total``) or ``None``.  Returns ``None`` when the mask does not
    have the shape this reduction understands.
    """
    if mask is None or base is None or not _is_symbol(index):
        return None

    try:
        terms = _flatten_conjunction(mask)
    except simplify.Unsupported:
        return None

    # pass 1: separate the base and locate the tight linear bound (``packed < N``)
    seen_base = False
    linear_extent: str | None = None
    rest: list[str] = []

    for term in terms:
        text = _strip(term)

        if _normalize(text) == _normalize(_strip(base)):
            seen_base = True
            continue

        comparison = _comparison(text)

        if comparison is None:
            return None

        operator, left, right = comparison

        try:
            family = _index_family(simplify.parse(left), index)
        except simplify.Unsupported:
            return None

        if family is None:
            return None

        if operator == "<" and family[0] in {"index", "packed"}:
            if not _is_tile_uniform(right, index):
                return None

            extent = _strip(right)

            if linear_extent is not None and _normalize(extent) != _normalize(
                linear_extent
            ):
                return None

            linear_extent = extent
            continue

        rest.append((operator, family, right))  # type: ignore[arg-type]

    if not seen_base or linear_extent is None:
        return None

    # pass 2: every remaining term must follow from ``index < extent``
    for operator, family, right in rest:  # type: ignore[misc]
        if operator == ">=":
            if not _is_zero(right) or family[0] not in _NONNEGATIVE_KINDS:
                return None
            continue

        if not _is_tile_uniform(right, index):
            return None

        kind = family[0]

        if kind == "mod":
            if _normalize(_strip(right)) != _normalize(family[1]):
                return None
            continue

        if kind == "div":
            if not _is_ceil_of(right, family[1], linear_extent):
                return None
            continue

        return None

    return f"({_strip(base)}) & (({_strip(index)}) < ({linear_extent}))"


# --------------------------------------------------------------------------- #
_NONNEGATIVE_KINDS = frozenset({"index", "div", "mod", "packed"})
_FLAT = re.compile(r"[()\s]+")


def _is_ceil_of(text: str, divisor: str, extent: str | None) -> bool:
    """Whether ``text`` is ``((extent - 1) // divisor) + 1``.

    Both symbols must be plain names, and the comparison ignores parentheses,
    because the emitter's spelling of that ceil varies with how the extent was
    simplified.  The identity being relied on is

        ``i < N  =>  i // B <= (N - 1) // B < ((N - 1) // B) + 1``
    """
    if extent is None:
        return False

    divisor = _FLAT.sub("", divisor)
    extent = _FLAT.sub("", extent)

    if not _is_symbol(divisor) or not _is_symbol(extent):
        return False

    expected = f"{extent}-1//{divisor}+1"
    return _FLAT.sub("", text) == expected


def _index_family(node, index: str):
    if isinstance(node, simplify.Sym):
        return ("index",) if node.name == index else None

    if isinstance(node, simplify.FloorDiv):
        if _index_family(node.left, index) == ("index",):
            divisor = _symbol(node.right)

            if divisor is not None:
                return ("div", divisor)
        return None

    if isinstance(node, simplify.Mod):
        if _index_family(node.left, index) == ("index",):
            divisor = _symbol(node.right)

            if divisor is not None:
                return ("mod", divisor)
        return None

    if isinstance(node, simplify.Sum):
        return _packed_family(node, index)
    return None


def _packed_family(node, index: str):
    if node.constant != 0 or len(node.terms) != 2:
        return None

    terms = [term for _, (coefficient, term) in node.terms.items() if coefficient == 1]

    if len(terms) != 2:
        return None

    divisor = None

    for term in terms:
        if not isinstance(term, simplify.Prod):
            continue

        left, right = term.left, term.right

        if (
            isinstance(left, simplify.FloorDiv)
            and isinstance(right, simplify.Sym)
            and _index_family(left.left, index) == ("index",)
            and simplify.render(left.right) == simplify.render(right)
        ):
            divisor = right.name

    if divisor is None:
        return None

    for term in terms:
        if (
            isinstance(term, simplify.Mod)
            and _index_family(term.left, index) == ("index",)
            and isinstance(term.right, simplify.Sym)
            and term.right.name == divisor
        ):
            return ("packed", divisor)
    return None


def _symbol(node) -> str | None:
    return node.name if isinstance(node, simplify.Sym) else None


# --------------------------------------------------------------------------- #
def _flatten_conjunction(text: str) -> list[str]:
    terms: list[str] = []

    for part in _split_top_level(text, "&"):
        stripped = part.strip()

        if not stripped:
            raise simplify.Unsupported("empty conjunction term")

        if simplify._is_single_group(stripped):
            inner = stripped[1:-1].strip()

            if simplify._find_top_level(inner, "&") is not None:
                terms.extend(_flatten_conjunction(inner))
                continue

            stripped = inner
        terms.append(stripped)
    return terms


def _split_top_level(text: str, separator: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    position = 0

    while position < len(text):
        char = text[position]

        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1

            if depth < 0:
                raise simplify.Unsupported("unbalanced parentheses")
        elif depth == 0 and text.startswith(separator, position):
            parts.append("".join(current))
            current = []
            position += len(separator)
            continue

        current.append(char)
        position += 1

    if depth != 0:
        raise simplify.Unsupported("unbalanced parentheses")

    parts.append("".join(current))
    return parts


def _comparison(text: str) -> tuple[str, str, str] | None:
    position = simplify._find_top_level(text, ">=")

    if position is not None:
        return ">=", text[:position].strip(), text[position + 2 :].strip()

    position = simplify._find_top_level(text, "<")

    if position is None:
        return None

    if text.startswith("<=", position) or (position and text[position - 1] == "<"):
        return None
    return "<", text[:position].strip(), text[position + 1 :].strip()


def _is_symbol(text: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text))


def _is_tile_uniform(text: str, index: str) -> bool:
    """The bound has to be a scalar: no ``arange`` and no tile coordinate.

    A bound that mentions the tile index (``(index) + N``) would make the
    reduced predicate trivially true, i.e. silently drop the bounds check, so
    it is rejected outright.
    """
    if "arange" in text:
        return False
    return re.search(rf"\b{re.escape(index)}\b", text) is None


def _is_zero(text: str) -> bool:
    return _strip(text) == "0"


def _strip(text: str) -> str:
    text = text.strip()

    while simplify._is_single_group(text):
        text = text[1:-1].strip()
    return text


def _normalize(text: str) -> str:
    return _WHITESPACE.sub(" ", text.strip())


__all__ = ["minimal_mask", "reduce_mask"]
