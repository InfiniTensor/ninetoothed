"""Tail-block peeling for masked loads (fail-closed, Triton only, default off).

For a linear-tile program ``index = program_id * BLOCK + arange(0, BLOCK)`` a
masked load

    v = tl.load(p + index, mask=(mask) & (<bounds>), other=0.0)

can be split into a mask-free path taken by every *complete* tile and a masked
path taken by the trailing tile::

    if <tile_end> <= <bound_0> and ... :
        v = tl.load(p + index)
    else:
        v = tl.load(p + index, mask=(mask) & (<bounds>), other=0.0)

Correctness only needs ``guard => mask`` for every lane of the tile.  This
module never guesses: it *proves* that implication term by term, on the emitted
mask text, against a deliberately small proof rule set, and returns ``None``
(fall back to the original masked load) as soon as a single term does not fit.

The masks this code base emits for a linear tile are built from exactly four
functions of the tile index, so the rule set is small:

===========  ==========================================  =========================
term         shape                                       discharged by
===========  ==========================================  =========================
``mask``     ``index < total``                           ``tile_end <= total``
div bound    ``index // B < T``                         ``tile_end <= T * B``
mod bound    ``index % B < B``                          always (``B > 0``)
packed       ``(index // B) * B + index % B < T``       ``tile_end <= T``
nonneg       ``<any of the above> >= 0``                always
===========  ==========================================  =========================

Three assumptions are required, and each is checked rather than assumed:

1. ``index = program_id * BLOCK + arange(0, BLOCK)``, hence ``index >= 0`` and
   ``index < tile_end`` with ``tile_end = program_id * BLOCK + BLOCK``.  Only
   the emitter knows this layout, so it is passed in as ``linear_tile_end``;
   when it is unset every other layout (reduction, block, blocked) is excluded.
2. ``B`` is a *meta* tile size, and meta parameters are positive by contract
   (``naming.is_meta``).  ``B`` is never guessed from its name pattern alone.
3. ``(index // B) * B + index % B == index`` -- the floor-division identity,
   valid for every integer index and every non-zero ``B``.
"""

from __future__ import annotations

import os
import re
import sys

from ninetoothed.backends.emitters import simplify
from ninetoothed.naming import is_meta

_DEBUG = os.environ.get("NINETOOTHED_TAIL_PEEL_DEBUG") == "1"

_WHITESPACE = re.compile(r"\s+")

_NONNEGATIVE_KINDS = frozenset({"index", "div", "mod", "packed"})


def plan(mask: str | None, *, ctx) -> str | None:
    """Return the block-uniform guard for ``mask``, or ``None`` to keep it.

    ``ctx`` is an ``EmitContext``.  The returned guard is true only for tiles
    that are entirely inside every bound the mask mentions, so a lane-free load
    on that path is exactly equivalent to the masked load.
    """
    policy = ctx.tail_peeling

    if not policy.enabled or mask is None:
        return None

    tile_end = ctx.linear_tile_end

    if tile_end is None:
        return reject("no linear tile layout")

    if len(mask) < policy.min_mask_bytes:
        return reject(f"mask too short ({len(mask)} < {policy.min_mask_bytes})")

    total = ctx.total

    if total is None:
        return reject("total unknown")

    if _is_constant(total):
        # A constant total means a single, fully known tile count: there is no
        # tail to peel away, and the guard would be constant-folded either way.
        return reject(f"constant total {total!r}")

    symbol = ctx.target.index_name

    if not _is_symbol(symbol):
        return reject(f"non-symbol index {symbol!r}")

    try:
        terms = _flatten_conjunction(mask)
    except simplify.Unsupported as error:
        return reject(f"unparsable mask ({error})")

    clauses: list[str] = []

    for term in terms:
        clause = _plan_term(
            term,
            symbol=symbol,
            tile_end=tile_end,
            total=total,
            mask_expr=ctx.mask_expr,
        )

        if clause is None:
            return reject(f"undischarged term {_compact(term)}")

        if clause:
            clauses.append(clause)

    if not clauses:
        return reject("no bounds to guard")

    unique = tuple(dict.fromkeys(_normalize(clause) for clause in clauses))
    guard = " & ".join(f"({clause})" for clause in unique)

    if _DEBUG:
        print(f"[tail-peel] guarded by: {guard}", file=sys.stderr)
    return guard


def _plan_term(
    term: str,
    *,
    symbol: str,
    tile_end: str,
    total: str,
    mask_expr: str | None,
) -> str | None:
    """Discharge one conjunct.

    Returns ``""`` when the conjunct holds unconditionally, a guard clause when
    it holds under a tile-uniform bound, and ``None`` when it cannot be proven.
    """
    text = _strip(term)

    if mask_expr is not None and text == _strip(mask_expr):
        return _clause(tile_end, total)

    if text == "True":
        return ""

    comparison = _comparison(text)

    if comparison is None:
        return None

    operator, left, right = comparison

    if not right or not left:
        return None

    try:
        node = simplify.parse(left)
    except simplify.Unsupported:
        return None

    family = _index_family(node, symbol)

    if family is None:
        return None

    if operator == ">=":
        if _is_zero(right) and family[0] in _NONNEGATIVE_KINDS:
            return ""
        return None

    if not _is_tile_uniform(right, symbol):
        return None

    kind = family[0]

    if kind == "mod":
        # ``index % B < B`` holds for every non-negative index and every B > 0.
        if _normalize(_strip(right)) != _normalize(family[1]):
            return None
        return ""

    if kind in {"index", "packed"}:
        return _clause(tile_end, right)

    # ``index // B < T`` follows from ``index < T * B``.
    return _clause(tile_end, f"({right}) * ({family[1]})")


# --------------------------------------------------------------------------- #
# conjunctions
# --------------------------------------------------------------------------- #
def _flatten_conjunction(text: str) -> list[str]:
    """Split ``(a) & ((b) & (c))`` into ``["a", "b", "c"]``."""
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
    index = 0

    while index < len(text):
        char = text[index]

        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1

            if depth < 0:
                raise simplify.Unsupported("unbalanced parentheses")
        elif depth == 0 and text.startswith(separator, index):
            parts.append("".join(current))
            current = []
            index += len(separator)
            continue

        current.append(char)
        index += 1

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


# --------------------------------------------------------------------------- #
# the index function family
# --------------------------------------------------------------------------- #
def _index_family(node, symbol: str) -> tuple[str, ...] | None:
    """Classify ``node`` as one of ``index``, ``index // B``, ``index % B`` or
    ``(index // B) * B + index % B``."""
    if isinstance(node, simplify.Sym):
        return ("index",) if node.name == symbol else None

    if isinstance(node, simplify.FloorDiv):
        if _index_family(node.left, symbol) == ("index",):
            divisor = _positive_symbol(node.right)

            if divisor is not None:
                return ("div", divisor)
        return None

    if isinstance(node, simplify.Mod):
        if _index_family(node.left, symbol) == ("index",):
            divisor = _positive_symbol(node.right)

            if divisor is not None:
                return ("mod", divisor)
        return None

    if isinstance(node, simplify.Sum):
        return _packed_family(node, symbol)

    return None


def _packed_family(node, symbol: str) -> tuple[str, ...] | None:
    if node.constant != 0 or len(node.terms) != 2:
        return None

    terms = [
        term for _, (coefficient, term) in node.terms.items() if coefficient == 1
    ]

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
            and _index_family(left.left, symbol) == ("index",)
            and _is_positive_symbol(left.right)
            and simplify.render(left.right) == simplify.render(right)
        ):
            divisor = right.name

    if divisor is None:
        return None

    for term in terms:
        if (
            isinstance(term, simplify.Mod)
            and _index_family(term.left, symbol) == ("index",)
            and _is_positive_symbol(term.right)
            and term.right.name == divisor
        ):
            return ("packed", divisor)

    return None


def _positive_symbol(node) -> str | None:
    return node.name if _is_positive_symbol(node) else None


def _is_positive_symbol(node) -> bool:
    """A meta tile size: positive by contract, never an ordinary tensor shape."""
    return isinstance(node, simplify.Sym) and bool(is_meta(node.name))


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _is_symbol(text: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text))


def _is_tile_uniform(text: str, symbol: str) -> bool:
    if "arange" in text:
        return False
    return re.search(rf"\b{re.escape(symbol)}\b", text) is None


def _is_constant(text: str) -> bool:
    try:
        node = simplify.parse(text)
    except simplify.Unsupported:
        return False
    return isinstance(node, simplify.Int)


def _is_zero(text: str) -> bool:
    return _strip(text) == "0"


def _strip(text: str) -> str:
    text = text.strip()

    while simplify._is_single_group(text):
        text = text[1:-1].strip()
    return text


def _normalize(text: str) -> str:
    return _WHITESPACE.sub(" ", text.strip())


def _clause(tile_end: str, bound: str) -> str:
    return f"({tile_end}) <= ({_strip(bound)})"


def _compact(text: str) -> str:
    text = _normalize(text)
    return text if len(text) <= 120 else text[:117] + "..."


def reject(reason: str) -> None:
    """Record why a peel was skipped; returns ``None`` for use as a fallback."""
    if _DEBUG:
        print(f"[tail-peel] skipped: {reason}", file=sys.stderr)
    return None


__all__ = ["plan", "reject"]
