"""Fixed-width row tiles for row-wise reductions.

A ``(1, -1)`` 2D tile keeps the reduction extent symbolic, which makes the
compiler emit a full-row index/mask for every element.  For a row-wise
reduction whose rows fit in a fixed width, a ``(1, WIDTH)`` tile lets the
backend use vector reductions and a scalar broadcast while the application
keeps using ``axis=1``.

``make_rowwise`` is the checked entry point: at call time it rejects any
argument whose last dimension is wider than ``WIDTH``, so a row can never be
silently truncated.
"""

from __future__ import annotations

from typing import Any

from ninetoothed.make import make


class RowwiseKernel:
    """A compiled kernel plus a runtime row-width guard."""

    def __init__(self, kernel: Any, width: int):
        self._kernel = kernel
        self._width = width

    def __getattr__(self, name: str) -> Any:
        return getattr(self._kernel, name)

    def __call__(self, *arguments, **kwargs):
        for argument in arguments:
            shape = getattr(argument, "shape", None)
            if shape is not None and len(shape) >= 2 and int(shape[-1]) > self._width:
                raise ValueError(
                    f"make_rowwise(width={self._width}) cannot process a row of "
                    f"length {int(shape[-1])}; use a wider width or the general "
                    f"(1, -1) tile."
                )
        return self._kernel(*arguments, **kwargs)


DEFAULT_WIDTH = 256
MAX_WIDTH = 256


def _resolve_width(tensors, width: int | None) -> int:
    if width is not None:
        if not isinstance(width, int) or width <= 0:
            raise ValueError("width must be a positive integer")
        return width

    concrete = []
    for tensor in tensors:
        shape = getattr(tensor, "shape", None)
        if shape is not None and len(shape) >= 2 and isinstance(shape[-1], int):
            concrete.append(shape[-1])

    if not concrete:
        return DEFAULT_WIDTH

    required = max(concrete)
    if required <= 0:
        raise ValueError("tensor row width must be positive")
    if required > MAX_WIDTH:
        raise ValueError(
            f"a concrete row of {required} exceeds the fixed row limit {MAX_WIDTH}; "
            "use the dynamic (1, -1) tile or a 1D row tile"
        )

    width = 1
    while width < required:
        width <<= 1
    return width


def make_rowwise(application, tensors, *, width: int | None = None, **kwargs):
    """Compile a row-wise 2D application with a fixed ``(1, width)`` tile.

    ``width`` defaults to the next power of two covering the concrete last
    dimension (up to 256), or 256 for symbolic shapes.  The application keeps
    its 2D signature and ``axis=1`` reductions; only the tile shape changes.
    Every argument must be a 2D tensor, and callers must pass rows no wider
    than ``width`` (enforced by :class:`RowwiseKernel`).
    """
    width = _resolve_width(tensors, width)

    for tensor in tensors:
        ndim = getattr(tensor, "ndim", None)
        if ndim != 2:
            raise ValueError("make_rowwise only supports 2D tensor specifications")

    def arrangement(*arguments):
        return tuple(argument.tile((1, width)) for argument in arguments)

    kernel = make(arrangement, application, tensors, **kwargs)
    return RowwiseKernel(kernel, width)
