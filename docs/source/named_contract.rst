Named frontend contract
=======================

The named frontend accepts a deliberately bounded source language. Its output
is a ``FrontendModule``, not a callback that later compiler stages execute.
The contract has three distinct responsibilities:

* Source normalization recognizes the output effect, paired iteration and
  supported meta operations. Syntax-specific restrictions belong here.
* The frozen module verifies SSA types and effects, logical axis identity,
  block hierarchy, and the projection from block coordinates to source memory.
  Reading a frozen module must enforce the same obligations as compiling
  Python; matching two copies of layout metadata is not sufficient.
* The launch ABI preserves dynamic obligations. Real extents, strides and
  storage overlap are checked before tuning or device work. Serialization and
  reload do not turn these obligations into optional hints.

Projection semantics
--------------------

For a source axis present in the output domain, its coordinate is the output
block coordinate times the declared tile, plus the block-local coordinate.
For the single S1 stream axis, the block coordinate instead comes from the
paired loop's induction value. A missing source axis contributes no physical
coordinate: broadcasting must not introduce a nonzero address dependency.
The physical address is the dot product of these source coordinates and the
original source strides, including an explicitly declared permutation.

The validity predicate preserves the source bounds, block-local bounds and
stream bounds. Coordinate formulas do not choose padding values, accumulation
types or reduction order; these retain their existing semantics.

Only complete logical extents, declared tiles and physical strides have a
positive-value obligation. A symbol used inside an extent does not inherit
that obligation: ``N + 1`` may be positive when ``N`` is zero. Projection
coordinates have a separate nonnegative integer domain and cannot be shadowed
by source symbols. The verifier checks the canonical projection form; it is
not a solver for arbitrary equivalent integer predicates.

For example, an ``(m, k)`` stream aligned to an ``(m, n)`` output has::

    source_m = output_block_m * BM + local_m
    source_k = stream_block_k * BK + local_k
    address = source_m * stride_m + source_k * stride_k

The output's ``n`` block coordinate does not affect this address. A transpose
changes the declared logical-to-source permutation, not these meanings.

Boundary versus transformed programs
------------------------------------

The named verifier checks a canonical frontend module. It does not require
optimized SSA to retain the original Python loop shape. After lowering, the
ordinary SSA verifier checks definitions, regions, types and effects, and the
existing pass infrastructure invalidates or refreshes analysis facts when its
SSA snapshot or context changes. A future transformation that changes access
maps must preserve or re-establish their semantic obligations; retaining stale
metadata is not proof. This change does not add a pass or change the default
pipeline, schedule algorithms or backend emitters.

Extension boundary
------------------

New source spellings may normalize to the same contract without changing the
middle or back ends. New semantic capabilities (for example scan, multiple
outputs, asynchronous effects or altered numerical policies) need explicit
contract extensions; they must not be implemented by ignoring unknown fields
or by weakening the S1 checks. The public S1 syntax, supported execution
entries and legacy unnamed semantics are unchanged here.
