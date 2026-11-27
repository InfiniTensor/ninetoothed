"""Tests for boolean-mask conjunction simplification in emitters."""

from ninetoothed.backends.emitters.ssa import _simplify_mask


def test_deduplicates_conjuncts():
    assert _simplify_mask("(A >= 0) & (B < C) & (A >= 0)") == "(A >= 0) & (B < C)"
    assert _simplify_mask("((a) & (b)) & (a)") == "(a) & (b)"


def test_folds_constant_true_conjuncts():
    assert _simplify_mask("((0) >= 0) & ((1) < 2) & (x < 4)") == "x < 4"


def test_removes_provably_nonnegative_checks():
    assert _simplify_mask("((offsets) >= 0) & (index < size)") == "index < size"
    assert _simplify_mask("((tl.program_id(0) // 4) >= 0) & (x < 8)") == "x < 8"


def test_keeps_unproven_and_subtraction_checks():
    assert _simplify_mask("((x - 1) >= 0) & (y < 3)") == "((x - 1) >= 0) & (y < 3)"
    assert _simplify_mask("((unknown) >= 0) & (y < 3)") == "((unknown) >= 0) & (y < 3)"


def test_tiled_bounds_mask_is_deduplicated_and_trimmed():
    raw = (
        "((tl.program_id(0) // 16) >= 0) & ((tl.program_id(0) // 16) < size) "
        "& ((tl.program_id(0) // 16) >= 0) & ((offsets) >= 0) "
        "& ((offsets) < 64) & ((0) >= 0)"
    )

    assert _simplify_mask(raw) == "((tl.program_id(0) // 16) < size) & ((offsets) < 64)"
