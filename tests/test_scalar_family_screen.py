"""Independent span enumeration and matched-prefix lower-bound checks."""

from fractions import Fraction
from itertools import combinations
from math import comb

import numpy as np
import pytest

from autoformalism.research.public_signal_equations import _compile, _grammar
from autoformalism.research.scalar_family_screen import enumerate_supports, prefit_bound


def _span(terms, names):
    # Orthogonal projector on the coefficient space of these small integer columns.
    matrix = _compile(terms, "T", names)
    return tuple(np.round(matrix @ np.linalg.pinv(matrix), 8).flat)


@pytest.mark.parametrize("increments", [False, True])
@pytest.mark.parametrize("cap", [1, 3, None])
def test_canonical_bases_match_exhaustive_independent_oracle(increments, cap):
    names = ["a", "b"]
    units = dict.fromkeys(["T", *names], "K")
    terms = _grammar("T", names, units, increments)
    candidates, counts = enumerate_supports(
        "T", names[::-1], units, allow_increments=increments, max_terms=cap
    )
    largest = min(cap or len(terms), len(terms))
    spans = set()
    dependent = 0
    for size in range(1, largest + 1):
        for subset in combinations(terms, size):
            if np.linalg.matrix_rank(_compile(subset, "T", names)) != size:
                dependent += 1
            else:
                spans.add(_span(subset, names))
    assert spans == {_span(subset, names) for subset in candidates}
    assert counts["unique_full_rank_spaces"] == len(candidates) == len(spans)
    assert counts["rank_deficient"] == dependent
    raw = sum(comb(len(terms), k) for k in range(1, largest + 1))
    assert counts["enumerated"] == raw
    assert counts["equivalent_full_rank_supports"] == raw - dependent - len(spans)
    assert enumerate_supports(
        "T", names, units, allow_increments=increments, max_terms=cap
    ) == (candidates, counts)


def test_scope_requires_distinct_names_units_and_valid_limit():
    with pytest.raises(ValueError, match="distinct"):
        enumerate_supports("T", ["a", "a"], {"T": "K"}, allow_increments=False)
    with pytest.raises(ValueError, match="units"):
        enumerate_supports("T", ["a"], {"T": "K"}, allow_increments=True)
    with pytest.raises(ValueError, match="max_terms"):
        enumerate_supports("T", [], {"T": "K"}, allow_increments=True, max_terms=0)


def _row(name, time, y, u):
    return {"id": name, "time": time, "targets": {"T": y}, "supplied": {"u": u}}


def test_prefix_ending_at_changed_knot_and_reconvergence():
    rows = [
        _row("train_a", [0, 1, 2, 3], [1, 1, 1, 1], [0, 0, 0, 0]),
        _row("train_b", [0, 1, 2, 3], [1, 3, 20, 100], [0, 0, 1, 0]),
    ]
    result = prefit_bound(rows, "T", ("u",))
    assert result["lower_bound"] == 1
    assert result["witness"] == {
        "left_event": "train_a",
        "right_event": "train_b",
        "time": 1,
        "gap": 2,
    }
    assert result == prefit_bound(list(reversed(rows)), "T", ("u",))
    assert prefit_bound(rows, "T", ())["lower_bound"] == 49.5


def test_mismatched_grids_are_skipped_and_groups_use_equal_event_weight():
    rows = [
        _row("train_a", [0, 1], [0, 0], [0, 0]),
        _row("train_b", [0, 1], [0, 2], [0, 0]),
        _row("train_c", [0, 0.5, 1], [10, 10, 10], [0, 0, 0]),
    ]
    result = prefit_bound(rows, "T", ("u",))
    values = [0, 0, 0, 2, 10, 10, 10]
    mean = Fraction(sum(values), len(values))
    variance = sum((y - mean) ** 2 for y in values) / len(values)
    exact = Fraction(1, 3) / variance
    assert result["lower_bound"] == 1
    assert result["mean_event_nmse_lower_bound"] == pytest.approx(float(exact))
    assert Fraction(result["mean_event_nmse_lower_bound"]) <= exact
    assert result["excluded_cross_grid_pairs"] == 2
    assert result["comparable_grid_pairs"] == result["matched_initial_pairs"] == 1


def test_preserve_integer_initial_distinctions_beyond_double_precision():
    a = 2**54
    rows = [
        _row("train_a", [0, 1], [a, 1], [0, 0]),
        _row("train_b", [0, 1], [a + 1, 100], [0, 0]),
    ]
    result = prefit_bound(rows, "T", ())
    assert result["lower_bound"] == result["matched_initial_pairs"] == 0
    assert result["mean_event_nmse_lower_bound"] == 0
    assert result["witness"] is None


def test_constant_targets_and_input_contract_failures():
    row = _row("train_a", [0, 2], [1, 1], [2, 3])
    assert prefit_bound([row], "T", ())["mean_event_nmse_lower_bound"] is None
    with pytest.raises(ValueError, match="train_"):
        prefit_bound([row | {"id": "val_a"}], "T", ())
    with pytest.raises(ValueError, match="train_"):
        prefit_bound([row, row], "T", ())
    with pytest.raises(ValueError, match="exogenous"):
        prefit_bound([row], "T", ("T",))
    with pytest.raises(ValueError, match="Missing"):
        prefit_bound([row], "T", ("absent",))
    with pytest.raises(ValueError, match="increasing"):
        prefit_bound([row | {"time": [2, 1]}], "T", ())
    with pytest.raises(ValueError, match="finite"):
        prefit_bound([row | {"time": [0, np.inf]}], "T", ())
