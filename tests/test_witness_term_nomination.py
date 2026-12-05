"""Exact prefix, ordering and ambiguity checks for the one-term nomination policy."""

from copy import deepcopy
from itertools import product

import pytest

from autoformalism.research.witness_term_nomination import nominate_terms


def rectangle(discrepancy=2):
    """Two pulses cross between knots; every measured cross-product is zero."""
    rows = []
    for j, (left, right) in enumerate(product((0, 1), repeat=2)):
        values = [10, 10, 10, 10]
        values[discrepancy] += left * right
        rows.append(
            {
                "id": f"train_{j}",
                "time": [0, 1, 2, 3],
                "supplied": {
                    "a": [3, 3 + left, 3, 3],
                    "b": [4, 4, 4 + right, 4],
                },
                "targets": {"y": values},
            }
        )
    return rows


def scaled_events(distinct):
    rows = []
    for k in range(3):
        rows.append(
            {
                "id": f"train_{k}",
                "time": [0, 1, 2, 3],
                "supplied": {
                    "a": [0, k, 0, 0],
                    "b": [0, 0 if distinct else 2 * k, 2 * k if distinct else 0, 0],
                },
                "targets": {"y": [0, 0, k**2, 0]},
            }
        )
    return rows


def test_detect_product_between_knots_and_keep_centers_common():
    rows = rectangle()
    result = nominate_terms(rows, "y", ["a", "b"])
    assert result == nominate_terms(rows[::-1], "y", ["b", "a"])
    assert result["selected"] == {"inputs": ["a", "b"], "centers": [3, 4]}
    assert result["nominated"] == [result["selected"]]
    assert len(result["candidates"]) == 3
    (detail,) = result["candidates"][1]["evidence"]
    assert detail == {
        "first_active_interval": [1, 2],
        "active_intervals": 1,
        "checked_intervals": 2,
    }
    assert result["witness_signature_rank"] == 1
    assert result["witnesses"][0]["observed_target"]["train_3"] == 11
    assert result["witnesses"][0]["weighted_output_residual"] == "1"


def test_future_only_product_cannot_explain_earlier_difference():
    result = nominate_terms(rectangle(discrepancy=1), "y", ["a", "b"])
    assert result["selected"] is None
    assert (
        result["reason"] == "no_single_product_breaks_every_registered_prefix_relation"
    )
    assert result["witness_signature_rank"] == 0
    assert all(c["signature_class"] is None for c in result["candidates"])


@pytest.mark.parametrize("distinct, rank", [(False, 1), (True, 3)])
def test_distinguish_proportional_from_independent_witness_signatures(distinct, rank):
    result = nominate_terms(scaled_events(distinct), "y", ["a", "b"])
    assert [term["inputs"] for term in result["nominated"]] == [
        ["a", "a"],
        ["b", "b"],
        ["a", "b"],
    ]
    assert result["witness_signature_rank"] == rank
    classes = {tuple(r["signature_class"]) for r in result["candidates"]}
    assert len(classes) == rank


def test_compatible_output_yields_no_obligation_and_rejects_nonfitting_inputs():
    rows = rectangle()
    rows[-1]["targets"]["y"][2] = 10
    result = nominate_terms(rows, "y", ["a", "b"])
    assert result["reason"] == "no_measured_affine_discrepancy"
    assert result["nominated"] == [] and result["witness_signature_rank"] == 0
    bad = deepcopy(rows)
    bad[-1]["id"] = "val_003"
    with pytest.raises(ValueError, match="training events"):
        nominate_terms(bad, "y", ["a", "b"])
    with pytest.raises(ValueError, match="supplied inputs"):
        nominate_terms(rows, "y", ["a", "b", "c", "d"])
