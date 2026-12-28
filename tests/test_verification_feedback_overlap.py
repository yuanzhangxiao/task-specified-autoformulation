import pytest

from scripts.verification_feedback import overlap


def test_any_new_structure_in_band_is_distinct_from_the_chosen_one():
    parent = {"eligible": 2, "passes": 2, "updated_band": True, "union_minimum": 0.02}
    best = {
        "slot": "a",
        "eligible": True,
        "passes": True,
        "protected": True,
        "prior_graph": True,
        "in_static_calls": True,
        "in_static_graphs": True,
        "competitive": True,
        "loss": 0.02,
    }
    alt = best | {
        "slot": "b",
        "loss": 0.0207,
        "prior_graph": False,
        "in_static_calls": False,
    }
    out = overlap.counts(parent, [best, alt], "a")
    assert out["new_in_band"] and not out["selected_child_graph_absent"]
    assert out["selected_child_tried_by_fixed"] and out["passes_outside_fixed_calls"]
    assert not out["passes_outside_fixed_graphs"]
    assert not overlap.counts(parent, [best, alt | {"loss": 0.022}], "a")["new_in_band"]
    with pytest.raises(ValueError):
        overlap.counts(parent, [best, alt], "z")
    with pytest.raises(ValueError):
        overlap.counts(parent | {"passes": 1}, [best, alt], "a")
