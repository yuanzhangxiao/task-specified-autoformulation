"""Bound variables differ from missing inputs and misspecified predictions."""

import pytest

from scripts.hypothesis_expansion import notation as n


@pytest.mark.parametrize(
    "expr", ["z+v", "x", "z*z_2", "z1", "z+state", "z**2+x", "ζ", "2z", "zz"]
)
def test_no_mixed_or_undeclared_argument(expr):
    assert n.replace_bound_argument(expr, "readout") == expr


def test_secondary_alpha_renaming_never_changes_the_old_result():
    law = {
        "drive": "x/(1+x)",
        "loss": "z**2",
        "readout": "z*z",
        "explanation": "unchanged z",
    }
    raw = {"a": {"status": "proposed", "row": law}}
    claim = {
        "onset": "flat_tangent",
        "doubling": "less_than_twice",
        "after": "declining",
    }
    panel = {"slots": [{"claim": claim, "calls": {"guided": "a"}}]}
    (result,) = n.inspect(panel, raw, True)
    assert result["before"]["status"] == "not_admissible"
    assert result["after"]["status"] == "certified"
    assert n.rewrite(raw["a"])["row"]["explanation"] == "unchanged z"
    assert law["loss"] == "z**2" and n.rewrite({"status": "truncated"}) == {
        "status": "truncated"
    }


def test_invalid_formula_stays_invalid_even_when_names_repair():
    law = {
        "drive": "x",
        "direct": "0",
        "readout": "z/(z-z)",
        "speed": "1",
        "stages": "one",
    }
    raw = {"a": {"status": "proposed", "row": law}}
    claim = {"onset": "flat_tangent", "doubling": "twice", "after": "declining"}
    (item,) = n.inspect(
        {"slots": [{"claim": claim, "calls": {"primary": "a"}}]}, raw, False
    )
    assert item["after"]["status"] == "outside_grammar"
