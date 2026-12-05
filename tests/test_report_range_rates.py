"""Check the matched example and reference identities used in the rate report."""

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts.report_range_rates import _comparison, paired_example


def test_matched_example_follows_same_rates_at_next_harder_demand():
    group = {
        "best": {"id": "01/055/1-16", "fraction": 1 / 16},
        "fractions": [1 / 4, 1 / 8, 1 / 16],
    }
    key = "01/055/1-8"
    old = {key: {"lost_features": [["e1", "excursion"], ["e2", "turn_timing"]]}}
    new = {key: {"lost_features": []}}
    assert paired_example(group, old, new) == (key, ["e1"], old[key], new[key])
    assert (
        paired_example(group, {key: {"lost_features": [["e2", "turn_timing"]]}}, new)
        is None
    )
    assert paired_example(group | {"fractions": [1 / 16]}, old, new) is None
    assert paired_example(group | {"best": None}, old, new) is None


def test_comparison_rejects_a_search_from_another_experiment(tmp_path):
    before, after = (tmp_path / s for s in ("before", "after"))
    recorded = sealed_write(before / "even/search.json", {"outcomes": {}})
    sealed_write(after / "even/search.json", {"outcomes": {"another": {}}})
    group = {"search": recorded["artifact_sha256"]}
    with pytest.raises(ValueError, match="Displayed searches differ"):
        _comparison(after, before, "even", group, group, {}, "y", "K")
