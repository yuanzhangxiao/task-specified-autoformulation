"""A name change never erases scope changes or missing fitted objects."""

from types import SimpleNamespace

import pytest

from scripts.independent_verifier import panel


def design(**extra):
    return dict(
        {
            "naming": "named",
            "tier": "all",
            "system": "q",
            "law": "linear",
            "stride": 1,
            "replicate": 5,
            "percent": 0,
            "primary": False,
        },
        **extra,
    )


def test_matching_changes_naming_alone():
    a = design()
    b = design(naming="anonymous")
    assert panel.same_design(a, b) and panel.same_design(b, a)
    for k in ["system", "law", "tier", "stride", "percent", "replicate"]:
        assert not panel.same_design(a, b | {k: "other"})
    assert not panel.same_design(a, a)
    assert panel.stratum(design(primary=True)) == "Original"
    assert panel.stratum(design(percent=8)) == "8% noise"


def test_supplement_does_not_borrow_renamed_packets_from_the_full_panel():
    universe = SimpleNamespace(design={"a": design(), "b": design(naming="anonymous")})
    assert panel.compare(universe, {}, {})["paired"] == []


def test_compare_renaming_and_scope():
    def row(partial):
        return {
            "scope": {"checks": [], "coverage": {"unbound": ["L4"] if partial else []}},
            "selection": {},
            "models": {"a": {"cases": {"effects": {"checks": []}}}},
        }

    fit = {"a": {"result": {"loss": 2.0}}}
    q = panel.pairing(row(True), row(False), fit, fit)
    assert q["matched"] == q["same_verdict"] == 1 and not q["same_coverage"]
    with pytest.raises(ValueError, match="start"):
        panel.pairing(row(True), row(True), fit, {})
    with pytest.raises(ValueError, match="Admission"):
        panel.pairing(row(True), row(True) | {"models": {}}, fit, fit)
