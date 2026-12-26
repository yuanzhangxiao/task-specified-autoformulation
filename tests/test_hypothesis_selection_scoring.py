"""Matched assignments, full coverage and no post-selection inference."""

import pytest

from scripts.hypothesis_selection import scoring, selection


def panel(v, fallback=False):
    record = {
        "origin": "algorithm",
        "scientific_eligible": True,
        "fallback": fallback,
        "nmse": v,
    }
    choice = {
        "key": "model",
        "common": "supported",
        "common_checks_complete": True,
        "changed": True,
        "in_original_band": False,
        "loss": v,
        "all_vetoed": False,
    }
    scores = {k: record.copy() for k in scoring.LABELS}
    selected = {p: {k: choice.copy() for k in selection.ARMS} for p in selection.RULES}
    return {"scores": scores}, selected


def test_never_relabel_a_fallback_as_scientific_support():
    first, selected = panel(1)
    second, _ = panel(3, fallback=True)
    record = scoring.aggregate([first, second], selected)["protected/H"]
    assert record["n"] == 2 and record["nmse"] == 2
    assert record["primary_with_checks"] == record["fallbacks"] == 1
    selected["protected"]["H"]["common_checks_complete"] = False
    assert (
        scoring.aggregate([first], selected)["protected/H"]["primary_with_checks"] == 0
    )
    del second["scores"]["earlier/D"]
    with pytest.raises(ValueError, match="Incomplete"):
        scoring.aggregate([first, second], selected)
    first["scores"]["original/F"]["nmse"] = float("inf")
    with pytest.raises(ValueError, match="Invalid event"):
        scoring.aggregate([first], selected)


def test_system_means_keep_both_halves_and_family_sensitivity():
    def data(v):
        event, choices = panel(v)
        event["scores"]["protected/H"]["nmse"] = 1
        return scoring.aggregate([event], choices)

    systems = {
        k: {"A": data(v), "B": data(v + 2), "full": data(19)}
        for k, v in zip("abc", (0, 2, 4), strict=True)
    }
    x = scoring.summary(systems, {"b": "a"})
    original = x["omitted"]["original/H"]
    assert original["mean"] == 3 and original["mean_by_group"] == 3.5
    assert original["selections"] == 6 and original["worst_event"] == 6
    delta = scoring.compare(x["omitted"])["protected/H - original/H"]
    assert (delta["delta"], delta["lower"], delta["tied"]) == (-2, 2, 1)
    assert delta["leave_one_system"] == [-3, -1]
    assert x["full"]["original/H"]["mean"] == 19
    with pytest.raises(ValueError, match="group"):
        scoring.summary(systems, {"d": "a"})


def test_verification_failure_blocks_join(monkeypatch, tmp_path):
    def reject(*args):
        raise ValueError("incomplete predictions")

    monkeypatch.setattr(scoring, "verify", reject)
    monkeypatch.setattr(scoring.transfer, "packet", lambda *a: pytest.fail("premature"))
    with pytest.raises(ValueError, match="incomplete predictions"):
        scoring.run(None, tmp_path, "", "", {})
