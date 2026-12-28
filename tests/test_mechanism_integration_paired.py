"""Score only matched, truly issued and independently verified predictions."""

import pytest

from scripts.mechanism_integration import allocation_review as audit


def test_curve_pairing_and_selected_identity():
    old = {
        "event": "flat",
        "schedule": [5, 6],
        "observed": {"y": [5, 5]},
        "models": {"m/initial": "x", "m/revision": "y"},
    }
    revised = old | {"models": {"m/stop": "x", "m/spend": "y"}}
    assert audit.paired({"q": old}, {"q": revised}, "m", True) == {
        "flat": {"stop": "x", "spend": "y"}
    }
    with pytest.raises(ValueError, match="Overlapping"):
        audit.paired({"q": old}, {"q": revised}, "m", False)
    with pytest.raises(ValueError, match="Changed"):
        audit.paired({"q": old}, {"q": revised | {"observed": {}}}, "m", True)
    with pytest.raises(ValueError, match="Unpaired"):
        audit.paired({"q": old}, {"z": revised}, "m", True)


def test_score_belongs_to_exact_selection():
    selected = {
        "fit": {"gain": 2},
        "assessment": {"loss": 1, "grade": "supported", "cost": [2]},
        "endorsed": False,
    }
    branch = {"selected": {"winner": selected}, "forecast": "winner", "charged": 20}
    score = {"fallback": False, "nmse": 2, "raw_nmse": 2, "status": "valid"}
    item = {"fit": "fit-" + audit.ids.content_hash(selected["fit"]), "score": score}

    def check(v):
        return audit.potential(branch, {"event": {"yes": v}}, "yes")

    assert check(item)["passed"] and not check(item)["endorsed"]
    for row in [
        item | {"fit": "bad"},
        item | {"score": score | {"fallback": True}},
        item | {"score": score | {"status": "invalid"}},
        item | {"score": score | {"raw_nmse": 8}},
    ]:
        with pytest.raises(ValueError, match="attribute"):
            check(row)


def test_no_replay_of_an_unsealed_plan(tmp_path):
    with pytest.raises((OSError, ValueError)):
        audit.allocation_forecast.predict(tmp_path, "4" * 64, "3" * 64, reverse=True)
    assert not (tmp_path / "allocation").exists()
