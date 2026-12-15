"""Training-only evidence binding and independent event protection."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import readout_protection as p
from scripts import run_protected_readout as pilot


@pytest.fixture
def parent():
    key = "Y+responseLag*X+responseLag*Y"
    return {
        "common": {
            "key": key,
            "starts": {
                "a": {"per_target": {"U": 0.8}},
                "b": {"per_target": {"U": 1.0}},
            },
            "exclusions": {k: {"nmse": [1.0, 1.1]} for k in key.split("+")},
        },
        "stability": [{"key": key} for _ in range(3)] + [{"key": "responseLag*X"}],
    }


def test_lock_uses_worst_start_and_omissions(parent):
    edit = p.bind(parent, ["X", "Y"])
    assert edit["editable"] == "Y"
    assert edit["fixed"] == ["H*X", "H*Y"]
    assert edit["support"]["H*Y"] == {
        "without_over_reference": 1.1,
        "omission_frequency": 0.75,
        "protected": True,
    }
    parent["common"]["exclusions"]["responseLag*X"]["nmse"] = [1.0, 1.049]
    parent["stability"][0]["key"] = "responseLag*X"
    with pytest.raises(ValueError, match="supported"):
        p.bind(parent, ["X", "Y"])


def test_incomplete_evidence_abstains(parent):
    parent["common"]["exclusions"]["responseLag*Y"]["nmse"] = []
    with pytest.raises(ValueError, match="removal"):
        p.bind(parent, ["X", "Y"])
    parent["stability"][0]["key"] = None
    with pytest.raises(ValueError, match="omission"):
        p.bind(parent, ["X", "Y"])


def test_model_can_only_edit_one_atom(parent):
    edit = p.bind(parent, ["X", "Y"])
    proposals, ledger = p.register(
        edit, {"one": "X**2", "two": "Y+H*X", "three": "tanh(Y)"}
    )
    assert [s["status"] for s in ledger["gpt_oss"]] == [
        "invalid",
        "invalid",
        "accepted",
    ]
    assert proposals["gpt_oss_three"] == ["H*X", "H*Y", "tanh(Y)"]
    assert len(proposals) == 5
    assert all(terms[:2] == edit["fixed"] for terms in proposals.values())


def test_do_not_refit_duplicates_or_impute_missing_calls(parent):
    edit = p.bind(parent, ["X", "Y"])
    proposals, ledger = p.register(
        edit, {"one": "Y*Y", "two": "Y*Y*Y", "three": "Y*Y**2"}
    )
    assert len(proposals) == 4
    assert ledger["gpt_oss"] == [
        {"status": "control"},
        {"status": "accepted", "key": "deterministic_one", "shared": True},
        {"status": "duplicate"},
    ]
    assert all(
        r["status"] == "missing_response" for r in p.register(edit, None)[1]["gpt_oss"]
    )


def test_integrate_meal_knots_and_reject_external_or_duplicated_rows():
    row = {
        "trajectory_id": "train_a",
        "time": [0, 2, 5],
        "inputs": {"meal_rate_g_per_min": [0, 6, 0]},
    }
    assert p.doses([row]) == {"train_a": 15}
    for rows in (
        [row, row],
        [row | {"time": [0, 0, 3]}],
        [row | {"trajectory_id": "val_001"}],
    ):
        with pytest.raises(ValueError, match="training"):
            p.doses(rows)


def test_reindex_doses_ties_existing_total_guards_and_worst_fit():
    amounts = {"a": 5, "b": 7, "c": 1, "d": 7}
    reference = {
        "event_targets": {
            i: {"U": v} for i, v in zip(amounts, [2, 1, 1, 1], strict=True)
        }
    }
    budget = p.limits(reference, amounts)
    assert budget["hard"] == ["a", "b", "d"]
    ids = list(reversed(amounts))
    total = np.array([0.8, 3, 4, 3])
    for mode, expected in zip(
        p.MODES, ([0.8, 3, 4, 3], [0.8, 3, 1, 2], [0.8, 1.1, 1, 2]), strict=True
    ):
        assert p.tighten(ids, total, budget, mode) == pytest.approx(expected)
    assert total.tolist() == [0.8, 3, 4, 3]
    with pytest.raises(ValueError, match="labels"):
        p.tighten(ids[:-1], total, budget, "hard")
    with pytest.raises(ValueError, match="roster"):
        p.limits(reference, {"a": 2})


def test_event_check_does_not_substitute_pooled_error():
    review = {"event_targets": {"Z": {"U": 0.2}, "A": {"U": 0.1}}}
    result = pilot.verify_events(
        review, [0.1, 0.2], ["A", "Z"], np.array([0.1 - 1e-10, 0.19])
    )
    assert result["over_cap"] == ["Z"]
    with pytest.raises(ValueError, match="replay differ"):
        pilot.verify_events(review, [0.2, 0.1], ["A", "Z"], np.ones(2))
    with pytest.raises(ValueError, match="Unmatched"):
        pilot.verify_events(review, [0.1], ["A"], np.ones(1))


def test_exclude_one_start_success_and_report_no_response():
    start = {
        "eligible": True,
        "per_target": {"U": 1.0},
        "terms": ["H", "x"],
        "U": {"a": 1.0},
    }
    rows = {
        k: {"square": deepcopy(start), "extra": deepcopy(start)} for k in pilot.f.STARTS
    }
    ledger = {
        "deterministic": [{"status": "accepted", "key": "extra"}],
        "gpt_oss": [{"status": "missing_response"}],
    }
    recipe = {"doses": {"a": 9}, "limits": {k: {"nmse": {"a": 1.0}} for k in rows}}
    original = dict.fromkeys(rows, start)
    rows["slower"]["extra"]["eligible"] = False
    rows["retained"]["extra"]["per_target"]["U"] = 0.01
    result = pilot.score(original, rows, ledger, recipe)
    assert result["arms"]["gpt_oss"]["status"] == "missing_response"
    assert result["arms"]["deterministic"]["choice_including_controls"] == "reference"
    assert result["candidates"]["extra"]["worst"] is None
    rows["slower"]["extra"]["terms"] = ["H", "y"]
    with pytest.raises(ValueError, match="term sets"):
        pilot.score(original, rows, ledger, recipe)


def test_report_distinguishes_peak_shape_and_nmse():
    from scripts import report_protected_readout as report

    row = {
        "trajectory_id": "train_b",
        "time": [0, 1, 2],
        "predicted": {"Gp": [1, 2, 1], "U": [1, 2, 1], "I": [3, 2, 1]},
        "observed": {"U": [1, 3, 1]},
    }
    reference = {"curves": [row], "event_targets": {"train_b": {"U": 0.5}}}
    trial = deepcopy(reference)
    trial["curves"][0]["predicted"]["U"] = [1, 3, 2]
    guard = {"caps": {"train_b": 0.5}}
    result = report.differences(reference, trial, guard)["train_b"]
    assert result["active"] and result["delta"] == 0
    assert result["signed_error"] == 1 and result["at_minute"] == 2
    assert result["peak_height_error"] == 0
    trial["curves"][0]["predicted"]["I"][0] = 4
    with pytest.raises(ValueError, match="upstream"):
        report.differences(reference, trial, guard)
