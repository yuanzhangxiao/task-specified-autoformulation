"""Training-only transfer comparison, blinding and conditional bound checks."""

import json
from copy import deepcopy

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import blind_transfer as bt
from scripts import run_blind_transfer as run


def test_ceiling_integrates_supplied_rates_and_requires_training():
    row = {
        "trajectory_id": "train_0",
        "time": [0.0, 2.0, 3.0],
        "targets": {"y": [1.0, 4.0, 4.0]},
        "inputs": {"u1": [5.0, 8.0, 1.0], "u2": [0.0, 4.0, 0.0]},
        "covariates": {"a1": 5.0, "a2": 2.0, "b1": 1.0, "b2": 1.0, "w": 1.0, "x0": 1.0},
        "auxiliaries": {},
    }
    bound = bt.local_ceiling(run.SURVEY, [row])
    assert bound["witnesses"][0]["time"] == 2
    assert bound["witnesses"][0]["ceiling"] == 3
    assert bound["largest_gap"] == 1
    assert bound["exceeding_events"] == {"0.01": 1, "0.1": 1}
    with pytest.raises(ValueError, match="train"):
        bt.local_ceiling(run.SURVEY, [row | {"trajectory_id": "val_0"}])
    row["targets"]["y"][1] = 3
    assert bt.local_ceiling(run.SURVEY, [row])["largest_gap"] == 0
    row["covariates"]["a2"] = 0
    with pytest.raises(ValueError, match="positive"):
        bt.local_ceiling(run.SURVEY, [row])


def test_masked_data_and_no_omitted_target_leakage():
    rows = run.masked(run.PACKETS[0])
    assert not any(n in json.dumps(rows) for n in run.COLUMNS)
    omitted = rows[0]["trajectory_id"]
    first = bt.fold(run.SURVEY, rows, omitted, diverse=True)
    other = deepcopy(rows)
    other[0]["targets"]["y"][4] += 2.0
    second = bt.fold(run.SURVEY, other[::-1], omitted, diverse=True)
    for arm in bt.ARMS:
        one, two = first[arm], second[arm]
        assert len(one["fits"]) == bt.LIMIT
        assert one["pool"] == two["pool"]
        assert one["fits"] == two["fits"]
        assert one["winner"] == two["winner"]
        assert one["forecast"]["nmse"] != two["forecast"]["nmse"]
        assert (
            one["forecast"]["curves"][0]["predicted"]
            == two["forecast"]["curves"][0]["predicted"]
        )
        assert all(f["fit"]["budget"] == bt.BUDGET for f in one["fits"])
    pool = first["linked"]["pool"]
    labels = [s["family"].split("outlet-")[-1] for s in pool]
    assert set(labels[: bt.LIMIT]) == set(labels)
    with pytest.raises(ValueError, match="existing"):
        bt.fold(run.SURVEY, rows, "train_no_such_event")
    with pytest.raises(ValueError, match="complete"):
        bt.decide(
            bt.local_ceiling(run.SURVEY, rows), [first], first | {"omitted": None}
        )


def test_abstain_on_incomplete_or_divergent_evidence():
    assert (
        bt.recommend({"linked": None, "isolated": 0.0}, False, 0.01)["decision"]
        == "undetermined"
    )
    assert (
        bt.recommend({"linked": 0.2, "isolated": 0.3}, True, 0.01)["decision"]
        == "undetermined"
    )
    scores = {"linked": 0.0001, "isolated": 0.0002}
    assert bt.recommend(scores, True, 0.01)["decision"] == "linked"
    assert bt.recommend(scores, False, 0.01)["decision"] == "isolated"
    assert "no proof" in bt.recommend(scores, False, 0.01)["basis"]
    assert (
        bt.recommend({"linked": 0.01, "isolated": 0.001}, True, 0.01)["decision"]
        == "undetermined"
    )
    with pytest.raises(ValueError, match="finite"):
        bt.recommend({"linked": float("nan"), "isolated": 0.001}, False, 0.01)


def test_review_fails_before_lock_and_on_panel_mismatch(tmp_path):
    sealed_write(tmp_path / "plan.json", {"training": []})
    with pytest.raises(FileNotFoundError, match="decisions"):
        run.review(tmp_path)
    sealed_write(tmp_path / "decisions.json", {"plan": "stale"})
    with pytest.raises(ValueError, match="lock"):
        run.review(tmp_path)
