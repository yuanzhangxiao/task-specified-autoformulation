"""One 20-slot decision, including the common starting system."""

from dataclasses import replace

import pytest

from scripts.feedback_paths import integrate, nominate, trials
from scripts.feedback_paths.fit import LIMIT
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator


def test_complete_oscillator_search_even_with_boundary_starts(tmp_path):
    b = brief()
    rows, _ = oscillator()
    d = integrate.Data.prepare(b, rows)
    _, options, groups = nominate.deterministic(b, d, None)
    results = {}
    for name, option in options.items():
        s = trials.one(tmp_path, b, d, option, "synthetic", name)
        results[name] = s["result"] | {"cost": option.model.cost}
    assert trials.decision(results, groups, None)["D"]["minimum"] < 1e-7


def test_band_is_global_and_failed_slots_do_not_move():
    keys = [str(i) for i in range(20)]
    policy = {"sample": keys}
    params = {k: {"cost": [100], "loss": 1.0, "issues": ["unavailable"]} for k in keys}
    assert trials.decision(params, policy, None)["sample"]["key"] == "numerical_only"
    for i in range(3):
        params[str(i)] = {"cost": [3 - i], "loss": 0.1 + i * 0.003, "issues": []}
    winner = trials.decision(params, policy, 0.106)["sample"]
    assert winner["key"] == "1" and winner["band"] == ["0", "1"]
    assert trials.decision(params, policy, 0.104)["sample"]["key"] == "parent"
    with pytest.raises(ValueError, match="Unequal"):
        trials.decision(params, {"x": [*keys[:-1], "1"]}, None)
    with pytest.raises(ValueError, match="count"):
        trials.charge({"work": {"local": 6, "rollout": LIMIT, "audits": 2}})


def test_resumed_job_reuses_exact_fits_and_rejects_mismatched_starts(
    tmp_path, monkeypatch
):
    rows, model = oscillator()
    b = brief()
    d = integrate.Data.prepare(b, rows)
    option = nominate.Option("return", model, 0)
    key = (tmp_path, b, d, option, "cafe", "first")
    record = trials.one(*key)
    monkeypatch.setattr(trials.fit, "train", lambda *_: pytest.fail("cache miss"))
    assert trials.one(*key) == record
    with pytest.raises(ValueError, match="Changed"):
        trials.one(tmp_path, b, d, replace(option, start=1), "cafe", "first")
