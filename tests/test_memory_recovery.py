"""Numerical and policy regression tests for training-only temperature recovery."""

from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research import fit_protection as guard
from autoformalism.research import memory_recovery as study
from autoformalism.research.memory_protection import DualSearch
from autoformalism.research.staged_fit_search import Search
from scripts import run_memory_recovery as cli
from tests.test_staged_fitting import _example


def _setup():
    c, s, rows = _example()
    c.update(targets=["T"], target_domains={"T": "positive"})
    for r in rows:
        r["targets"] = {"T": r["targets"]["y"]}
    s["graph"] = {
        "variable_types": {"T": "differential"},
        "sources": {"T": ["T", "u", "d"]},
        "initializers": {"T": {"mode": "observed_initial", "channel": "T"}},
    }
    params = {"a": 1.0, "b": 2.0, "pr": -2.1}
    s["formula"] = {
        "parameters": params,
        "initializers": {},
        "equations": {"T": "a*d+b*u-exp(pr)*(T-3)"},
    }
    e = Search(c, s, rows, {"unused_inputs": ["v"], "fixed": {}}, 0)
    e.set_resolution(4)
    pair = {
        "target": "T",
        "driver": "u",
        "on": "train_2",
        "off": "train_0",
        "start": 1,
        "peak_time": 2,
        "observed": 2.0,
        "rms": np.sqrt(3.0),
        "adequate": True,
        "informative": True,
        "sign_ok": True,
        "mandatory": False,
    }
    report = {
        "fit": {"parameters": params, "scales": e.scales},
        "contrasts": {"pairs": [pair]},
        "landmarks": [],
        "reasons": [],
        "events": {f"train_{i}": {"T": v} for i, v in enumerate([0.08, 0.09, 0.1])},
        "nmse": 0.09,
        "per_target": {"T": 0.09},
    }
    return e, report, [{"target": "T", "index": 2, "trajectory_id": "train_2"}]


def test_guard_intersection_keeps_distinct_worst_events_and_checks_ties():
    e, r, p = _setup()
    parent = deepcopy(r)
    parent["events"]["train_0"]["T"] = 0.11
    parent["events"]["train_1"]["T"] = 0.11
    # Old pooled and parent caps may protect different worst events.
    r["events"]["train_0"]["T"] = 0.102
    r["events"]["train_1"]["T"] = 0.105
    prior = deepcopy(r)
    prior["events"]["train_2"]["T"] = 0.02
    search = DualSearch(e, parent, r, p, 70, prior=prior)
    refs = [guard.limits(ref) for ref in (r, prior, parent)]
    for i in range(3):
        assert search.caps[i] == pytest.approx(
            min(v["events"][f"train_{i}"]["T"] for v in refs) + guard.ROUND_OFF / 2
        )
    assert search.caps[0] == pytest.approx(0.11 + guard.ROUND_OFF / 2)
    assert search.caps[1] == pytest.approx(0.105 + guard.ROUND_OFF / 2)
    assert search.caps[2] == pytest.approx(0.022 + guard.ROUND_OFF / 2)


@pytest.mark.parametrize("change", ["peak", "adequacy", "reversal", "scale"])
def test_guard_incompatibility_is_explicit(change):
    e, r, p = _setup()
    other = deepcopy(r)
    if change == "peak":
        other["contrasts"]["pairs"][0]["peak_time"] = 1
    if change == "adequacy":
        other["contrasts"]["pairs"][0]["adequate"] = False
    if change == "reversal":
        other["landmarks"].append({"reversal_retained": True})
    if change == "scale":
        other["fit"]["scales"]["T"] *= 2
    with pytest.raises(ValueError):
        DualSearch(e, other, r, p, 12)


@pytest.mark.parametrize("diagnostic", [False, True])
def test_physical_rate_gradient_includes_event_and_response_guards(diagnostic):
    e, r, p = _setup()
    search = DualSearch(e, r, r, p, 100, points_only=diagnostic)
    z = search.encode(e.start)
    z[search.j] += 0.04
    assert search.encode(search.decode(z)) == pytest.approx(z)
    h = np.zeros_like(z)
    h[search.j] = 1e-6
    errors, features, matrix = search.evaluate(z, True)
    left = search.evaluate(z - h)
    right = search.evaluate(z + h)
    for block, a, b in zip((errors, features, matrix), left, right, strict=True):
        assert block[..., search.j + 1] == pytest.approx(
            (b[..., 0] - a[..., 0]) / 2e-6, abs=1e-6, rel=1e-5
        )
    if diagnostic:
        assert np.mean(features[..., 0] ** 2) == pytest.approx(errors[0, -2, 0] ** 2)
    assert matrix[0, 0] / 1000 == pytest.approx(np.mean(features[..., 0] ** 2))
    tiny = DualSearch(e, r, r, p, 1).run(r["fit"]["parameters"])
    assert (
        tiny["calls"] == 1 and tiny["stop"] == "budget" and not tiny["terminal_matches"]
    )


def test_evidence_is_at_original_time_and_sign():
    curve = {
        "trajectory_id": "train_001",
        "time": [0, 1, 2],
        "observed": {"T": [1, 2, 1]},
        "predicted": {"T": [1, 0.9, 2]},
    }
    point = {
        "trajectory_id": "train_001",
        "time": 1,
        "observed": 2,
        "index": 1,
        "floor": 0.1,
    }
    (row,) = study.evidence([curve], [point])
    assert not row["within"] and row["error"] == pytest.approx(-1.1)
    assert row["predicted_above_initial"] < 0 < row["observed_above_initial"]
    with pytest.raises(ValueError, match="Changed"):
        study.evidence([curve], [point | {"index": 2}])


def test_boundary_and_one_bad_point_withhold_replacement_even_if_stress_passes():
    group = {
        "selected": 0,
        "check": {"numerical_agreement": True, "preserved": True},
        "information": {"status": "locally_constrained"},
        "attempts": [
            {"stop": "ok", "loss": 0.1, "point_mse": 0.2, "points": [{"within": True}]}
            for _ in range(2)
        ],
    }
    stages = {
        k: deepcopy(group) for k in ("pooled", "profile", "protected", "points_only")
    }
    parent = {"point_mse": 0.3}
    assert study.decision(parent, stages)["eligible"]
    stages["protected"]["attempts"][1]["points"][0]["within"] = False
    stages["profile"]["attempts"][0]["stop"] = "rate_boundary"
    assert set(study.decision(parent, stages)["reasons"]) == {
        "original_point_outside_floor",
        "pooled_rate_boundary",
    }
    stages["protected"]["selected"] = None
    assert not study.decision(parent, stages)["eligible"]


def test_cannot_write_into_an_original_bundle(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        cli.run(tmp_path / "a" / "attempts", tmp_path / "a", tmp_path / "b", 1)
