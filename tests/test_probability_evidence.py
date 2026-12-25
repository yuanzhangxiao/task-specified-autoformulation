"""Regression tests for separation of design, inference, actions and truth."""

import json

import numpy as np
import pytest

from scripts.constructed_assessment import apply, task, trial
from scripts.probabilistic_assessment import evidence as ev
from scripts.probabilistic_assessment import posterior as p
from scripts.probabilistic_assessment.__main__ import run
from tests.test_constructed_apply import example
from tests.test_constructed_study import put

PRIOR = p.Prior((1 / 3, 1 / 3, 1 / 3), 0.15, 0.1)


def test_five_wordings_and_guarantee_unchanged():
    packet = example()
    cfg = task.settings() | {"size": 40}
    t = apply.prepare(packet, cfg)
    pre = ev.issue(t, PRIOR, cfg)
    b = max(pre.law.menus["graph"], key=lambda g: g.logweight).law.mu
    old = trial.evaluate(t, pre.law, b, cfg)
    now = ev.evaluate(t, pre, b, cfg)
    assert now["protected_ranks"] == old["ranks"]["graph"]
    assert now["survive"] == old["submission"]["graph"]["keep"]
    assert not now["used_for_exclusion"]
    assert len(now["statements"]) == 5
    for k, v in now["statements"].items():
        assert v["action"] == old["specification"]["questions"][k]["action"]
        assert "reading_evidence" not in v
    response = now["probability"]["central"]
    assert (
        now["statements"]["influence_forbidden"]["conditional_probability"][
            "consistent"
        ]
        == response["none"]
    )
    assert (
        now["statements"]["unspecified"]["conditional_probability"]["possible_addition"]
        == response["effect"]
    )
    assert now["sizes"]["largest_observed_block"]["evidence"] == "above"
    assert {g["name"] for g in pre.record()["forecast"]["menus"]["graph"]}.issuperset(
        pre.axes[1].sources
    )
    prior2 = p.Prior((0.98, 0.01, 0.01), 2.0, 1000)
    other = ev.evaluate(t, ev.issue(t, prior2, cfg), b, cfg)
    assert now["protected_ranks"] == other["protected_ranks"]
    assert other["sizes"]["largest_observed_block"]["evidence"] == "at_or_below"
    assert pre.training is not None and "with_training" in now["probability"]
    t.y[0, 2] += 1
    with pytest.raises(ValueError, match="Training observations"):
        ev.evaluate(t, pre, b, cfg)


def test_matched_pair_in_physical_units():
    q = np.full(80, 2**-0.5 * 8 / 2)
    v = ev.assess_magnitudes((q, np.zeros(0)), 2, 3)
    assert v["largest_observed_block"]["evidence"] == "above"
    assert v["same_current_different_history"] is None
    assert v["largest_observed_block"]["lower"] < 8
    assert v["largest_observed_block"]["upper"] > 8


def test_missing_and_unmatched_interventions():
    public = example()
    cfg = task.settings() | {"size": 40}
    x = np.asarray(public["experiment"]["b"]["x"])
    x[:, 0, :] = 0
    public["experiment"]["b"]["x"] = x.tolist()
    t = apply.prepare(public, cfg)
    msg = ev.evaluate(t, ev.issue(t, PRIOR, cfg), np.zeros(t.d.steps * len(x)), cfg)
    assert msg["survive"] == ["N", "C", "H"]
    assert "no_matched_change" in msg["flags"]
    assert all(v is None for v in msg["probability"]["central"].values())
    assert msg["sizes"]["largest_observed_block"] is None


def test_one_public_assessment_and_immutable_resume(tmp_path):
    a, b, root = tmp_path / "a", tmp_path / "b", tmp_path / "run"
    public = example() | {
        "prior": {"masses": [0.5, 0.25, 0.25], "delta": 0.1, "scale": 0.2}
    }
    put(a, public)
    with pytest.raises(ValueError):
        run("issue", a, root, outcomes=b)
    pre = run("issue", a, root)
    assert pre == run("issue", a, root)
    assert not b.exists()
    x = np.asarray(public["experiment"]["b"]["x"])
    y = 1.25 + x[:, 0] + 0.5 * x[:, 1]
    put(b, {"y": y.tolist()})
    r = run("assess", a, root, pre["issued"], b)
    assert r == run("assess", a, root, pre["issued"], b)
    assert r["model_conditional"]["effect"] > 0.99 and not r["used_for_exclusion"]
    item = json.loads((root / "assessment.json").read_text())["value"]
    assert "comparison_only" not in item and item["statement"] == "current_only"
    with pytest.raises(ValueError, match="Changed release"):
        run("assess", a, root, "bad", b)
    y[:, 1:] += 0.1
    put(b, {"y": y.tolist()})
    with pytest.raises(ValueError):
        run("assess", a, root, pre["issued"], b)
    put(a, public | {"truth": 1})
    with pytest.raises(ValueError):
        run("issue", a, root)
