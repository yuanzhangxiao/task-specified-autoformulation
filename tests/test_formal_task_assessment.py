"""Read-only checks on previously selected models and interventions."""

from copy import deepcopy

import pytest

from autoformalism.staged_topology import content_hash
from scripts.formal_tasks import assess, observed, sensitivity
from tests.test_graph_release_contrasts import _events


def _example():
    """The entire apparent effect of the command is carried by a supplied proxy."""
    rows = _events()
    for r in rows:
        r["auxiliaries"]["proxy"] = r["targets"]["y"].copy()
    curves = [deepcopy(r["targets"]) for r in rows]
    return rows, curves, observed.stats(rows, curves, {"y": 1.0})


def test_identical_joint_fit_can_hide_no_command_response(monkeypatch):
    rows, curves, stats = _example()
    seen = []

    def issue(q):
        assert set(q) == {"initial", "inputs", "auxiliaries", "time", "covariates"}
        seen.append(q)
        return {
            "predicted": {"y": q["auxiliaries"]["proxy"]},
            "design": content_hash(q),
            "fallback": False,
        }

    monkeypatch.setattr(observed.predict, "one", issue)
    before = deepcopy(rows)
    (probe,) = observed.probes(rows, curves, stats, ())
    assert len(seen) == 2 and rows == before
    assert stats["nmse"] == 0.0 and probe["pair"]["adequate"]
    assert probe["pair"]["predicted"] == probe["pair"]["observed"] == 5
    assert probe["with_on_aux"]["max_abs"] == probe["with_off_aux"]["max_abs"] == 0


def test_crossed_fallback_is_missing_not_a_false_zero(monkeypatch):
    rows, curves, stats = _example()

    def fallback(q):
        return {"design": content_hash(q), "fallback": True}

    monkeypatch.setattr(observed.predict, "one", fallback)
    (probe,) = observed.probes(rows, curves, stats, ())
    assert probe["with_on_aux"] is probe["with_off_aux"] is None
    rows[0]["covariates"] = {"unexpected": 1}
    with pytest.raises(ValueError, match="Noncomparable"):
        observed.probes(rows, curves, stats, ())


def test_scores_do_not_omit_failed_targets_or_events():
    rows, curves, stats = _example()
    with pytest.raises(ValueError):
        observed.stats(rows, curves[:1], {"y": 1.0})
    with pytest.raises(ValueError):
        observed.stats(rows, [{}, {}], {"y": 1.0})
    with pytest.raises(ValueError):
        observed.stats(rows, [curves[0], {"y": [1, 2, float("nan"), 2]}], {"y": 1.0})
    assert observed.joint_counts([stats])["contrasts"] == [1, 1]
    assert observed.compare(stats, stats)["practical"] == "tie"
    curves[1]["y"][-1] = 0
    poorer = observed.stats(rows, curves, {"y": 1.0})
    changes = observed.compare(stats, poorer)
    assert changes["practical"] == "higher" and changes["checks"]["lost"] > 0


def test_neutral_rerun_distinguishes_roundoff_from_different_outputs():
    base = [{"x": [1.0, 2.0]}, {"x": [2.0, 1.0]}]
    b = deepcopy(base)
    b[0]["x"][1] += 1e-12
    result = sensitivity.distances(base, b, {"x": 2.0})
    assert not result["exact"] and result["same_curves"] == 1
    assert 0 < result["maximum_sd"] < 1e-12
    for bad in (
        b[:1],
        [{}, {}],
        [b[0], {"x": [2.0]}],
        [b[0], {"x": [2.0, float("inf")]}],
    ):
        with pytest.raises(ValueError):
            sensitivity.distances(base, bad, {"x": 2.0})


def test_inference_cannot_receive_later_target_data(monkeypatch):
    monkeypatch.setattr(assess.predict, "load", lambda *a: ())
    with pytest.raises(ValueError, match="prediction information"):
        assess._predict(None, "", _events(), "")
