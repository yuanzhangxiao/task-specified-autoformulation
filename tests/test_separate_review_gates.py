"""Training-only strata must add up to the registered whole-panel comparison."""

import json

import numpy as np
import pytest

from scripts.graph_completion.tally import METRICS
from scripts.information_revision.intervals import Intervals
from scripts.joint_admission import features
from scripts.separate_protection.landmarks import Landmarks
from scripts.separate_protection.metrics import band
from scripts.separate_protection.policy import ARMS
from scripts.separate_review import gates
from tests.test_graph_completion_numeric import artificial


def _decision(name, *reasons):
    return {"model": name, "separate_failures": json.dumps(reasons)}


def test_mean_at_optimum_can_veto_first_order_response_gain():
    """Two post-start errors with mean a+h and half-difference a-h."""
    a, h = 0.1, 0.0004
    old, revised = np.array([0.0, 2 * a]), np.array([2 * h, 2 * a])
    before = np.mean(old**2)
    excess = np.mean(revised**2) - before
    gain = np.diff(old)[0] ** 2 - np.diff(revised)[0] ** 2
    assert excess == pytest.approx(2 * h**2)
    assert gain == pytest.approx(8 * a * h - 4 * h**2)
    assert band("nmse", before) < excess < gain / 4
    assert revised.mean() ** 2 - old.mean() ** 2 < band("clock_mean", a**2)


def test_full_window_reversal_remains_a_timing_failure():
    """Document the optimization-only edge of the archived masked maximum."""
    data = artificial()[0].data
    w = features.Waves(Intervals(data))
    w.truth[: w.slices[1]] = 1.0
    w.dominant[0] = 0
    marks = Landmarks(w)
    packed = np.zeros((*w.shape, 1))
    packed[0, : w.slices[1], 0] = -2.0
    _, penalty, ok = marks.peaks(packed)
    assert not ok[0] and penalty[0, 0] == 4.0
    # A single point outside the expanded window restores the zero option.
    w.truth[w.slices[1] - 3 : w.slices[1]] = 0.0
    packed[0, w.slices[1] - 3 : w.slices[1], 0] = -1.0
    _, penalty, ok = Landmarks(w).peaks(packed)
    assert not ok[0] and penalty[0, 0] == 1.0


def test_nested_decisions():
    old = _decision("old")
    other = _decision("b")
    assert gates.partition(old, old, old) == ("unchanged", "prior")
    assert gates.partition(old, other, other) == ("pass", "keep")
    rejected = _decision("c", "nmse/0", "level_shape/0")
    assert gates.partition(old, rejected, old) == ("both", "prior")
    assert gates.partition(old, rejected, other) == ("both", "alternate")
    assert gates.partition(old, _decision("c", "time/2"), old)[0] == "components_only"
    with pytest.raises(ValueError):
        gates.partition(old, other, old)
    with pytest.raises(ValueError):
        gates.partition(old, old, rejected)


def _metrics(v):
    return {m: v if m in ("nmse", "mean") else 0 for m in METRICS}


def test_replicated_assignments_weighted_equally_and_missing_batch_fails():
    # Only one repetition proposed a different fit. The full effect is half
    # its change. Repeating the command twice adds no new independent system.
    choices, scores = [], []
    totals = {}
    for arm in ARMS:
        for rep in ("a", "b"):
            changed = arm == "guided" and rep == "a"
            choice = _decision("candidate", "nmse/0") if changed else _decision("old")
            row = {"job": f"plant/{rep}", "changed": str(changed), "arm": arm}
            choices.append(row | choice)
            for wave in ("first", "second"):
                scores.append(row | {"batch": wave} | _metrics(4 if changed else 1))
        totals[arm] = _metrics(2.5 if arm == "guided" else 1)
    summary = {
        "batches": {"first": {}, "second": {}},
        "overall": {
            "systems": {k: {"plant": v} for k, v in totals.items()},
            "families": {"plant": "example"},
        },
    }
    rows = list(gates._by_assignment(choices, scores, summary))
    result = gates.attribution(rows, totals)["protected-guided"]
    assert result["nmse_only"]["assignments"]["mean"] == -3
    assert result["nmse_only"]["contribution"]["nmse"] == -1.5
    assert result["unchanged"]["contribution"]["nmse"] == 0
    with pytest.raises(ValueError):
        list(gates._by_assignment(choices, scores[:-1], summary))
    with pytest.raises(ValueError):
        list(gates._by_assignment(choices, [*scores, scores[0]], summary))
    with pytest.raises(ValueError):
        gates.attribution(rows, totals | {"protected": _metrics(2)})
