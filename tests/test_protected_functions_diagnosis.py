"""Prefix lower bounds for matched, unbalanced and unsupported experiments."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.feedback_paths.graph import Flow
from scripts.independent_verifier.training import Training
from scripts.protected_functions import diagnosis
from tests.test_feedback_paths_fit import oscillator
from tests.test_process_evidence_interpret import B


def _row(i, ends, drive=None, init=0.0):
    clock = list(range(len(ends) + 1))
    return {
        "trajectory_id": f"train_{i}",
        "time": clock,
        "targets": {"position": [init, *ends]},
        "inputs": {"drive": drive or clock},
        "auxiliaries": {"load": [i] * len(clock)},
        "covariates": {},
    }


def test_three_events_disjoint_prefixes_unequal_duration_and_exact_variance():
    rows = [
        _row(0, [1, 2]),
        _row(1, [3, 5, 6]),
        _row(2, [5, 0], [0, 1, 6]),
        _row(3, [8, 4], init=1),
    ]
    _, model = oscillator()
    t = Training.prepare(B, rows)
    r = diagnosis.audit(t, asdict(model), 0.1)
    # Prefix 1 has three readings, prefix 2 only the first two. Count each once.
    ss = 0
    for y, w in [([1, 3, 5], [1 / 2, 1 / 3, 1 / 2]), ([2, 5], [1 / 2, 1 / 3])]:
        mean = np.average(y, weights=w)
        ss += sum(v * (mean - a) ** 2 for a, v in zip(y, w, strict=True))
    assert r["bound"] == pytest.approx(ss / (4 * t.data.info["sd"]["position"] ** 2))
    assert r["witnesses"][0]["pairs"] == 3
    assert r["by_target"]["y1"]["distinct_classes"] == 2
    assert r["witnesses"][0]["largest"]["sample"] == 1
    assert r["witnesses"][0]["source"] == "u2"
    # Even a fitted zero could be changed, so all declared flows participate.
    alt = replace(model, flows=(*model.flows, Flow(("+z1",), "level", ("u2",), True)))
    assert diagnosis.audit(t, asdict(alt), 1)["bound"] == 0.0
    result = diagnosis.audit(replace(t, rows=list(reversed(rows))), asdict(model), 0.1)
    assert result["bound"] == r["bound"]


def test_inconclusive_or_out_of_scope_never_triggers_missing_route():
    rows = [_row(0, [1, 2]), _row(1, [4, 5], [0.0, 1 + 1e-12, 2])]
    t = Training.prepare(B, rows)
    _, model = oscillator()
    for v in (t, replace(t, noisy=True), replace(t, measured=np.array([False]))):
        assert not diagnosis.audit(v, asdict(model), 0.1)["witnesses"]
    with pytest.raises(ValueError, match="loss"):
        diagnosis.audit(t, asdict(model), np.inf)
    assert diagnosis.ancestors(
        {("x", "y"), ("y", "x"), ("v", "x"), ("v", "w")}, "y"
    ) == {"x", "y", "v"}


def test_single_control_scores_cannot_be_summed():
    _, model = oscillator()
    t = Training.prepare(B, [_row(0, [2, 2]), _row(1, [1.99, 2])])
    # More stringent absolute threshold can leave a positive exact bound immaterial.
    result = diagnosis.audit(t, asdict(model), 0.1)
    assert result["bound"] > 0 and not result["witnesses"]
    assert diagnosis.explain(None)["stage"] == "no_graph"
    assert (
        diagnosis.explain({"slots": [], "gate": {"reason": "already_accurate"}})["best"]
        is None
    )
