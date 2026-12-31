"""Causal response filter, leakage boundaries and deterministic eligibility."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths.integrate import inputs
from scripts.independent_verifier.training import Training
from scripts.robust_transfer import invariant as inv
from tests.test_process_evidence_interpret import B
from tests.test_rivals_grammar import problem


def signals(scale=1.0, duration=1.0, names=("lamp", "e", "f")):
    source, a, b = names
    task = problem([source], [a, b], [{"kind": "path", "source": source, "target": a}])
    channels = list(task.channels)
    channels[1] = channels[1].model_copy(update={"domain": "nonnegative"})
    brief = replace(B, task=task.model_copy(update={"channels": tuple(channels)}))
    t = np.linspace(0, 1, 25)
    rows = []
    for i, r in enumerate([-1.5, -1, -0.5, 0, 0.5, 1, 1.5, 1.5]):
        x = np.tanh(r) * (1 - np.exp(-t * 8))
        rows.append(
            {
                "trajectory_id": f"train_{i:03}",
                "inputs": {source: [r * scale] * len(t)},
                "auxiliaries": {},
                "covariates": {},
                "targets": {
                    a: (x * scale).tolist(),
                    b: (scale * (0.8 + x) ** 2).tolist(),
                },
                "time": (duration * t).tolist(),
            }
        )
    return Training.prepare(brief, rows)


def test_exact_step_and_ramp_including_small_interval():
    time = np.array([0, 1e-12, 0.1, 0.8, 15.1])
    y = inv.filters(time, np.column_stack((np.ones(len(time)), time)), [1.0])
    np.testing.assert_allclose(y[:, 0], -np.expm1(-time), rtol=3e-14)
    np.testing.assert_allclose(y[2:, 1], (time + np.expm1(-time))[2:], rtol=3e-14)
    assert y[1, 1] == pytest.approx(5e-25, rel=1e-10, abs=0)
    with pytest.raises(ValueError):
        inv.filters(time[::-1], np.zeros((5, 1)), [1])


def test_no_outcome_arguments_full_cv_and_prefix_causality():
    t = signals()
    report = inv.train(t)
    assert inv.train(t) == report and report["status"] == "available"
    assert report["folds"][-1] == [6, 7] and report["work"]["linear_solves"] == 29
    assert report["omission_loss"] < report["persistence_loss"]
    q = inputs(t.rows[0])
    a = inv.predict(t.brief, report["fitted"], q)
    q["inputs"] = {"lamp": [-1.5] * 10 + [1e6] * 15}
    b = inv.predict(t.brief, report["fitted"], q)
    assert min(b["f"]) >= 0 and min(a["e"]) < 0
    for name in a:
        assert a[name][:10] == b[name][:10]
        assert a[name][0] == q["initial"][name]
        assert a[name][-1] != b[name][-1]
    with pytest.raises(ValueError):
        inv.predict(t.brief, report["fitted"], q | {"targets": a})


def test_renaming_and_changing_units():
    t = signals()
    alt = signals(2, 4, ("z", "zzz", "aaa"))
    for data in (t, alt):
        assert inv.train(data)["status"] == "available"
    p, q = [
        inv.predict(a.brief, inv.train(a)["fitted"], inputs(a.rows[0]))
        for a in (t, alt)
    ]
    np.testing.assert_allclose(
        np.array(list(p.values())) * 2, list(q.values()), atol=1e-10
    )


def test_missing_scale_or_unsupported_data_is_not_an_excuse_to_use_other_folds():
    t = signals()
    assert inv.train(replace(t, noisy=True))["fitted"] is None
    rows = t.rows[:2]
    rows[0]["targets"]["e"] = [0] * len(rows[0]["time"])
    bad = inv.train(Training.prepare(t.brief, rows))
    assert bad["status"] == "unresolved_ArithmeticError"
    assert bad["work"]["linear_solves"] == 4 and bad["fitted"] is None
    assert (
        inv.train(replace(t, rows=t.rows[-2:]))["status"] == "no_eligible_complements"
    )
