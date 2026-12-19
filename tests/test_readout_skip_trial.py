"""Safety and determinism of the conditional constrained-fit screen."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import readout_skip_trial as trial


def test_disjoint_branches_and_omitted_constraints():
    y = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 2.0]])
    # No gain can produce a higher first output.
    x = np.ones((6, 1))
    c = np.zeros(6)
    caps = np.ones(2)
    assert trial._bound(x, y, c, 1.0, caps, None)[0] == "order"
    x[0, 0] += 1e-10
    assert trial._bound(x, y, c, 1.0, caps, 0.2)[0] == "dominated"
    assert trial._bound(x, y, c, 1.0, caps, 0.25)[0] == "solve"
    assert trial._bound(x, y, c, 1.0, caps * 0.1, None)[0] == "caps"
    assert trial._bound(x, y, c, 1.0, caps * 0.25, None)[0] == "solve"
    # Extra rows aren't measurements, even if the term is enormous there.
    assert (
        trial._bound(np.vstack([x, [1e10]]), y, np.r_[c, 1e6], 1.0, caps, None)[0]
        == "solve"
    )
    with pytest.raises(ValueError):
        trial._bound(-x, y, c, 1.0, caps, None)


def test_no_false_skip_known_feasible_gain_and_event_losses():
    rng = np.random.default_rng(602)
    for _ in range(50):
        x = rng.random((20, 3))
        c = rng.uniform(1.0, 2.0, 20)
        g = rng.uniform(0.0, 1.0, 3)
        y = (x @ g + c).reshape(4, 5)
        noise = rng.normal(size=(4, 4))
        y[:, 1:] += noise
        caps = np.mean(noise**2, axis=1)
        assert trial._bound(x, y, c, 1.0, caps, float(caps.mean()))[0] == "solve"


def test_cache_honors_panel_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(trial, "_panel", lambda case, shot, exhaustive: {"m": case})
    args = tmp_path, "x", "hash", "a", None, False
    assert trial._job(args) == {"m": "a"}
    monkeypatch.setattr(trial, "_panel", lambda *_: pytest.fail("replayed"))
    assert trial._job(args) == {"m": "a"}
    with pytest.raises(ValueError, match="identity"):
        trial._job((tmp_path, "x", "other", "a", None, False))


def test_archive_verification_rejects_a_changed_nonwinning_support():
    item = {
        "terms": [["a"]],
        "gains": [1.0],
        "tau": 1.0,
        "nmse": 0.01,
        "per_event": [0.01],
    }
    screen = {
        "ordered": {"a": item, "b": item | {"nmse": 0.015}},
        "ids": ["train_1"],
        "grid": [1.0],
        "initial": 0.0,
        "n_supports": 2,
        "scales": {"a": 1.0},
    }
    reference = {"screen": screen, "diagnosis": {"events": [{"cap": 1.0}]}}
    new = deepcopy(screen) | {"profiles": [{"action": "solve"}] * 2, "caps": [1.0]}
    assert trial._verify(new, reference)["matched"] == 2
    new["ordered"]["b"]["nmse"] += 0.001
    with pytest.raises(ValueError, match="support winner"):
        trial._verify(new, reference)


def test_lag_ties_and_solver_roundoff_are_protected():
    x = np.ones((6, 1))
    c = np.zeros(6)
    y = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 2.0]])
    # Best constant fit has MSE 0.25 and is within the solver's 2e-8 slack.
    caps = np.full(2, 0.25 - 1e-8)
    assert trial._bound(x, y, c, 1.0, caps, 0.25 - 1e-10)[0] == "solve"
    # At extremely large offsets, avoid relying on a formal order inequality.
    y[0, 0] += 0.1
    assert trial._bound(x, y, np.full(6, 1e14), 1.0, caps, None)[0] == "solve"
