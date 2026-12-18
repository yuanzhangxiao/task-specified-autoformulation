"""Differentiate a sealed synthetic fit without running or selecting new fits."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import locked_sensitivities as adapter
from scripts import run_response_rehearsal as study
from tests.test_response_rehearsal import _example


def test_ordinary_replay_and_derivative_units(tmp_path, monkeypatch):
    tasks, rows = _example(tmp_path, monkeypatch)
    joint, root = tmp_path / "joint", tmp_path / "rehearsal"
    study.base.run(joint, tasks=tasks, guarded=True)
    lock = study.run(root, tasks=tasks, reuse=joint, protected=True)

    def reject(*args, **kwargs):
        pytest.fail("Unexpected optimizer execution")

    monkeypatch.setattr(study.engine.candidate_fitting, "fit_candidate", reject)
    packet = adapter.load(root, tasks[0])
    assert packet["status"] == "ready"
    label = f"{tasks[0]}/full"
    assert packet["choice_sha256"] == lock["choices"][label]
    audit = {}
    keys, errors, names, events, lo, hi = adapter.extract(packet, audit=audit)
    assert audit["method"] == "automatic"
    assert keys == ["a", "b"]  # "c" multiplies an unexcited channel and is fixed
    assert names == ["y"]
    assert list(events) == packet["events"] == sorted(r["trajectory_id"] for r in rows)
    assert np.all(lo <= 0) and np.all(hi >= 0)
    assert errors.shape == (1, sum(len(r["time"]) for r in rows), 3)
    e = adapter.refit_feedback.engine_for(packet)
    for curve in packet["curves"]:
        window = events[curve["trajectory_id"]]
        ref = np.asarray(curve["predicted"]["y"]) - curve["observed"]["y"]
        np.testing.assert_allclose(errors[0, window, 0], ref / e.scale[0])

    def replay(key, step):
        params = packet["fit"]["parameters"].copy()
        params[key] += step * max(0.1, abs(params[key]))
        curves = e.replay({"parameters": params})[1]["curves"]
        return np.concatenate([c["predicted"]["y"] for c in curves])

    for j, key in enumerate(keys):
        slope = (replay(key, 1e-5) - replay(key, -1e-5)) / (2e-5 * e.scale[0])
        np.testing.assert_allclose(errors[0, :, j + 1], slope, rtol=1e-7, atol=1e-8)

    # Emulate a singular intermediate derivative of a smooth composite.
    derivative = adapter.feature_refit._derivative

    def partial(flow, ca):
        raw = derivative(flow, ca)

        def invalid(*args):
            values = np.asarray(raw(*args))
            values[:, 0] = np.nan
            return values

        return invalid

    monkeypatch.setattr(adapter.feature_refit, "_derivative", partial)
    checked = adapter.extract(packet, audit=audit)
    assert audit["method"] == "checked_finite_difference_fallback"
    assert audit["nonfinite_columns"] == [keys[0]]
    assert audit["calls"] > 0 and not audit["reasons"]
    np.testing.assert_allclose(checked[1], errors, rtol=1e-7, atol=1e-8)

    def unstable(engine, point, units, info):
        info["reasons"].append("unstable_derivative")
        return []

    monkeypatch.setattr(adapter.fit_information, "_columns", unstable)
    with pytest.raises(ValueError, match="agreement"):
        adapter.extract(packet, audit=audit)
    assert audit["reasons"] == ["unstable_derivative"]
    stale = deepcopy(packet)
    stale["fit"]["parameters"]["a"] += 0.01
    with pytest.raises(ValueError, match="verified"):
        adapter.extract(stale)
    rows[0]["targets"]["y"][2] += 1
    assert adapter.load(root, label)["status"] == "withheld"


def test_fold_and_unverified_label_read_no_trajectories(tmp_path, monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("Unexpected trajectory access")

    monkeypatch.setattr(study.engine, "_input", reject)
    for label in ("missing/full", "meter/fold-0", "../outside"):
        row = adapter.load(tmp_path, label)
        assert row["status"] == "withheld"
        assert "fit" not in row
        with pytest.raises(ValueError, match="verified"):
            adapter.extract(row)


def test_abstentions_are_preserved_without_interpreting_candidates(
    tmp_path, monkeypatch
):
    row = {"status": "abstain", "reason": "no_eligible_fit", "omitted": []}
    monkeypatch.setattr(adapter.receipts, "load", lambda root, label: row.copy())
    assert adapter.load(tmp_path, "meter") == row
