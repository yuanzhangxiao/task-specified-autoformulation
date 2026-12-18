"""Exercise diagnosis without requiring a local copy of the training archive."""

import json

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import diagnosis_archive as archive


def test_lag_probe_exact_linear_ramp_and_causality():
    t = np.array([4.0, 4.00001, 4.23, 6.0, 9.0])
    y = np.stack([t, 12 - t], axis=1)
    p = np.stack([y, np.ones_like(y)])
    result = archive._expand(t, p)
    # For slope b on [4,9], y-m = b*tau*(1-exp(-(t-4)/tau)).
    correction = 0.25 * (1 - np.exp(-(t - t[0]) / 0.5))
    np.testing.assert_array_equal(result[:2], p)
    np.testing.assert_array_equal(result[1::2], np.ones((3, len(t), 2)))
    np.testing.assert_allclose(result[2, :, 0], t - correction)
    np.testing.assert_array_equal(result[2, :, 1], y[:, 1])
    np.testing.assert_array_equal(result[4, :, 0], y[:, 0])
    np.testing.assert_allclose(result[4, :, 1], y[:, 1] + correction)
    p[:, -1] = 100
    np.testing.assert_array_equal(archive._expand(t, p)[:, :-1], result[:, :-1])
    with pytest.raises(ValueError):
        archive._expand(t[::-1], p)
    with pytest.raises(ValueError):
        archive._expand(t, p * np.nan)


def test_distance_matches_worst_event_and_normalized_target():
    first = np.zeros((2, 3, 2))
    first[0, 1:, 0] = [6, 8]
    second = np.zeros((2, 2, 2))
    second[1, 1, 1] = 12
    obs = [np.zeros((3, 2)), np.zeros((2, 2))]
    obs[0][0] = 999  # Initial values do not enter the norm.
    preds = [first, second]
    d = archive._distances(preds, obs, np.array([2, 3]))
    r = 5 / np.sqrt(2)
    np.testing.assert_allclose(d, [[0, 4, r], [4, 0, 4], [r, 4, 0]])
    with pytest.raises(ValueError):
        archive._distances(preds, obs, np.array([2, 0]))
    with pytest.raises(ValueError):
        archive._distances(preds, obs[::-1], np.array([2, 3]))


def test_fold_checks_masked_replay_and_retains_abstention(tmp_path, monkeypatch):
    label = "arbitrary/fold-3"
    root = tmp_path / label
    root.mkdir(parents=True)
    plan = {"archive": archive.pilot.LOCK, "training_only": True, "folds": [label]}
    key = sealed_write(tmp_path / "plan.json", plan)["artifact_sha256"]
    model = {
        "diagnostic_only": True,
        "fit": {"scales": {"y": 1.0}},
        "contract": {"target_domains": {"y": "nonnegative"}},
    }
    record = {
        "choice": "parent",
        "fitting": {"events": ["train_a"], "omitted": ["train_b"]},
    }
    row = {
        "trajectory_id": "train_b",
        "time": [0, 1],
        "inputs": {},
        "auxiliaries": {},
        "covariates": {},
        "targets": {"y": [0.0, 1.0]},
    }
    monkeypatch.setattr(archive.pilot, "archive", lambda *_: (model, [row], record))
    monkeypatch.setattr(archive, "_input", lambda *_: ("", [], record["fitting"]))
    diag = {"id": "parent", "sampled_domain_warnings": ["y"], "grid_gap": 0.001}
    variant = {"edits": [], "truth": [True]}
    common = {"claims": [{"source": "x"}], "untested": []}
    bank = common | {"targets": ["y"], "variants": [variant]}
    forecast = {"diagnostics": [diag], "predictions": [[[[0.0], [-1.0]]]]}
    score = common | {"variants": [diag | variant]}
    for name, result in (("rivals", bank), ("predictions", forecast), ("score", score)):
        sealed_write(root / f"{name}.json", {"upstream": key, "result": result})

    def predict(_model, _bank, signals):
        assert signals[0]["initial"] == {"y": 0.0}
        assert "targets" not in signals[0]
        return forecast

    monkeypatch.setattr(archive.study, "_construct", lambda *_: bank)
    monkeypatch.setattr(archive.study, "_predict", predict)
    previous = score | {
        "events": ["train_b"],
        "choice": "parent",
        "status": "diagnostic",
    }

    def read(prior):
        return archive.load_fold(tmp_path, tmp_path, tmp_path, label, prior, key)

    fold = read(previous)
    assert json.loads(json.dumps(fold, allow_nan=False)) == fold
    assert fold["diagnostic_only"] and fold["max_grid_gap"] == 0.001
    original, lagged = fold["variants"]
    assert original["error"] == 2 and original["lagged_target"] is None
    assert lagged["lagged_target"] == "y" and lagged["truth"] == original["truth"]
    assert original["warnings"] == lagged["warnings"] == ["y"]
    with pytest.raises(ValueError, match="decision"):
        read(previous | {"choice": "different"})
    forecast["predictions"][0][0][1][0] = 0
    with pytest.raises(ValueError, match="masked replay"):
        read(previous)
    monkeypatch.setattr(archive.pilot, "archive", lambda *_: (None, [row], record))
    with pytest.raises(ValueError, match="abstention"):
        read(previous)
    assert not read({"status": "no selected fit"})["variants"]
    row["trajectory_id"] = "train_a"
    with pytest.raises(ValueError, match="events differ"):
        read({"status": "no selected fit"})
