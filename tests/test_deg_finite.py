"""Checks on the clock-free finite-population transition and renewal moments."""

from dataclasses import replace

import numpy as np
import pytest

from scripts import deg_finite as d2
from scripts import deg_simulation as sim


@pytest.mark.parametrize("cycle", [3, 16, 40, 60])
def test_renewal_eigenvectors(cycle):
    """Recover via age-transition eigenvectors independent of the renewal solver."""
    h = sim.division_probability(np.arange(1, 2 * cycle + 4), cycle)[1:]
    h[-1] = 1
    matrix = np.diag(1 - h[:-1], -1)
    matrix[0, :] = 2 * h
    vals, vectors = np.linalg.eig(matrix)
    index = np.argmax(vals.real)
    rate = vals[index].real
    age = vectors[:, index].real
    age /= sum(age)
    vals, vectors = np.linalg.eig(matrix.T)
    value = vectors[:, np.argmax(vals.real)].real
    value /= value @ age
    lag = (value * age) @ np.arange(len(h))
    renewal = 2 * value[0] / rate * (age @ h)
    # Second moment as a mixture of univariate and binomial offspring.
    q = 1 / rate
    division_second = (2 * q + 2 * q**2) * value[0] ** 2
    second = h * division_second + (1 - h) * q * np.r_[value[1:], 0.0] ** 2
    variance = age @ (second - value**2)
    np.testing.assert_allclose(
        d2.renewal(cycle), [rate - 1, renewal, variance, lag], rtol=1e-10
    )


def test_two_moments_and_feasible_boundaries():
    delta = np.array([-0.99, -0.6, -0.002, 0.003, 0.6, 0.99])
    death, birth = d2.probabilities(delta, 0.02)
    assert np.all(death >= 0) and np.all(birth >= 0)
    assert np.all(birth + death <= 1)
    np.testing.assert_allclose(birth - death, delta)
    np.testing.assert_allclose((birth + death - delta**2)[2:4], 0.02)


@pytest.mark.parametrize("name", d2.SCHEMES)
def test_model_occupancy_deterministic_replay_and_extinction(name):
    results = d2.sample(sim.SHIFT, name, 16, 101, 5)
    assert results.shape == (16, 6, 5)
    assert np.all(results[:, 0, 0] == 300)
    assert np.all(results[:, 0, 1:] == 0)
    assert np.all(results >= 0) and np.all(np.diff(results, axis=-1) <= 0)
    assert np.any(results[:, -1, 1] > 0)
    np.testing.assert_array_equal(results, d2.sample(sim.SHIFT, name, 16, 101, 5))
    founder = d2.sample(replace(sim.SHIFT, mutation=0), name, 50, 42, 5, founder=True)
    assert np.all(founder[:, 0, 1] == 1)
    assert np.any(founder[:, -1, 1] == 0)
    assert not np.any(founder[:, :, 2:])
    assert np.all(np.diff((founder[:, :, 1] > 0).astype(int), axis=1) <= 0)


def test_bad_model():
    with pytest.raises(ValueError):
        d2.sample(sim.SHIFT, "nonsense", 1, 11, 1)
    with pytest.raises(ValueError):
        d2.sample(sim.SHIFT, "geometric", 1, 11, 0)
    with pytest.raises(ValueError):
        d2.sample(sim.SHIFT, "geometric", 1, 11, 1, founder=True)
    with pytest.raises(ValueError):
        d2.renewal(1)


def test_freeze_before_test_and_identical_resume(tmp_path, monkeypatch):
    from scripts import deg_finite_study as study

    monkeypatch.setattr(study, "BLOCK", 2)
    monkeypatch.setattr(study, "BLOCKS", dict.fromkeys(study.BLOCKS, 1))
    monkeypatch.setattr(study, "SETTINGS", dict.fromkeys(study.SETTINGS, (sim.SHIFT,)))
    seen = []

    def fake_reference(split):
        seen.append(split)
        assert split in ("train", "validation")
        return np.full((1, 2, 101, 4), 0.05)

    def fake_sample(model, scheme, n, seed, **kwargs):
        counts = np.zeros((n, 101, 5), dtype=int)
        counts[:, :, 0] = 100
        counts[:, :, 1:] = 5 if scheme == "renewal" else 9
        return counts

    monkeypatch.setattr(study, "original", fake_reference)
    monkeypatch.setattr(d2, "sample", fake_sample)
    with pytest.raises(ValueError, match="Freeze selection"):
        study.select(tmp_path, test=True)
    lock = study.select(tmp_path)
    assert lock["winner"] == "renewal"
    assert seen == ["train", "validation"]
    study.evaluate(tmp_path, lock, "test")
    path = tmp_path / "test.npz"
    before = path.read_bytes()
    monkeypatch.setattr(d2, "sample", None)
    assert study.select(tmp_path, test=True) == lock
    study.evaluate(tmp_path, lock, "test")
    assert before == path.read_bytes()
    with pytest.raises(ValueError, match="Unexpected"):
        study.evaluate(tmp_path, lock | {"winner": "geometric"}, "test")
    checkpoint = tmp_path / "batches" / "test" / "renewal" / "shift50-0.npy"
    checkpoint.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Changed configuration"):
        study.evaluate(tmp_path, lock, "test")
    monkeypatch.setattr(study, "BLOCK", 4)
    with pytest.raises(ValueError, match="design changed"):
        study.select(tmp_path)


def test_aggregate_scores_and_non_crossing_intervals():
    from scripts import deg_finite_metrics as metrics

    a = np.zeros((2, 5, 101, 4))
    b = a.copy()
    b[:, :, :, 0] = 0.25
    errors = metrics.errors(a, b, b.mean(axis=1))
    assert errors["mean_rmse"] == errors["ode_rmse"] == 0.125
    assert errors["mean_total_variation"] == 0.25
    assert errors["sampling_rms"] == 0
    with pytest.raises(ValueError):
        metrics.errors(a[:, :1], b, b.mean(axis=1))
    assert metrics.contrast(a, "large")["delay_interval"] is None
    assert metrics.contrast(a, "large")["n_without_both_events"] == 5000
    a[0, :, 60:, 0] = 0.5
    a[1, :, 80:, 0] = 0.5
    assert metrics.contrast(a, "shift")["delay_interval"] == [20, 20]
    with pytest.raises(ValueError):
        metrics.contrast(a, "unknown")


def test_precision_centering_and_worst_coordinate():
    from scripts import deg_finite_precision as uncertainty

    a = np.zeros((2, 8, 21, 4))
    b = np.zeros((2, 10, 21, 4))
    b[1, :, 7, 2] = 0.75
    got = uncertainty.precision(a, b, draws=120)
    assert got["extreme_index"] == [1, 7, 2]
    assert got["mcse_gap"] == got["half_width"] == 0
    assert got["bootstrap_simultaneous95"] == [0.75, 0.75]
    b[1, :5, 7, 2] = 0.25
    got = uncertainty.precision(a, b, draws=120)
    assert got["half_width"] > 0
    assert got["gap"] == 0.5
    assert got == uncertainty.precision(a, b, draws=120)
    with pytest.raises(ValueError):
        uncertainty.precision(a, b[:, :1], draws=1)
