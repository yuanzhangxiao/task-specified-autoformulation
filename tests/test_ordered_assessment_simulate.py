"""Coverage, matching and resume checks for the simulation controls."""

import numpy as np
import pytest

from scripts.ordered_assessment import bank, geometry, simulate, storage


@pytest.mark.parametrize("name", storage.settings()["scenarios"])
def test_geometry_and_noise(name):
    cfg = storage.settings()
    src = simulate.Source.build(name)
    a, b = src.draw(2, storage.stream(cfg, "check", 99))
    assert a.shape == b.shape == (128,)
    g = geometry.build(src.d.b, 0)
    if name == "identical":
        assert g.dimensions == (0, 0)
    elif name == "never_returns":
        assert g.dimensions[0] > 0 and not g.dimensions[1]
    else:
        assert min(g.dimensions) > 0
    x, z = g.basis()
    base, direct, history = src.matrices
    assert np.max(abs(x @ base[128:]), initial=0) < 1e-12
    assert np.max(abs(z @ direct[128:]), initial=0) < 1e-12
    if g.dimensions[1]:
        assert np.linalg.norm(z @ history[128:]) > 1e-3
    large = bank.equations(src.d, "broad")[-1]
    r = np.linalg.lstsq(large, history, rcond=None)[0]
    assert bool(np.linalg.norm(large @ r - history) > 1e-4) == (name == "new_dynamics")


def test_misspecification_is_paired():
    cfg = storage.settings()

    def data(name):
        s = simulate.Source.build(name)
        a, b = s.draw(0, storage.stream(cfg, "observation", s.trial_seed(24)))
        return np.r_[a, b]

    assert np.array_equal(data("correlated_known"), data("correlated_ignored"))
    eps = np.arange(50.0).reshape(5, 10)
    assert geometry.whiten(simulate.noise(eps, 0.8), 10, 0.8) == pytest.approx(
        eps.ravel()
    )


def test_checkpoint_tampering(tmp_path):
    cfg = storage.settings()
    cfg.update(block_per_truth=1, synthetic_grid=40)
    args = next(simulate.jobs(tmp_path, "test", cfg))
    initial = simulate._work(args)
    assert simulate._work(args) == initial
    path = tmp_path / (initial[0] + ".json")
    path.write_text(path.read_text().replace('"start": 0', '"start": 1'))
    with pytest.raises(ValueError, match="digest"):
        simulate._work(args)
    with pytest.raises(ValueError):
        list(simulate.jobs(tmp_path, "test", dict(cfg, block_per_truth=7)))
