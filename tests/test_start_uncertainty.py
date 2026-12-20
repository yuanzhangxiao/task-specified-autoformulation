"""Calibrated starts for the affine illustration, separate from cohort inference."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from scripts import start_uncertainty as demo


def test_initial_conditioning_limits_and_noise():
    assert demo.initial_update(2, 1, 4, 1) == pytest.approx((3, np.sqrt(0.5)))
    assert demo.initial_update(0, 2, 3, 0) == (3, 0)
    assert demo.initial_update(0, 0, 3, 2) == (0, 0)
    with pytest.raises(ValueError, match="Conflicting"):
        demo.initial_update(2, 0, 3, 0)
    with pytest.raises(ValueError, match="Invalid"):
        demo.initial_update(2, -1, 3, 0)


@pytest.mark.parametrize("n,r", [(4, 0), (5, 2), (3, 7), (40, 4)])
def test_log_score_matches_direct_integration(n, r):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    sd = rng.uniform(0.5, 2, n)
    b = rng.normal(size=(n, r))
    v = np.diag(sd**2) + b @ b.T
    assert demo.log_score(x, sd, b) == pytest.approx(
        multivariate_normal.logpdf(x, cov=v)
    )
    with pytest.raises(ValueError):
        demo.log_score(x, sd, b[1:])
    with pytest.raises(ValueError):
        demo.log_score(x, 0 * sd, b)


def test_independent_noise_can_induce_dependent_residuals():
    cfg = {"decay": 0.05, "n": 20, "alpha": 0.05, "trials": 50_000, "seed": 42}
    zero = demo.check(ratio=0.0, **cfg)
    assert zero["ignore_start_exact"] == pytest.approx(0.05)
    assert zero["ignore_start_simulation"] == zero["account_for_start_simulation"]
    full = demo.check(ratio=1.0, **cfg)
    assert full["ignore_start_exact"] > 0.45
    for name in ("ignore_start", "account_for_start"):
        assert full[name + "_simulation"] == pytest.approx(
            full[name + "_exact"], abs=0.01
        )
    with pytest.raises(ValueError):
        demo.check(ratio=-0.2, **cfg)


def test_restart_without_new_simulation(tmp_path, monkeypatch):
    r = demo.run(tmp_path)
    monkeypatch.setattr(demo, "check", lambda **_: pytest.fail("repeated"))
    assert demo.run(tmp_path) == r
