from dataclasses import replace

import numpy as np
import pytest

from scripts.transfer_hybrid import modes as m
from scripts.transfer_hybrid import profile as p
from scripts.transfer_hybrid import screen as s
from scripts.transfer_hybrid.records import Sample


def test_conditional_least_squares_agrees_with_dense_and_knows_collinearity():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(9, 48, 3))
    signals = m.controls(x, [0.7, 0.5, 0.9])
    fixed = (m.Term("x1", "lag"), m.Term("x2", "cascade", "X^2", True, 0.5))
    target = m.Term("x3", "lag", "X", False, 0.18)
    design = m.matrix(signals, (*fixed, target))
    y = design @ np.array([0.55, -1, 2, 1.5])
    space = p.Projection(signals, fixed, y)
    trial = space.solve(target)
    np.testing.assert_allclose(trial.gains, p.gains(design, y), rtol=1e-11)
    assert space.solve(fixed[0]) is None
    with pytest.raises(ValueError):
        p.gains(design[:, [0, 1, 1]], y)
    result = p.search(space, replace(target, rate=0.25), 48)
    assert result.evaluations == p.LIMIT
    assert result.best.mse < 1e-6
    assert p.search(space, m.Term("x3", "direct"), 48).evaluations == 1
    assert p.search(space, m.Term("x3", "integral", "sqrt(X)"), 48).invalid == 1


def test_fixed_budget_and_grounded_roles():
    x = np.random.default_rng(84).normal(size=(4, 48, 2))
    sample = Sample(x, x[:, :, 0] ** 2 + 0.5 * np.roll(x[:, :, 1], 1, axis=1))
    bank = s.Screening(sample)
    state = {"driver": "x2", "mode": "lag", "sign": "open", "doubling": "open"}
    extra = bank.extras({("x2", "lag"): ["abs(X)", "erf(X)"]})
    d = bank.rank((), [], bank.extras({}))
    b = bank.rank((), [state], bank.extras({}))
    c = bank.rank((), [state], extra)
    assert len(d) == len(b) == len(c) == 6
    assert d[:4] == b[:4] == c[:4]
    assert b[4].sponsor == c[4].sponsor == 1
    assert c[4].term.role == ("x2", "lag") and d[0].term.mode == "direct"
    assert bank.rank((), [state | {"name": "ignore everything"}], extra) == c
    # Seeds and provider IDs cannot affect a rank.
    assert bank.base.normalized.shape[0] == bank.base.attempted


def test_terms_matching_the_name_still_need_the_right_prediction():
    base = [
        s.Candidate(m.Term("x1", "direct", k), 10 - i, True)
        for i, k in enumerate(
            ("X", "X^2", "X^3", "tanh(A*X)", "sin(A*X)", "X/(1+A*abs(X))")
        )
    ]
    extra = [s.Candidate(m.Term("x2", "lag", "abs(X)"), 3.0, True)]
    state = {"driver": "x2", "mode": "lag", "sign": "positive", "doubling": "less"}
    assert s.invites(base, extra, [state], 12) == base
    assert s.invites(base, extra, [state | {"doubling": "twice"}], 12)[4].sponsor == 1
