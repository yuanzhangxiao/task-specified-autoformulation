import numpy as np
import pytest
from scipy.stats import binom

from scripts.physical_evidence import bayes, simulation
from scripts.physical_evidence.geometry import Panel, Space


def test_grid_uses_exact_one_sided_lower_limits():
    config = simulation.Experiment()
    a = config.error(9)
    assert a == pytest.approx(0.05 / 63)
    for count in (0, 1, 90, 99, 100):
        c = simulation.counts(np.arange(100) < count, a)
        if count:
            assert binom.sf(count - 1, 100, c["lower"]) == pytest.approx(a)
        else:
            assert c["lower"] == 0.0
    with pytest.raises(ValueError):
        simulation.counts(np.ones(20), a)
    assert (
        simulation.first(
            [{"repeats": 1, "x": {"lower": 0.899, "rate": 0.96}}], "x", 0.9
        )
        is None
    )


def test_simulate_reproducibly_paired_conservative_sensitivity():
    config = simulation.Experiment()
    x = np.linspace(-1, 1, 24)
    p = Panel((Space.affine("x", x), Space.affine("u", np.square(x))))
    prior = bayes.centered_prior(np.array([x, x**2]), 0.0, 1.0)
    e = np.random.default_rng(13).normal(size=(100, 24))
    args = (p, prior, x, 0.06, config.rule(9, 1.0), e, config.error(9))
    run = simulation.experiment(*args)
    assert run == simulation.experiment(*args)
    assert run["robust"]["rate"] <= run["combined"]["rate"] <= run["guard"]["rate"]
    assert run["combined"]["rate"] <= run["posterior"]["rate"]
    assert run["illustrative_draw"]["causal_role"] == "not_assessed"
