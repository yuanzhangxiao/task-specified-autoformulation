import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtri

from scripts.physical_evidence import bayes, design
from scripts.physical_evidence.geometry import Instrument, Panel, Policy, Space


def test_spherical_lower_bound_matches_independent_boundary():
    def ceiling(n):
        return design.spherical_ceiling(n - 2, 0.5 * math.sqrt(n), 0.05)

    assert max(map(ceiling, range(3, 339))) == pytest.approx(0.899782, abs=1e-6)
    assert ceiling(339) == pytest.approx(0.900562, abs=1e-6)
    assert design.required_repeats(1, 0.5, Instrument(1), 0.05, 0.90) == 35


def test_bounded_repeats_and_bias():
    c = design.required_repeats
    assert c(12, 0.1, Instrument(0.2), 0.05, 0.9) == 3
    assert c(12, 0.1, Instrument(0.2, 0.6), 0.05, 0.9) is None
    assert c(12, 0.1, Instrument(0.2, 0.25), 0.05, 0.9) == 8
    assert c(12, -0.1, Instrument(0.2), 0.05, 0.9) is None
    assert c(12, 1.0, Instrument(0.2, 1.0), 0.05, 0.9) == 1
    with pytest.raises(ValueError):
        c(0, 0.1, Instrument(1), 0.05, 0.95)
    with pytest.raises(ValueError):
        design.spherical_ceiling(2, 1.0, 1.0)


def test_procedure_bound_holds_even_for_missing_families():
    x = np.linspace(-1, 1, 24)
    panel = Panel((Space.affine("T", x), Space.affine("R", np.cos(x))))
    prior = bayes.centered_prior(np.array([x, np.cos(x)]), 0.0, 1.0)
    rule = Policy(0.1, 0.05 / 9, 0.95, contamination=0.01)
    ideal = design.plan(panel, prior, x, Instrument(0.1), 32, rule)
    assert ideal.combined_lower > 0.999
    assert ideal.guard.upper >= ideal.combined_lower
    impossible = design.plan(panel, prior, np.cos(x), Instrument(0.1), 32, rule)
    assert impossible.combined_lower == 0.0
    assert impossible.combined_upper <= rule.alpha
    large = replace(rule, bias=0.095)
    bad = design.plan(panel, prior, x, Instrument(0.1), 1, large)
    assert bad.posterior_maximum < rule.threshold
    assert bad.combined_upper == 0
    assert bad.any_level_test_upper < 0.9
    assert (
        design.plan(panel, prior, x, Instrument(0.1, 1.0), 64, rule).combined_lower == 0
    )


def test_nearest_rule_power_is_bounded_even_off_the_proposed_trace():
    x = np.linspace(-1, 1, 12)
    p = Panel((Space.affine("T", x), Space.affine("R", np.cos(x))))
    rule = Policy(0.2, 0.05, 0.95)
    d = np.array([0.12, 0.8])
    gap = 0.2 - d[0]
    critical_sd = math.sqrt(12) * gap / (ndtri(0.9) - ndtri(0.05))
    assert design.any_rule_ceiling(p, d, critical_sd, rule) <= 0.9 + 1e-10
