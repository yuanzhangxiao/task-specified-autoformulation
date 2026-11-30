"""Checks for the simulator-wide forecast-error certificate."""

from decimal import Decimal, localcontext
from itertools import product

import numpy as np
import pytest

from scripts import bound_synthetic_forecast_nmse as proof


def test_flow_enclosures_bracket_high_precision_reference():
    with localcontext() as ctx:
        ctx.prec = 70
        for x, k, t, p in product(
            (0.349999, 1.0, 2.000001),
            (0.0, 0.25, 0.85, 4.0),
            (0.25, 0.3, 2.0),
            proof.POWERS,
        ):
            initial, rate, time = map(Decimal.from_float, (x, k, t))
            if p == 1:
                value = initial * (-rate * time).exp()
            else:
                r = Decimal.from_float(p - 1)
                value = (initial ** (-r) + r * rate * time) ** (-1 / r)
            assert Decimal.from_float(proof._flow(x, k, t, p, False)) <= value
            assert Decimal.from_float(proof._flow(x, k, t, p, True)) >= value


def test_true_power_rate_always_remains_in_enclosing_cell():
    rates = np.linspace(*proof.RATES, 121)
    z = np.linspace(0.949999, 1.050001, 81)
    for p in (1.0, 1.5):
        lo, hi = proof._training_rate_bounds(
            rates[:-1, None], rates[1:, None], z, 0.3, p, p
        )
        assert np.all(lo <= rates[:-1]) and np.all(hi >= rates[1:])


def test_full_numeric_envelope_and_failure_on_unregistered_noise(monkeypatch):
    evidence = proof.certify()
    values = evidence["upper_by_design_true_candidate"]
    assert len(values) == 12
    assert 25 < max(values.values()) < 26 < evidence["raw_nmse_limit"]
    monkeypatch.setattr(proof.generator, "NOISE", 0.008)
    with pytest.raises(ValueError, match="Unregistered acquisition"):
        proof.certify()
