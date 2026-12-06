"""Sampled one-gain compatibility can be checked before any joint refit."""

import numpy as np
import pytest

from scripts.audit_input_gain_transfer import common_interval, gain_effect


def test_closed_interval_matches_direct_forecasts_with_orthogonal_error():
    r, h = np.array([1, -1, 3]), np.array([1, -1, 0])
    for g in (-1, 0, 0.5, 1, 2, 3):
        effect = gain_effect(r, h, g)
        assert effect["best_single_gain"] == 1
        assert effect["nonworsening_interval"] == [0, 2]
        assert (effect["mse_at_nominated_gain"] <= effect["mse_before"]) == (
            0 <= g <= 2
        )
    negative = gain_effect(-r, h, 1)
    inert = gain_effect(r, np.zeros_like(h), 1)
    assert inert["mse_before"] == inert["mse_at_nominated_gain"]
    assert common_interval({"a": effect, "b": negative, "c": inert}) == [0, 0]
    assert common_interval({"a": effect, "c": inert}) == [0, 2]
    assert common_interval({"c": inert}) is None
    with pytest.raises(ValueError, match="aligned"):
        gain_effect([0, np.nan], [3, 1], 0)
