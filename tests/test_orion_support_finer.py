"""The sensitivity analysis never changes the primary case or its predictions."""

import pytest

from scripts.orion_support import finer


def test_finer_check_preserves_primary_and_forecast_review():
    c = {
        "failure": "grid",
        "calls": 100,
        "training": 0.1,
        "illustration_only": {"nmse": 0.4, "review": True},
    }
    record = {"audit": {"training_nmse": 0.1001, "grid_difference": 0.0001}}
    alt = finer.apply(c, record)
    assert "failure" in c and "nmse" not in c
    assert alt["nmse"] == 0.4 and alt["calls"] == 100
    assert alt["review"] and alt["training"] == 0.1001
    assert not finer.panel.qualified(alt)
    assert finer.apply(c, {"audit": {"failure": "inactive"}}) == c
    with pytest.raises(ValueError, match="excluded endpoint"):
        finer.apply(alt, record)
