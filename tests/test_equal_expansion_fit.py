"""Check exact work, recovery and the information boundary on a separate fixture."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.curve_families import positive
from scripts.equal_expansion import fit, menus
from scripts.interaction_evidence import transfer


def test_selection_is_training_only_with_full_verification(monkeypatch):
    box = transfer.training(0)
    # The old control is not in the new panel.
    available = menus.portfolio(
        box["slots"], {"status": "unavailable"}, ["sin(X+Y)", "Y*tanh(X-Y)"]
    )

    def fail(*args, **kwargs):
        raise RuntimeError("Forbidden simulation")

    monkeypatch.setattr(positive, "simulate", fail)
    monkeypatch.setattr(transfer, "simulate", fail)
    arms = {
        key: fit.solve(box, positive.RATE, available["wide"], available[key])
        for key in menus.METHODS
    }
    result = fit.compare(arms)
    for row in arms.values():
        assert row["primary_supports"] == 34107
        assert row["pooled_supports"] == row["total_supports"] == 36051
        assert row["pooled"]["training"] <= fit.selected(row)["training"] + 1e-10
        assert row["common"]["training"] + 1e-10 >= fit.selected(row)["training"]
    assert result["20b"]["training"] < 1e-11
    assert result["combined"]["training"] < 1e-11
    assert result["combined_pure"]["training"] < 1e-11
    rows = deepcopy(box["case"]["rows"])
    spec = result["combined"]["model"]
    error, curve = fit.rollout(spec, rows, box["scale"])
    rows[1]["targets"]["y"][1] += 1
    changed, same = fit.rollout(spec, rows, box["scale"])
    np.testing.assert_array_equal(curve, same)
    assert changed > error
    with pytest.raises(ValueError):
        fit.compare({"deterministic": arms["deterministic"]})
    with pytest.raises(ValueError):
        fit.solve(box, positive.RATE, available["wide"], available["20b"][:-1])


def test_ties_and_invalid_inputs():
    assert fit.choose([0.2, 0.2 - 1e-11]) == 0
    assert fit.choose([0.2, 0.199]) == 1
    for bad in ([], [np.nan], [0.1, -1]):
        with pytest.raises(ValueError):
            fit.choose(bad)
