"""Alternative channels and clocks must represent the same observations."""

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts import graph_transfer_check as check
from scripts.automatic_graphs import contract
from scripts.closed_response import structure


@pytest.mark.parametrize("key", check.SYSTEMS)
def test_only_causal_design(key, monkeypatch):
    def forbidden(*args):
        raise AssertionError("No outcomes when building a request")

    monkeypatch.setattr(check.replay, "piecewise", forbidden)
    for i in check.UNUSED:
        e = check.example(key, True, i, answer=False)
        assert set(e) == {"time", "initial", "inputs", "auxiliaries", "covariates"}


@pytest.mark.parametrize("key", check.SYSTEMS)
def test_units_and_dispatch(key):
    a, b = [
        [check.example(key, alt, i, answer=True) for i in check.FIT]
        for alt in (False, True)
    ]
    for alt, data in ((False, a), (True, b)):
        text = check.prose(key, alt)
        if key == "response":
            assert structure.contracts(text, data)["status"] == "ready"
        else:
            assert contract.read(text, data)["family"] == (
                "feedback" if key == "rotating" else "balance"
            )
        for i, r in enumerate(data):
            assert inputs(r) == check.example(key, alt, i, answer=False)
    for r, s in zip(a, b, strict=True):
        np.testing.assert_allclose(np.array(r["time"]) * 2, s["time"])
        for y, z in zip(r["targets"].values(), s["targets"].values(), strict=True):
            np.testing.assert_allclose(np.array(y) * 4, z)


def test_missing_issuer(tmp_path):
    with pytest.raises(FileNotFoundError):
        check.score(tmp_path)
