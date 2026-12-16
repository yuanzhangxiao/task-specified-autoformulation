"""Training controls for conditional temperature-memory projection."""

import json

import numpy as np
import pytest

from autoformalism.research.memory_profile import NEAR_ZERO, RATE_FLOOR, profile
from autoformalism.research.staged_fit_search import Search
from tests.test_fit_information import _example as hidden


def _control(*, feedback=False, accelerated=False, product=False):
    source = hidden()
    s = source.spec
    s["graph"]["sources"]["y"].append("y")
    p = s["formula"]["parameters"]
    p["pr"] = -50.0
    law = "a*u + z - exp(pr)*(y-1)"
    if feedback:
        p["revisionGain0"] = 0.0
        law += " + revisionGain0*z"
    if product:
        law += " + a*y"
    s["formula"]["equations"]["y"] = law
    for u, row in enumerate(source.train):
        last = 8 + 2 * u if accelerated else 4 + 1.5 * u
        row["targets"]["y"] = [1, 3 + u, last]
    support = {"unused_inputs": [], "fixed": {"z0": 2.0} if feedback else {}}
    e = Search(source.contract, s, source.train, support, 0)
    e.set_resolution(4)
    return e, p


@pytest.mark.parametrize("feedback", [True, False])
def test_interiors_are_reachable_even_from_flat_log_rate(feedback):
    e, p = _control(feedback=feedback)
    free = e.free.copy()
    result = profile(e, p, budget=600)
    assert result["success"] and result["terminal_matches"]
    assert result["objective"] < 1e-12
    assert result["progress"]["best_rate"] == pytest.approx(np.log(2), abs=5e-5)
    assert not result["progress"]["boundary"]
    if feedback:
        assert result["progress"]["outer"] == ["pr", "revisionGain0"]
        assert result["parameters"]["revisionGain0"] == pytest.approx(
            2 * np.log(2) - 1, abs=5e-5
        )
    assert e.substeps == 4 and np.array_equal(free, e.free) and p["pr"] == -50
    json.dumps(result, allow_nan=False)


def test_boundary_is_never_certified_as_an_interior_fit():
    e, p = _control(accelerated=True, feedback=True)
    p["pr"] = -2.0
    result = profile(e, p, budget=300)
    assert result["stop"] == "rate_boundary" and result["progress"]["boundary"]
    assert not result["success"] and not result["terminal_matches"]
    assert RATE_FLOOR <= np.exp(result["terminal"]["pr"]) <= NEAR_ZERO
    assert result["progress"]["terminal_check"]["eligible"]


def test_budget_and_unsupported_forms():
    e, p = _control(feedback=True)
    p["pr"] = -1.0
    result = profile(e, p, budget=2)
    assert result["stop"] == "budget" and result["parameters"] == p
    assert result["calls"] == 2 and not result["success"]
    with pytest.raises(ValueError, match="fixed"):
        profile(e, p | {"z0": 1.0}, budget=50)
    e, p = _control(product=True)
    with pytest.raises(ValueError, match="affine"):
        profile(e, p, budget=50)
