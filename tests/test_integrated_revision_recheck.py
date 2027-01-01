"""Finer review must independently replay the fitted point, not the start."""

from dataclasses import replace

import pytest

from scripts.information_revision import admission, recheck, resolution, trial
from scripts.information_revision.archive import Parent
from scripts.information_revision.intervals import Intervals
from tests.test_integrated_revision_resolution import fixture


def test_finer_checkpoint_is_the_vector_assessed():
    problem, final = fixture()
    seed = replace(final, theta=[0.10, 0.06, 2.0])
    ev = Intervals(problem.data)
    previous = resolution.at(problem.data, seed, 1)
    parent = {
        "slot": "original",
        "result": previous,
        "review": resolution.review(problem, seed, previous),
        "model": seed.model,
        "addition": None,
    }
    first = resolution.at(problem.data, final, 1)
    assert first["issues"] == ["mesh discrepancy"]
    b = Parent(problem, {}, [], parent, [])
    fit = {"work": {"calls": 1, "cap": 108, "audits": 1}, "audits": [first]}
    (unresolved,) = admission.endpoints(b, ev, seed, fit, 0, fine=False)
    assert unresolved["reasons"] == ["unqualified_fit"]
    (point,) = admission.endpoints(b, ev, seed, fit, 0, fine=True)
    assert point["review"]["grade"] == "supported"
    assert point["result"]["factor"] == 4
    assert point["result"]["theta"] == final.theta
    assert {v["factor"] for v in point["guards"]} == {1, 4}
    with pytest.raises(ValueError, match="Changed"):
        resolution.review(problem, seed, point["result"])


def test_the_only_delta_is_the_vector_binding():
    code = trial.sources()
    old = code | {"active": code["active"] | {"admission": recheck.replaced()}}
    assert (
        recheck.replaced()
        == "313f1c496e054071c4f8ccab0f03d35aef6b46be987919e7c1599d43742153ae"
    )
    assert recheck.verify_code(old)["active"] == code["active"]
    with pytest.raises(ValueError, match="Different original"):
        recheck.verify_code(code)
