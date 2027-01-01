"""Counterfactual menus only share a receipt for identical solver inputs."""

from copy import deepcopy

import pytest

from scripts.information_revision import catalogue, initial, stages
from scripts.model_discovery import inputs
from tests.test_model_discovery_inputs import fresh
from tests.test_protected_functions_routes import matched_problem


def test_both_starts_checked_and_receipts_shared_only_on_identity(
    tmp_path, monkeypatch
):
    p, _, _ = matched_problem()
    m = catalogue.build(p)
    n = m["arms"]["unchanged"]
    two = {k: n[k] for k in list(n)[:2]}
    m["arms"]["unchanged"] = two
    m["arms"]["screen"] = {}
    m["arms"]["regenerate"] = {}

    def run(flag):
        return initial.fit_all(p, tmp_path, "pin", m, catalogue.ARMS, verify=flag)

    pin, pools = run(False)
    assert pools["unchanged"]["computed"] == 2
    assert pools["screen"]["computed"] == 0
    monkeypatch.setattr(initial.solver, "evaluate", lambda *_: pytest.fail("refitted"))
    assert run(True) == (pin, pools)
    changed = deepcopy(m)
    changed["arms"]["regenerate"] = two
    with pytest.raises(ValueError, match="digest"):
        initial.fit_all(p, tmp_path, "pin", changed, catalogue.ARMS, verify=False)
    with pytest.raises(ValueError, match="Rejected"):
        initial.fit_all(
            p, tmp_path / "new", "pin", changed, catalogue.ARMS, verify=False
        )


def test_empty_pool_routes_to_explicit_abstention_even_on_replay(tmp_path):
    packet, r, dest = fresh(tmp_path)
    problem = inputs.load(packet, r)
    m = catalogue.build(problem)
    m["arms"]["screen"] = {}

    def flow(verify):
        key, ready = initial.fit_all(
            problem, dest, "fixture", m, ["screen"], verify=verify
        )
        b, sealed = stages.advance(
            problem, dest / "case", ready["screen"], key, verify=verify
        )
        assert b.point is None and not b.keep and not b.attempts
        return sealed

    assert flow(False) == flow(True)
