"""A challenge is re-evaluated after fitting and after removing the new gain."""

from dataclasses import replace

import pytest

from scripts.information_revision import admission, ranking, recovery
from scripts.information_revision.archive import Parent
from scripts.information_revision.evidence import Evidence
from scripts.robust_transfer.surgery import Seed
from tests.test_protected_functions_routes import matched_problem


def test_response_admission_loss_and_forged_point():
    p, _, parent = matched_problem()
    ev = Evidence(p.data)
    s = Seed(**ranking.choose(p, ev, parent)["seeds"][0])
    b = Parent(p, {}, [parent], parent, [])
    fit = recovery.run(ev, parent, b.keep, s, 2)
    points = admission.endpoints(b, ev, s, fit, "test", fine=True)
    assert points and all(v["admissible"] for v in points)
    v = points[0]
    assert v["response"]["energy_recovered"] > 0.999
    assert v["ablation"][0]["passed"]
    assert v["ablation"][0]["loss_change"] > 0.1
    assert all(not a["lost"] for a in v["guards"])
    changed = fit["audits"][0] | {"loss": 1.0}
    with pytest.raises(ValueError):
        admission.endpoints(
            b, ev, s, fit | {"audits": [changed, *fit["audits"][1:]]}, "test", fine=True
        )
    # An inconsistent stored limit cannot be bought off by contrast improvement.
    strict = parent | {"result": parent["result"] | {"loss": 0.0}}
    b = replace(b, point=strict)
    after = admission.endpoints(b, ev, s, fit, "test", fine=False)
    assert all("insufficient_link_gain" in row["reasons"] for row in after)


def test_unreliable_ablation_never_earns_response_credit(monkeypatch):
    p, _, parent = matched_problem()
    ev = Evidence(p.data)
    s = Seed(**ranking.choose(p, ev, parent)["seeds"][0])
    fit = recovery.run(ev, parent, [], s, 2)
    monkeypatch.setattr(
        admission.resolution, "simulate", lambda *_: {"issues": ["mesh discrepancy"]}
    )
    test = admission.contribution(p.data, s, fit["audits"][0])[0]
    assert test["loss_change"] is None and not test["passed"]
