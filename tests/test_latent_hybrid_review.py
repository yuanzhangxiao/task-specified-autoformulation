"""Separate labels, graph checks and verified predictions."""

import json
from dataclasses import make_dataclass
from types import SimpleNamespace

import casadi as ca
import numpy as np
import pytest

from autoformalism.staged_topology import content_hash
from scripts.latent_hybrid import (
    audit,
    chain,
    conditional,
    explain,
    probe,
    replay,
    report,
    traces,
)
from tests.test_latent_hybrid_prompts import packet


def test_individual_repairs_are_diagnostic_only_and_escape_text():
    spec = packet()["schema"]
    props = spec["properties"]["states"]["items"]["properties"]
    u, y = (props[q]["enum"][0] for q in ("driver", "target"))
    a = {
        "driver": u,
        "target": y,
        "effect": "raises",
        "basis": "hypothesis",
        "name": "filling\u202fmemory",
        "prediction": "</script> <input> & harmless text",
    }
    entry = {
        "status": "responded",
        "finish": "stop",
        "content": json.dumps({"states": [a]}),
    }
    formal = {"mechanisms": [{"kind": "path", "source": u, "target": y}]}
    review = audit.assess(entry, spec, formal)
    assert review["status"] == "unsafe_text"
    assert review["strict"]["states"] == []
    assert review["spaces"]["states"][0]["name"] == "filling memory"
    entry["content"] = json.dumps({"states": [a, a | {"target": "undeclared"}]})
    reviewed = audit.assess(entry, spec, formal)
    assert not reviewed["spaces"]["valid"]
    assert reviewed["separate"]["count"] == 1
    code = report.safe_json(reviewed)
    assert "<" not in code and ">" not in code and "&" not in code
    assert json.loads(code) == reviewed
    with pytest.raises(ValueError):
        report.safe_json({"invalid": np.nan})


def test_aggregate_does_not_count_missing_candidates_as_near_or_as_zero():
    valid = {"nmse": 0.001, "per_target": {"x": 0.0005, "y": 0.0015}}
    base = {"nmse": 0.00107, "per_target": {"x": 0.0009, "y": 0.00124}}
    named = {
        "arms": {"a": "new", "b": "prior"},
        "metrics": {"new": valid, "prior": base},
    }
    missing = named | {"arms": {"a": None, "b": "prior"}}
    failed = named | {"metrics": {"prior": base, "new": {"nmse": None}}}
    comp = report.contrast([{"val": q} for q in (named, missing, failed)], "a", "b")
    assert (comp["eligible"], comp["expected"], comp["within"]) == (1, 3, 1)
    assert comp["nmse"] == 0.001
    assert comp["better_outputs"] == comp["worse_outputs"] == 1
    assert report.contrast([{"val": failed}], "a", "b")["nmse"] is None


def test_active_requires_correct_hidden_node_and_links():
    row = {"driver": "u", "target": "h", "state": "@s", "sign": -1}
    proposal = {"offer": {"link": ["u", "h", -1]}, "state": "s"}
    result = {
        "rule": {"parts": 4},
        "record": {"equations": {"symbols": {"s": "@s"}}},
        "roles": [row],
    }
    assert chain.included(proposal, result)
    assert not chain.included(None, result)
    for change in [
        {"driver": "v"},
        {"target": "u"},
        {"state": "@other"},
        {"sign": 1},
        {"sign": 0},
    ]:
        assert not chain.included(proposal, result | {"roles": [row | change]})


def test_failed_issuance_is_recorded_and_never_clipped(monkeypatch):
    received = []

    def simulated(_model, event):
        received.append(event)
        return {"t": [2, -1]}, {}

    monkeypatch.setattr(replay.graph, "predict", simulated)
    e = {"initial": {"t": 2}, "time": [0, 1]}
    rule = {"model": {"domains": {"t": "nonnegative"}}}
    assert replay.predict(None, [e]) == []
    assert replay.predict(rule, [e]) == [
        {"design": content_hash(e), "failed": "output_domain_violation"}
    ]
    assert received == [e]
    # A revision that failed numerical checks preserves its refusal.
    prior = {"predicted": {"t": [2, 2]}, "fallback": False}
    assert chain.issue({"rule": None, "reason": "initial refusal"}, [e], [prior]) == [
        prior | {"fallback": True, "failure": "initial refusal"}
    ]


def test_physical_coordinate_change_and_uncertain_gain():
    x, u, p, e = [ca.SX.sym(k, n) for k, n in zip("xupe", [2, 1, 1, 1], strict=True)]
    y = 2 * x[0] + 5

    def law(rhs, receiver):
        f = ca.Function(
            "affine", [x, u, p, e], [ca.vertcat(0, rhs), ca.vertcat(y, receiver), x]
        )
        return SimpleNamespace(
            levels=["y", "m", "r"],
            targets=["y", "r"],
            core=f,
            point=[1],
            ports=[0],
            schedules=[SimpleNamespace(dt=np.ones(2), start=[2, 1])],
        )

    # m' = .5(y-5) - 2m, z = 4m+5 and time = 3 * internal time.
    rhs = 0.5 * (y - 5) - 2 * x[1]
    rows = [{"time": [0, 3, 6], "initial": {"y": 9}}]

    def describe(rhs, r):
        return explain.transfer(law(rhs, r), rows, "y", "m", "r")

    one = describe(rhs, 7 - 3 * x[1])
    assert one["time_constant"] == pytest.approx(1.5)
    assert one["direct_slope"] == pytest.approx(-0.75)
    assert one["start_discrepancy"] == 0
    assert (one["origin"], one["scale"]) == (5, 4)
    assert describe(rhs, x[1] ** 2)["direct_slope"] is None
    system = law(rhs, 7 - 3 * x[1] + 0.375 * y)
    system.schedules[0].signals = [[0]]
    response = conditional.coefficients(system, one)
    assert response["limit"] == -0.375 and response["immediate"] == 0.375
    assert response["reversal"] == pytest.approx(one["time_constant"] * np.log(2))
    assert conditional.coefficients(law(rhs, x[0] ** 2 + x[1]), one) is None
    assert conditional.coefficients(system, one | {"receiver": "rate"}) is None
    with pytest.raises(ValueError, match="gain"):
        conditional.coefficients(system, one | {"direct_slope": 1.0})
    assert describe(rhs + y * y, x[1]) is None
    assert describe(-rhs, x[1]) is None

    # x[0]=6 gives physical y=17 and instantaneous m=(17-5)/4=3.
    proxy = make_dataclass("Proxy", ["core", "levels", "targets"])
    fixture = law(rhs, 7 - 3 * x[1])
    fitted = proxy(fixture.core, fixture.levels, fixture.targets)

    def values(kind):
        f = probe.intervene(fitted, one, kind).core
        rates, output, _ = f([6, 1], 0, 0, 0)
        return float(rates[1]), float(output[1])

    assert values("instant") == pytest.approx((0, -2))
    assert values("hold") == pytest.approx((0, 4))
    assert float(fitted.core([6, 1], 0, 0, 0)[0][1]) == 4
    with pytest.raises(ValueError, match="Unregistered"):
        values("adjust")


def test_subset_coverage_rewards_complementary_replies_and_marks_conflicting_signs():
    from scripts.latent_hybrid import coverage

    def entry(driver, target, effect):
        return {"driver": driver, "target": target, "effect": effect}

    def doc(states):
        return {
            "match": {"wanted": [["u", "x", 0], ["b", "y", -1]]},
            "states": states,
            "extra_required": False,
        }

    a = doc([entry("u", "x", "raises")])
    b = doc([entry("b", "y", "lowers")])
    c = doc([entry("b", "y", "raises")])
    empty = doc([])
    assert coverage.profile([a, b])["strict_roles"]
    assert coverage.profile([a, b, c])["direction"]
    assert not coverage.profile([a, b, c])["uncontested"]
    assert not coverage.profile([a, b | {"extra_required": True}])["strict_roles"]
    replies = [
        {
            "model": "m",
            "mode": "guided",
            "document": "p",
            "seed": 100 + i,
            "strict": r,
            "spaces": r,
            "separate": r,
        }
        for i, r in enumerate([a, b, c, empty, empty])
    ]
    measured = [r | {"seconds": 1} for r in replies]
    both = measured + [r | {"model": "n", "seconds": 2} for r in measured]
    result = coverage.paired(both)["strict"]["p"]
    assert result["m"]["direction"] == pytest.approx(0.1)
    assert result["one_each"]["choices"] == 25
    assert result["one_each"]["direction"] == pytest.approx(2 / 25)
    assert result["one_each"]["time"] == 3
    assert result["all"]["direction"] == 1 and result["all"]["uncontested"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        coverage.paired(both[:-1])
    info = coverage.summarize(replies)["m/guided/strict"]["p"]
    assert info["1"]["endpoints"] == 0
    assert info["2"]["direction"] == pytest.approx(1 / 10)
    assert info["5"]["direction"] == 1
    assert info["5"]["strict_roles"] == 0
    with pytest.raises(ValueError):
        coverage.summarize(replies[:-1])
    with pytest.raises(ValueError):
        coverage.summarize([*replies, replies[0]])


def test_latent_plot_checks_resets_and_unchanged_rollout():
    event = SimpleNamespace(signals=[0, 1], start=[1])
    field = SimpleNamespace(levels=["m"], schedules=[event, event])
    fine = SimpleNamespace(levels=np.array([[1], [3], [1], [4]]))
    conversion = {"hidden": "m", "scale": 2.0, "origin": -1.0}
    assert traces.physical(field, fine, conversion).tolist() == [1, 5, 1, 7]
    fine.levels[2] = 3
    with pytest.raises(ValueError, match="alignment"):
        traces.physical(field, fine, conversion)
    case = {
        "names": {"r": "X"},
        "scales": {"X": 2},
        "train": {"arms": {"frozen": "a"}},
        "probe": {"changes": {"m": {"hold": {"per_target": {"r": 1.0}}}}},
    }
    curves = {
        "truth": [{"X": [0, 2]}],
        "predictions": {"a": [{"X": [0, 1]}]},
    }
    data = {
        "model": [{"r": [0, 1]}],
        "series": {
            "m": {"filtered": [[1, 2]], "alternatives": {"hold": [{"r": [0, 4]}]}}
        },
    }
    assert traces.checked(data, case, curves)["m"]["alternatives"]["hold"] == [
        {"X": [0, 4]}
    ]
    curves["truth"][0]["X"] = [0, 3]
    with pytest.raises(ValueError, match="score"):
        traces.checked(data, case, curves)
    curves["predictions"]["a"][0]["X"] = [0, 2]
    with pytest.raises(ValueError, match="replay"):
        traces.checked(data, case, curves)
