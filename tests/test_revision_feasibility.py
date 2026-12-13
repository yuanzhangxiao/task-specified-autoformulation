"""Regression checks for fitting the same protected hypotheses under extra guards."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research.revision_feasibility import POLICIES, Projected, removals
from autoformalism.research.revision_rate_coordinates import coupling, identify
from autoformalism.research.revision_search import ResponseObjective
from autoformalism.research.staged_fit_search import Search
from autoformalism.staged_topology import content_hash
from scripts.assess_revision_feasibility import _verify, select
from tests.test_revision_search import _case


def _example():
    e, item = _case()
    spec = e.spec
    spec["graph"]["sources"]["y"] = ["u", "y"]
    spec["revision"]["equation"] = "y"
    spec["formula"]["equations"]["y"] = "exp(r)/3*(0-y) + gain*u"
    spec["formula"]["parameters"]["r"] = 0.0
    contract = e.contract | {"directions": [{"kind": "causal_response", "source": "u"}]}
    engine = Search(contract, spec, e.train, {"fixed": {}, "unused_inputs": []}, 100)
    return ResponseObjective(engine, item)


def test_rate_transform_round_trip_and_sensitivity():
    obj = _example()
    rate = identify(obj)
    x = obj.engine.start
    assert rate.maximum == 2
    assert rate.value(x) == pytest.approx(1 / 3)
    np.testing.assert_allclose(x, rate.decode(rate.encode(x)))
    y = rate.change(x, 2)
    assert y[rate.gains[0]] == pytest.approx(18)
    np.testing.assert_allclose(
        rate.encode(y)[list(rate.gains)], rate.encode(x)[list(rate.gains)]
    )
    stats = coupling(obj, rate, x)
    assert len(stats["columns"]) == 2
    assert all(-1 <= r["cosine"] <= 1 for r in stats["columns"])


@pytest.mark.parametrize(
    "expression",
    [
        "exp(r)/3*(y-y)+gain*u",
        "exp(r)/3*(0-y)+gain*y",
        "exp(r)/3*(gain-y)+gain*u",
        "r*(1-y)+gain*u",
    ],
)
def test_unrecognized_rate_is_not_bounded(expression):
    obj = _example()
    obj.engine.formula["equations"]["y"] = expression
    with pytest.raises(ValueError):
        identify(obj)


def test_counterfactual_and_training_membership():
    obj = _example()
    (zero,) = removals(obj)
    assert not any(zero.inputs["u"])
    assert any(obj.engine.rows[1].inputs["u"])
    model = Projected(obj)
    assert len(model.records) == 3
    assert model.floor[-1] == pytest.approx(model.floor[0] - 1)
    x = obj.engine.start.copy()
    r, valid = model.residual(x)
    assert valid and len(r) == obj.size
    assert obj.engine.start[0] != x[0]
    obj.engine.contract["directions"] = []
    with pytest.raises(ValueError, match="one intervention"):
        removals(obj)


@pytest.mark.parametrize("policy", POLICIES)
def test_budgets_and_physical_replay(policy):
    obj = _example()
    model = Projected(obj)
    initial = obj.engine.start.copy()
    assert model.solve(initial, policy, 1)["stop"] == "budget"
    result = model.solve(initial, policy, 100)
    assert 1 <= result["calls"] <= 100 and result["failures"] == 0
    assert obj.engine.replay(result) is not None
    if policy in ("resolved", "ratio"):
        assert model.rate.value(obj.engine.vector(result["parameters"])) <= 2 + 1e-9
    assert np.array_equal(initial, obj.engine.start)


def test_reject_changed_receipt_or_unconfirmed_better_fit(tmp_path):
    key = "t"
    receipt = sealed_write(
        tmp_path / "runs" / "t.json",
        {
            "upstream": content_hash(["plan", key]),
            "result": {"ok": True},
        },
    )
    m = {"plan": "plan", "runs": {key: receipt["artifact_sha256"]}}
    assert _verify(tmp_path, m, key) == {"ok": True}
    with pytest.raises(ValueError):
        _verify(tmp_path, m | {"plan": "other"}, key)
    arms = {"one": {"loss": 1}, "two": {"loss": 0.1}}
    reviews = {k: {"both_responses_stable": False} for k in arms}
    assert select(arms, reviews) == "prior"
    reviews["one"]["both_responses_stable"] = True
    assert select(arms, reviews) == "one"


def test_opposite_timescale_only_for_disagreement():
    from scripts.retry_revision_rates import actions

    case = {
        "attempts": [
            {"training_nmse": 0.01, "terminal_matches": True},
            {"training_nmse": 0.02, "terminal_matches": False},
        ]
    }
    reviews = {"branches": [{"loss": 0.03}, {"loss": 0.04}]}
    assert actions(case, reviews) == [["keep"], ["continue", "restart"]]
    case["attempts"][0]["terminal_matches"] = False
    with pytest.raises(ValueError, match="Stronger branch"):
        actions(case, reviews)
    case["attempts"][1]["training_nmse"] = 0.0102
    assert actions(case, reviews) == [["continue"], ["continue"]]


def test_surrogate_columns_match_continuous_step():
    from scripts.retry_revision_rates import response_columns

    t = np.arange(8.0)
    rate = 0.25
    basis = response_columns(t, np.ones_like(t), rate, rate)
    np.testing.assert_allclose(basis[:, 0], (1 - np.exp(-rate * t)) / rate, atol=1e-12)
    np.testing.assert_allclose(
        basis[:, 1], (1 - (1 + rate * t) * np.exp(-rate * t)) / rate, atol=1e-12
    )
    with pytest.raises(ValueError, match="uniform"):
        response_columns(t**2, np.ones_like(t), rate, rate)


def test_local_support_and_constant_ratio_probe():
    from scripts.report_revision_feasibility import rate_probe, screen

    obj = _example()
    params = obj.engine.formula["parameters"].copy()
    report = screen(obj, params)
    assert report["terms"]["gain"] == {"event": "train_1", "fraction": 1.0}
    trials = rate_probe(obj, params)
    assert len(trials) == 8 and all(np.isfinite(t["loss"]) for t in trials)
    assert trials[1]["rate"] == pytest.approx(1 / 3)
    assert params == obj.engine.formula["parameters"]


def test_audit_cannot_replace_a_stable_fit_or_accept_a_failed_retry():
    from scripts.report_revision_feasibility import endpoint

    first = {
        "reviews": {"resolved": {"both_responses_stable": True}},
        "arms": {"resolved": {"loss": 0.9}, "prior": {"loss": 1.0}},
    }
    assert endpoint(first, None)[0] == "resolved"
    with pytest.raises(ValueError, match="membership"):
        endpoint(first, first)
    first["reviews"]["resolved"]["both_responses_stable"] = False
    with pytest.raises(ValueError, match="Unconfirmed"):
        endpoint(first, first | {"selected": "resolved"})
