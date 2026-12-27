"""Scientific endorsement is a separate decision from numerical forecasting."""

from dataclasses import asdict, replace

import pytest

from scripts.effect_verifier import contract, pipeline
from scripts.feedback_paths import fit, integrate
from scripts.hypothesis_selection.policy import Candidate
from scripts.joint_construction.replay import rename
from tests.test_effect_verifier_contract import statement
from tests.test_feedback_paths_fit import oscillator
from tests.test_process_evidence_interpret import B


def scope(**roles):
    return contract.build(B, [statement(*[roles] * 5)], [])


@pytest.fixture(scope="module")
def mechanical():
    rows, m = oscillator()
    data = integrate.Data.prepare(B, rows)
    result = fit.train(B, data, m, 0)
    assert result["loss"] < 1e-7
    return rows, {"option": {"model": asdict(m)}, "result": result}


def test_damping_is_separate_from_mandatory_and_optional_mediation(mechanical):
    rows, r = mechanical
    choices = {"trial": r}
    feedback = {"y1/y1/weakening": "required"}
    clause = "u1/y1/exclusive_relay"
    opt = scope(**{**feedback, clause: "optional"})
    with_opt = pipeline.assess_pool(B, rows, opt, choices)
    report = with_opt["models"]["trial"]
    check = report["obligations"][1]
    assert check["basis"] == "analytic"
    assert check["positive"]["effect"]["sample"]["event_counts"]["negative"] == 3
    assert report["optional"][0]["status"] == "conflict"
    original = pipeline.assess_pool(B, rows, scope(**feedback), choices)
    assert original["selection"] == with_opt["selection"]
    assert original["selection"]["primary"]["supported"]
    other, x = rename(B, rows)
    assert pipeline.assess_pool(other, x, opt, choices) == with_opt
    required = scope(**{**feedback, clause: "required"})
    z = pipeline.assess_pool(B, rows, required, choices)
    assert not z["selection"]["primary"]["supported"]
    assert z["selection"]["primary"]["grade"] == "bypass"
    assert z["selection"]["primary"]["key"] == "trial"
    assert z["selection"]["scientific"] is None


def test_ineligible_and_unbound_fits_cannot_be_published(mechanical):
    rows, trial = mechanical
    c = scope(**{"u1/y1/path": "required"})
    for change in [
        {"issues": ["x"]},
        {"loss": -1},
        {"theta": [float("nan")]},
        {"loss": 0.01},
    ]:
        r = trial | {"result": trial["result"] | change}
        with pytest.raises(ValueError):
            pipeline.assess_pool(B, rows, c, {"trial": r})
    bad = c["checks"][0]
    for change in [
        {"formal": []},
        {"inputs": ["absent"]},
        {"checks": [bad, bad]},
        {"checks": [bad | {"source": "u9"}]},
        {"checks": [bad | {"role": "optional"}]},
    ]:
        with pytest.raises(ValueError):
            pipeline.bind(c | change, B)


def choice(key, loss, status, cost=5):
    r = {
        "kind": "path",
        "role": "required",
        "status": status,
        "veto": False,
        "source": "u1",
        "target": "y1",
    }
    return Candidate(key, loss, (cost,), key, (r,), ())


def test_incomplete_never_displaces_on_a_count_of_conflicts():
    x = choice("x", 0.02, "conflict")
    maybe = choice("maybe", 0.0209, "unresolved")
    worse = choice("supported", 0.023, "consistent")
    pool = [x, maybe, worse]
    z = pipeline.select(pool, True)
    assert z["decision"] == "supported_outside_band"
    assert z["primary"]["key"] == "x"
    assert z["scientific"]["key"] == "supported"
    close = replace(worse, loss=0.0208)
    assert pipeline.select([x, maybe, close], True)["primary"]["key"] == "supported"
    z = pipeline.select([x, maybe, close], False)
    assert z["primary"]["key"] == "x" and not z["primary"]["supported"]
    assert z["supported"] == z["checklist_in_band"] == []
    assert z["scientific"] is None
    for role in ["optional", "forbidden"]:
        with pytest.raises(ValueError):
            pipeline.select(
                [x, replace(maybe, findings=(maybe.findings[0] | {"role": role},))],
                True,
            )


def test_parent_first_cost_then_loss_in_the_single_global_band():
    x = choice("x", 0.0005, "consistent")
    y = choice("y", 0.00058, "consistent", 2)
    p = choice("parent", 0.00066, "consistent", 9)
    assert pipeline.select([p, x, y], True)["primary"]["key"] == "y"
    assert (
        pipeline.select([x, y, replace(p, loss=0.000595)], True)["primary"]["key"]
        == "parent"
    )
    assert pipeline.select([], True)["primary"]["loss"] is None
