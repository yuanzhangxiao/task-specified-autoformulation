"""Test a real domain failure on a novel schedule with no hidden targets."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths.integrate import inputs
from scripts.function_revision import deploy as old
from scripts.graph_release.locks import plain
from scripts.independent_verifier.training import Training
from scripts.joint_fitting import recovery
from scripts.robust_transfer import backup, deploy, invariant, models
from tests.test_protected_functions_routes import matched_problem
from tests.test_robust_transfer_models import observed, one


def fixture():
    p = one()
    t = p.data
    task = t.brief.task
    ch = list(task.channels)
    ch[0] = ch[0].model_copy(update={"domain": "nonnegative"})
    b = replace(t.brief, task=task.model_copy(update={"channels": tuple(ch)}))
    t = Training.prepare(b, t.rows)
    p = replace(p, data=t)
    options = []
    for intercept in (None, 0.2):
        raw = plain(observed())
        pars = [0.1, 0.1]
        if intercept:
            raw["flows"].append(
                {"effects": ["+y1"], "factors": [], "free": True, "shape": "level"}
            )
            pars.append(intercept)
        f = models.build(b, raw, None)
        result = recovery.assess(b, t.data, f, np.array(pars))
        assert not result["issues"]
        options.append(
            {
                "model": raw,
                "addition": None,
                "result": result,
                "review": models.review(p, raw, None, result),
            }
        )
    q = inputs(t.rows[1])
    bad = q | {"inputs": {"drive": [-1.0] * len(q["time"])}}
    return p, *options, q, bad


def test_qualified_alternative_keeps_domain_and_loses_support_on_failure_only():
    p, point, other, q, bad = fixture()
    route = backup.package(p, point, {}, "backup", [point, other], {})
    assert route["supported"]
    valid, history = deploy.answer(p.data, route, q)
    assert valid["supported"] and not history and valid["selected"] == valid["served"]
    sub, history = deploy.answer(p.data, route, bad)
    assert not sub["supported"] and sub["curve"]["fallback"]
    assert sub["served"] == backup.name(other)
    assert len(history) == 1 and "domain y1" in sub["issues"]
    assert sub["curve"]["targets"]["position"][-1] > 0
    stable, trace = deploy.answer(p.data, route | {"alternatives": []}, bad)
    assert stable["served"] == "persistence"
    assert trace == history and stable["curve"]["targets"]["position"] == [0] * 4


def test_numerical_route_is_identified_and_singletons_cannot_see_outcomes():
    p, point, _, q, bad = fixture()
    num = invariant.train(p.data)
    assert num["status"] == "available"
    route = backup.package(p, point, {}, "invariant", [], num)
    questions = {
        "packet": "demo",
        "batch": [{"slot": "A", "schedule": q}, {"slot": "B", "schedule": bad}],
    }
    a, h = deploy.batch(p.data, "demo", route, questions)
    assert (a, h) == deploy.batch(p.data, "demo", route, questions, True)
    assert h["B"] and a["B"]["forecast"]["served"].startswith("invariant-")
    assert not a["B"]["forecast"]["supported"]
    assert a["B"]["forecast"]["curve"]["fallback"]
    only = questions | {"batch": questions["batch"][1:]}
    assert deploy.batch(p.data, "demo", route, only)[0]["B"] == a["B"]
    with pytest.raises(ValueError):
        deploy.answer(p.data, route, bad | {"targets": {}})


def test_unmodified_primary_has_exact_original_prediction():
    p, _, parent = matched_problem()
    q = inputs(p.data.rows[0])
    route = backup.package(p, parent, {}, "backup", [parent], {})
    out, log = deploy.answer(p.data, route, q)
    assert not log and old.answer(p.data, route, q) == out
