"""Synthetic counterfactuals for the bounded same-equation refit."""

import json

import numpy as np
import pytest
from scipy.signal import lsim

from scripts.feedback_paths import fit, graph
from scripts.feedback_paths.integrate import Data, Field
from scripts.feedback_paths.public import Brief
from scripts.joint_fitting import detailed, recover, train, verify
from scripts.joint_fitting.objective import Objective
from scripts.joint_fitting.recovery import LIMIT, _retract, assess
from tests.test_feedback_paths_campaign import brief
from tests.test_feedback_paths_fit import oscillator
from tests.test_feedback_paths_integrate import fixture
from tests.test_rivals_grammar import problem
from tests.test_rivals_routes import data as readings


def check_costs(old, new, info):
    assert new["work"] == {k: old["work"][k] + v for k, v in info["added"].items()}
    for route in ("continue", "restart"):
        stages = info[route]["stages"]
        assert sum(t["calls"] for t in stages.values()) <= LIMIT
        assert len(info[route]["candidates"]) <= 2
    assert info["added"]["audits"] <= 10
    assert json.loads(json.dumps([new, info], allow_nan=False)) == [new, info]


def test_retain_an_excellent_start_and_check_every_score():
    rows, model = oscillator()
    b = brief()
    d = Data.prepare(b, rows)
    primary = fit.train(b, d, model, 0)
    after, audit = detailed(b, d, model, 0, primary)
    check_costs(primary, after, audit)
    assert train(b, d, model, 0) == after
    assert after["loss"] <= primary["loss"]
    assert after.keys() == primary.keys()
    assert after["loss"] < 1e-8
    assert verify(b, d, Field.build(b, model), after) == 2
    with pytest.raises(ValueError, match="reproduce"):
        recover(b, d, model, 0, primary | {"loss": 1})
    with pytest.raises(ValueError, match="bounds"):
        recover(b, d, model, 0, primary | {"theta": [1e3] * len(primary["theta"])})
    with pytest.raises(ValueError, match="start"):
        recover(b, d, model, False, primary)


@pytest.mark.parametrize("absent", [True, False])
def test_can_rescue_a_missing_or_poor_checkpoint_without_a_graph_change(absent):
    rows, model = oscillator()
    b = brief()
    d = Data.prepare(b, rows)
    field = Field.build(b, model)
    work = {"local": 2, "rollout": 4, "unstable": 0, "audits": 0 if absent else 2}
    if absent:
        baseline = {"work": work, "issues": ["no stable domain-respecting trial"]}
    else:
        point = np.array([0.03, 0.13, -0.1, 0.4, 0.2])
        baseline = {"work": work, **assess(b, d, field, point)}
        assert not baseline["issues"] and baseline["loss"] > 0.05
    after, info = detailed(b, d, model, 1, baseline)
    assert info["from"] != "base"
    assert not after["issues"] and after["loss"] < 1e-6
    assert len(after["theta"]) == field.count
    assert info["recheck"] == work["audits"]
    check_costs(baseline, after, info)


@pytest.mark.parametrize("excited", [False, True])
def test_unequal_lengths_and_renamed_signals_do_not_change_the_fit(excited):
    task = problem(
        ["drive"],
        ["first", "second"],
        [
            {"source": "drive", "target": "first", "kind": "delayed_path"},
            {"source": "first", "target": "second", "kind": "path"},
        ],
    )
    signals = [
        c.model_copy(update={"domain": "positive"}) if c.role == "targets" else c
        for c in task.channels
    ]
    b = Brief("", task.model_copy(update={"channels": signals}))
    model = graph.Model(
        ("stock",),
        (
            graph.Flow(("+z1",), "level", ("u1",)),
            graph.Flow(("-z1", "+y1"), "level", ("z1",)),
            graph.Flow(("-y1", "+y2"), "level", ("y1",)),
            graph.Flow(("-y2",), "level", ("y2",)),
        ),
    )
    rows = readings(task)[:3]
    rows[0]["time"] = rows[0]["time"][:21]
    for name in ("inputs", "targets"):
        for s in rows[0][name]:
            rows[0][name][s] = rows[0][name][s][:21]
    for row in rows:
        if not excited:
            row["inputs"]["drive"] = [2.0] * len(row["time"])
        system = (
            [[-0.6, 0.0, 0.0], [0.6, -0.35, 0.0], [0.0, 0.35, -0.5]],
            [[0.2], [0.0], [0.0]],
            np.eye(3),
            np.zeros((3, 1)),
        )
        _, y, _ = lsim(system, row["inputs"]["drive"], row["time"], X0=[0.5, 0.3, 0.1])
        row["targets"] = {"first": y[:, 1].tolist(), "second": y[:, 2].tolist()}
    d = Data.prepare(b, rows)
    base = fit.train(b, d, model, 0)
    rec, info = detailed(b, d, model, 0, base)
    check_costs(base, rec, info)
    assert (not rec["issues"]) == excited
    if not excited:
        assert "contribution of u1" in rec["issues"]
    assert rec["loss"] == pytest.approx(np.mean(rec["per_event"]))
    assert rec["loss"] == pytest.approx(np.mean(rec["per_target"]))
    rename = {"first": "zzz", "second": "aaa", "drive": "input2"}
    names = [c.model_copy(update={"name": rename[c.name]}) for c in signals]
    rules = [
        m.model_copy(update={"source": rename[m.source], "target": rename[m.target]})
        for m in task.mechanisms
    ]
    other = Brief(
        "unrelated", task.model_copy(update={"channels": names, "mechanisms": rules})
    )
    for j, r in enumerate(rows):
        for key in ("inputs", "targets"):
            r[key] = {rename[k]: v for k, v in r[key].items()}
        r["trajectory_id"] = f"train_{j + 91:03}"
    assert train(other, Data.prepare(other, rows), model, 0) == rec


def test_sign_violation_prompts_bounded_probes_without_clipping():
    f, d, p = fixture()

    def cross(x):
        v = np.zeros((3, d.reference.size))
        v[0] = x[0]
        v[1] = -2 * x[0]
        return v, np.zeros((*v.shape, x.size))

    run = Objective(f, d, cross, 1)
    p[0] = 1.0
    run.evaluate(p)
    assert not run.history[0].feasible
    repair = _retract(run, None)
    assert repair.calls == 4 and any(v.feasible for v in repair.history)
    assert all(v.theta[0] <= 0.6 for v in repair.history if v.feasible)
