"""The adaptive check is computationally distinct and cannot change predictions."""

from dataclasses import asdict, replace
from math import tanh

import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.function_revision import field
from scripts.graph_completion import validate
from scripts.separate_review import check_curve
from tests.test_feedback_paths_campaign import brief
from tests.test_function_revision_field import term
from tests.test_function_revision_geometry import profile
from tests.test_separate_protection_admission import known


def test_composite_reconstruction_with_a_latent_start_and_safe_grammar():
    f, _, p = profile()
    model = asdict(replace(f.model, hidden=("signed",)))
    v = np.r_[p, -0.1, 0.3]
    extra = term()
    x = np.array([0.75, 0.13])
    u = np.array([0.93, 0.27])
    names = {"y1": "beam", "u1": "act", "u2": "fill"}
    point = {"model": model, "result": {"theta": v.tolist()}, "addition": extra}
    labels, drives, hidden, fun = check_curve.system(names, point)
    assert labels == ["beam"] and drives == ["act", "fill"] and hidden == [-0.1]
    base = field.build(brief(), model, None)
    original = np.asarray(base.rhs(x, u, v[:-1])).ravel()
    state = x + np.array([0.0, hidden[0]])
    delta = tanh(1.5 * tanh(u[0] - 0.25) - 0.75 * tanh(state[1] / 0.5)) ** 2
    np.testing.assert_allclose(
        fun(state, u), original + np.array([0.3 * delta / 0.8, 0]), atol=1e-12
    )
    with pytest.raises(ValueError):
        check_curve.system(names, point | {"addition": extra | {"scale": 0}})
    bad = extra | {"term": extra["term"] | {"operation": "unknown(T)"}}
    with pytest.raises(ValueError):
        check_curve.system(names, point | {"addition": bad})


def test_checked_replay_and_detected_change(tmp_path):
    problem, route, _ = known()
    t = problem.data
    schedule = integrate.inputs(t.rows[0])
    point = route["selected"]
    unit = validate.units(t.rows)
    env = t.brief.keys, unit, dict.fromkeys(schedule["initial"], 1)
    labels, value = check_curve.reference(*env[:2], route["primary"], point, schedule)
    assert labels == "ordinary"
    curve = {k: v.tolist() for k, v in value.items()}
    claim = {
        "selected": route["primary"],
        "served": route["primary"],
        "curve": {"targets": curve},
    }
    args = tmp_path, "v", env, route, claim, schedule
    row = check_curve.check(*args)
    assert check_curve.check(*args, verify=True) == row
    assert row["max_sd"] == 0
    with pytest.raises(ValueError):
        check_curve.served(route, claim | {"served": "other"})
    curve[next(iter(curve))][-1] += 1
    with pytest.raises(ValueError):
        check_curve.check(*args, verify=True)
    assert check_curve.check(*args)["max_sd"] == pytest.approx(1)
    _, val = check_curve.reference(*env[:2], "persistence", None, schedule)
    assert set(val) == schedule["initial"].keys()
    assert all(len(set(x)) == 1 for x in val.values())
