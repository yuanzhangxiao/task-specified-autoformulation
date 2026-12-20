"""Small independent pulse test with generic public clauses and no domain names."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.closed_response import audit, dynamics, estimate, structure
from tests.test_closed_response_dynamics import law

TASK = (
    "Predict p and q. Use observed initial values. "
    "f must affect p through memory. w must affect q."
)


def solution(vary=True):
    g, p, example = law()
    ev = []
    for i in (0, 1, 2, 3, 4, 5):
        e = deepcopy(example)
        e["inputs"]["f"] = (np.asarray(e["inputs"]["f"]) * min(i, 4)).tolist()
        e["inputs"]["w"] = [10.0] * 101
        if i == 5 and vary:
            e["inputs"]["w"][65:] = [11.0] * 36
        ev.append(e)
    model = {
        "graph": g,
        "coefficients": {
            k: float(v) for (k, *_), v in zip(dynamics.names(g), p, strict=True)
        },
    }
    curves = dynamics.simulate(model, ev)
    rows = [
        {k: v for k, v in r.items() if k != "initial"}
        | {"targets": t, "trajectory_id": f"train_{i}"}
        for i, (r, t) in enumerate(zip(ev, curves, strict=True))
    ]
    return rows, model


def test_pathways_checks_and_clock():
    rows, model = solution()
    c = structure.contracts(TASK, rows)
    assert c["status"] == "ready" and len(c["orders"]) == 2
    assert structure.ports(c) == [[[0]], [[1]], [[0, 1]]]
    assert audit.check(c, model)["eligible"]
    broken = deepcopy(model)
    broken["coefficients"]["drive0_1"] = 0.0
    report = audit.check(c, broken)
    assert not report["eligible"] and report["missing"] == [[["w", "q", "path"]]]
    assert (
        structure.contracts(TASK + " w must not affect p.", rows)["status"]
        == "prohibited_edge"
    )
    assert (
        structure.contracts(TASK + " Make a model.", rows)["status"]
        == "unsupported_specification"
    )
    for r in rows:
        r["time"][1] += 0.01
    assert structure.contracts(TASK, rows)["status"] == "unsupported_clock"


def test_unobserved_drive_is_disclosed():
    rows, model = solution(False)
    c = structure.contracts(TASK, rows)
    assert c["unvaried"] == ["w"] and structure.ports(c) == [[[]]]
    model["coefficients"]["drive0_1"] = 0.0
    out = audit.check(c, model)
    assert (
        out["eligible"]
        and out["missing"]
        and out["scientific_assessment"] == "unresolved"
    )


def test_neutral_jacobian_and_absolute_loss():
    _, model = solution()
    g = model["graph"]
    p = model["coefficients"]
    w = dynamics.vector(g, p)
    z = np.eye(dynamics.dimensions(g)) * 1.0e-9

    def f(a):
        return dynamics.rhs(g, a, np.zeros(3), w)

    jac = np.stack([(f(row) - f(-row)) / 2.0e-9 for row in z]).T
    assert np.linalg.eigvals(jac).real.max() == pytest.approx(
        audit.stability(g, p), abs=1.0e-7
    )
    for sign in (1.0, -1.0):
        g["units"][1] = sign * 8.0
        z = np.array([0.0, 0.003, 0.1, -0.2])
        b = np.array([0.5, 2.0, 1.5, 3.0])
        loss, source = audit.lagged_flux(g, p, z, b)
        scaled = (source - loss) * g["driver"]["duration"] / g["units"][0]
        np.testing.assert_allclose(
            scaled,
            -sign * p["opposition"] * z
            - (b - g["loss"]["origin"]) * g["driver"]["duration"] / g["units"][0],
        )
    with pytest.raises(ValueError):
        audit.lagged_flux(g | {"loss": None}, p, 0.0, 0.0)


def test_nomination_and_fit_use_available_input_clocks():
    rows, _ = solution()
    c = structure.contracts(TASK, rows)
    data = estimate.signals(c, rows)
    choices = structure.screen(c, rows)
    assert len(choices) == 16 and choices[0]["loss"] <= choices[-1]["loss"]
    for interact in (False, True):
        g = choices[0]["graph"] | {"ports": [[1]], "interact": interact}
        p = estimate.initial(choices[0], g)
        obj = estimate.Objective(c, rows, g, data)
        with pytest.raises(ValueError):
            estimate.optimize(obj, p[:-1])
        base = estimate.optimize(obj, p, budget=2)
        assert np.isfinite(estimate.quality(c, rows, base, data)["nmse"])
