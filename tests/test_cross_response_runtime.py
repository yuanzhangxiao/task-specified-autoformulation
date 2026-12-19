"""Check time-scale and unit changes, negative outputs and mixed domain guards."""

import numpy as np
import pytest

from autoformalism.research import integrated_forecast
from autoformalism.staged_topology import content_hash
from scripts import orion_signed
from scripts.cross_response import controls, runtime


def _seal(m):
    m.pop("artifact_sha256")
    m["artifact_sha256"] = content_hash(m)
    return m


def signed_fixture():
    parent, rows, held = controls.fixture(0.0)
    parent["domain_policy"] = orion_signed.engine.POLICY
    parent["contract"]["target_domains"]["displacement"] = "unspecified"
    for r in [*rows, *held]:
        r["targets"]["displacement"] = (
            np.array(r["targets"]["displacement"]) - 10.0
        ).tolist()
    return _seal(parent), rows, held


def test_sign_only_unrestricted_when_declared_and_pinned():
    m, rows, _ = signed_fixture()
    x = integrated_forecast.inputs(rows[1])
    y = runtime.predict(m, [x])
    assert min(y[0]["displacement"]) < 0 < max(y[0]["displacement"])
    with pytest.raises(ValueError):
        runtime.predict(m, [dict(x, initial=dict(x["initial"], indicator=-2.0))])
    with pytest.raises(ValueError):
        runtime.predict(m, [rows[0]])
    m.pop("domain_policy")
    with pytest.raises(ValueError, match="domain policy"):
        runtime.predict(_seal(m), [x])
    m["domain_policy"] = "invalid"
    with pytest.raises(ValueError, match="domain policy"):
        runtime.predict(_seal(m), [x])


@pytest.mark.parametrize("unit", [1e-8, 1.0, 1e8])
@pytest.mark.parametrize("direction", [1, -1])
def test_distinguish_roundoff_from_small_but_resolved_effect(unit, direction):
    pair = {
        "target": "q",
        "informative": True,
        "predicted": direction * unit * 1e-15,
        "observed": direction * unit,
        "peak_time": 3.0,
        "on": "x",
        "off": "z",
        "sign_ok": True,
        "direction": "correct",
    }
    data = {
        key: {"time": np.array([0.0, 3.0]), "predicted": {"q": [0.0, unit]}}
        for key in ["x", "z"]
    }
    data["x"]["predicted"]["q"][1] += pair["predicted"]
    q = runtime.direction(pair, data, unit)
    assert q["direction"] == "numerical_zero" and not q["sign_ok"] and pair["sign_ok"]
    assert q["predicted"] == pair["predicted"]
    pair["predicted"] = unit * 1e-9 * direction
    data["x"]["predicted"]["q"][1] = unit + pair["predicted"]
    assert runtime.direction(pair, data, unit) == pair


def test_supplied_signed_parent_is_repaired_and_protected(tmp_path):
    from scripts.cross_response import audit, measure, policy, strict, structure

    model, rows, _ = signed_fixture()
    reference, curves = audit.baseline(model, rows)
    pair = measure.priorities(reference)[0]
    reference["curves"] = list(curves.values())
    allowed = structure.isolated(model, rows, pair["target"])
    private = strict.refit(model, rows, reference, pair, allowed, 0)
    assert private["record"] is not None
    assert private["record"]["audit"]["eligible"]
    assert private["record"]["exact"]["passed"]
    trial = policy.experiment(tmp_path, "signed", model, rows)
    selected = policy.candidate(trial)
    assert selected["audit"]["eligible"]
    assert selected["model"]["domain_policy"] == model["domain_policy"]
    assert (
        min(
            runtime.predict(selected["model"], [integrated_forecast.inputs(rows[0])])[
                0
            ]["displacement"]
        )
        < 0
    )


def test_serial_lag_nomination_is_independent_of_floating_point_cancellation():
    from scripts.cross_response import audit, stress

    evidence = [
        audit.finding(*stress.fixture("two", 3.1, rescale)[:2])
        for rescale in (False, True)
    ]
    for x in evidence:
        assert x["primary"] and x["primary"]["direction"] in ("zero", "numerical_zero")
    a, b = [x["primary"] for x in evidence]
    assert b["observed"] == pytest.approx(a["observed"] * 25)
