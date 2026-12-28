"""Exercise the public sensor decision independently of names, units and ordering."""

import numpy as np
import pytest

from scripts.physical_evidence import example, protocol


def _decision(multiplier, offset, permute):
    raw = example.inputs()
    values = 0.3 * np.sin(np.arange(24))
    ix, pilot = np.arange(24), np.arange(12)
    if permute:
        rng = np.random.default_rng(413)
        rng.shuffle(ix)
        rng.shuffle(pilot)
    positions, j = raw["positions"], raw["pilot_ids"]
    raw["positions"] = [positions[i] for i in ix]
    raw["pilot_ids"] = [j[i] for i in pilot]
    raw["pilot_readings"] = (
        np.array(raw["pilot_readings"])[pilot] * multiplier + offset
    ).tolist()
    initial = np.array(raw["proposed"]["positions"])[ix, 0]
    series = np.vstack([3 - 2 * initial + k * values[ix] for k in [0.36, 0.48]])
    if permute:
        raw["role"], raw["sensor"] = "v", "q"
        for k, v in enumerate([raw["proposed"], *raw["rivals"]]):
            v["label"] = f"x{k}"
            for name, order in (("positions", ix), ("pilot", pilot)):
                v[name] = (7 - 5 * np.array(v[name])[order]).tolist()
    raw["tolerance"] = 0.118 * abs(multiplier)
    raw["sd"] = 0.09 * abs(multiplier)
    raw["bias"] = 0.004 * abs(multiplier)
    raw["rho"] = 0.08
    raw["outside_mass"] = 0.0002
    q = protocol.Question(**raw)
    plan = protocol.plan_body(q)
    assert plan["status"] == "planned"
    pin = protocol.ids.content_hash(plan)
    data = protocol.Observation(
        plan_sha256=pin,
        sensor=q.sensor,
        positions=q.positions,
        readings=(series * multiplier + offset).tolist(),
    )
    return plan, protocol.assess_body(q, pin, data)


def test_relabel_reorder_and_change_units_without_changing_inference():
    p, r = _decision(1, 0, False)
    other, decision = _decision(-19, 580, True)
    # The two observations are tied to different plans, with equivalent claims.
    assert r["plan"] != decision["plan"]
    assert r["measurement_sha256"] != decision["measurement_sha256"]
    assert p["integer_bracket"]["first_sufficient"] is not None
    for key in ("first_possible", "first_sufficient"):
        assert p["integer_bracket"][key] == other["integer_bracket"][key]
    assert r["status"] == decision["status"]
    assert 0.00001 < r["joint_p"] < 0.99999
    assert r["joint_p"] == pytest.approx(decision["joint_p"], abs=1e-10)
    for u, v in zip(r["prior_sensitivity"], decision["prior_sensitivity"], strict=True):
        for field in (
            "posterior_event",
            "prior_event",
            "outside_mass_lower",
            "log_relative_evidence",
        ):
            assert u[field] == pytest.approx(v[field], abs=1e-9)
    for key in ("above", "below"):
        assert r["test_window"][key] * 19 == pytest.approx(decision["test_window"][key])
