"""A convincing clock and a real mediator can coexist in the same equations."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts.feedback_paths import graph, integrate
from scripts.flow_verifier import verify
from scripts.independent_verifier.training import Training
from scripts.joint_fitting import recovery
from scripts.model_discovery import calibrate, channels, comparisons, transmission
from tests.test_flow_verifier_actors import flow
from tests.test_process_evidence_interpret import B


def artificial():
    raw = B.task.model_dump(mode="json")
    raw["channels"].insert(
        1, raw["channels"][0] | {"name": "duplicate", "domain": "nonnegative"}
    )
    task = type(B.task).model_validate(raw)
    b = replace(B, task=task)
    time = np.linspace(0.0, 30.0, 181)
    rows = []
    for i, amplitude in enumerate([0.2, 0.3, 0.4]):
        v = amplitude * time / 30
        rows.append(
            {
                "trajectory_id": f"train_{i}",
                "time": time.tolist(),
                "inputs": {"drive": (0.5 + v).tolist()},
                "auxiliaries": {"load": time.tolist()},
                "covariates": {},
                "targets": {"position": (0.5 + v).tolist(), "duplicate": v.tolist()},
            }
        )
    t = Training.prepare(b, rows)
    # a and r have identical dynamics and start. The b equation appears to
    # depend on each, but the two contributions cancel along every solution.
    m = graph.Model(
        ("zero", "stock"),
        (
            flow("u1", "+z1"),
            flow("z1", "-z1"),
            flow("u1", "+y2"),
            flow("y2", "-y2"),
            flow("z1 z2", "+z2"),
            flow("y2 z2", "-z2"),
            flow("z2", "-z2"),
            flow("z1", "+y1"),
            flow("y1 z2", "+y1"),
            flow("y1", "-y1"),
        ),
    )
    field = integrate.Field.build(b, m)
    theta = np.array([0.5, 0.5, 0.5, 0.5, 0.25, 0.25, 0.125, 0.25, 0.125, 0.5, 0.25])
    row = recovery.assess(b, t.data, field, theta)
    assert not row["issues"]
    f = {"option": {"model": asdict(m)}, "result": row}
    return t, f, verify.Fit.restore(t, f, ())


def test_clock_hidden_from_a_local_partial():
    t, trial, fit = artificial()
    pairs = comparisons.design(t.brief, t.rows)
    assert len(pairs) == 3
    ev = calibrate.Events.build([181] * 3, list("ABC"))
    z = channels.trace(t, trial, integrate.FINE)
    sensor = 2 * z["z2"]
    assert ev.compare(sensor, z)["nmse"] < 1.0e-25
    assert comparisons.clock(ev, sensor, t.rows)["nmse"] < 1.0e-25
    assert (
        comparisons.contrast(ev, sensor, z, pairs)["status"] == "no_measured_difference"
    )
    assert np.ptp(sensor) > 0.4
    assert max(abs(fit.r.activity.slopes["z2", "y1"])) > 0.01
    assert max(abs(fit.r.activity.slopes["z1", "z2"])) > 0.01
    check = transmission.assess(t, trial, fit)
    assert check["status"] == "evaluated" and len(check["exchanges"]) == 12
    for v in check["exchanges"]:
        if v["target"] == "y2":
            continue
        live = v["participant"] == "z1"
        assert v["coordinate"]["resolvable"] == live
        for d in ("i_to_j", "j_to_i"):
            assert v[d]["status"] == ("detected" if live else "below_resolution")
            if not live:
                assert v[d]["holding_effect_sd"] < 1e-12


def test_matching_and_double_omission():
    t, trial, _ = artificial()
    rows = [*t.rows, t.rows[-1] | {"trajectory_id": "copy"}]
    pairs = comparisons.design(t.brief, rows)
    assert len(pairs) == 3
    ev = calibrate.Events.build([181] * 3, list("ABC"))
    z = channels.trace(t, trial, integrate.FINE)
    y = 1 - 3 * z["z1"]
    result = comparisons.contrast(ev, y, z, pairs)
    assert result["ratio"] < 1e-24 and result["fixed"]["z2"] == pytest.approx(1)
    assert result["pairs"][0]["gain"] == pytest.approx(-3.0)
    y[:362] += np.arange(362)
    changed = comparisons.contrast(ev, y, z, pairs)
    assert result["pairs"][0]["gain"] == changed["pairs"][0]["gain"]
    assert changed["ratio"] > 0.1
    rows[0]["targets"]["position"][0] = 0.3
    assert len(comparisons.design(t.brief, rows)) == 1
    rows[1]["auxiliaries"]["load"][-2] = 29.0
    assert not comparisons.design(t.brief, rows)
    assert comparisons.contrast(ev, y, z, [])["status"] == "no_matched_commands"
    rows[1]["time"][-1] = 31.0
    assert comparisons.clock(ev, y, rows[:-1])["status"] == "different_clocks"
