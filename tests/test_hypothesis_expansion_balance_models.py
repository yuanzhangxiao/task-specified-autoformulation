"""Nonlinear loss recovery and equal-budget anchors on independent smooth data."""

import numpy as np
import pytest

from scripts.hypothesis_expansion import balance as b
from scripts.hypothesis_expansion import balance_models as models
from scripts.latent_predictions import dynamics as dyn
from scripts.latent_predictions import fit
from tests.test_latent_predictions_dynamics import sensor

CLAIM = {"onset": "flat_tangent", "after": "declining", "doubling": "less_than_twice"}


def test_sensor_analytic_nonlinear_balance_both_directions():
    law, item, events = sensor(second=-0.7)
    cal = dyn.Scale(5.0, 4.0)
    family = b.parse(b.witness(CLAIM))
    model = models.construct(law, item, events, cal, family)
    truth = np.array([1.25, 0.8])
    rows = []
    for s, ev in zip(law.schedules, events, strict=True):
        x = s.start[0]
        h = truth[0] * x / (1 + abs(x))
        v = h * np.tanh(np.sqrt(abs(h)) * ev["time"] / truth[1]) ** 2
        targets = {"light": np.full_like(v, 5 + 4 * x), "sensor": -1 - 8 * v}
        rows.append(ev | {"targets": targets, "trajectory_id": f"train_{len(rows)}"})
    result = fit.optimize(model, 4, rows, {"light": 1.0, "sensor": 1.0})
    assert result["calls"] <= 36 and result["fit_nmse"] < 1e-14
    np.testing.assert_allclose(np.exp(result["params"]), truth, atol=1e-7)


def test_report_matched_new_shape_same_control_and_rejections():
    records = [{"slot": 0, "calls": {"plain": "s", "guided": "t"}}]
    db = {
        "slots": [{"role": "r", "claim": CLAIM}],
        "mapping": {"optics": "r", "tide": "other"},
    }
    row = b.witness(CLAIM)
    form = row | {"drive": "v", "readout": "v**2/(1+v**2)"}
    out = models.analyze(
        db,
        records,
        {
            "s": {"status": "proposed", "row": row},
            "t": {"status": "proposed", "row": form},
        },
    )
    assert out["offers"][0]["checks"]["plain"]["control_shape"]
    assert not out["offers"][0]["checks"]["guided"]["control_shape"]
    assert len(out["library"]) == 2 and not out["roles"]["other"]["plain"]
    with pytest.raises(ValueError, match="Incorrect offer roster"):
        models.analyze(db, records, {})
    assert models.check(CLAIM, {"status": "declined"}, {}) == {"status": "declined"}
    assert (
        models.check(
            CLAIM, {"status": "proposed", "row": row | {"loss": "v**100"}}, {}
        )["status"]
        == "not_admissible"
    )
