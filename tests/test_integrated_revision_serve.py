"""The refined arm retains its mesh at deployment and fails closed."""

from dataclasses import replace

import numpy as np
import pytest

from scripts.feedback_paths import integrate
from scripts.information_revision import resolution, serve
from scripts.robust_transfer import backup
from tests.test_integrated_revision_resolution import fixture


def test_finer_issuance_known_solution_and_no_label_intake(monkeypatch):
    problem, seed = fixture()
    t = problem.data
    point = {"model": seed.model, "result": resolution.at(t, seed, 4), "addition": None}
    record = {
        "mode": "combined",
        "primary": backup.name(point),
        "selected": point,
        "supported": True,
        "alternatives": [],
    }
    q = integrate.inputs(t.rows[0])
    batch = {"packet": "packet", "batch": [{"slot": "first", "schedule": q}]}
    x = serve.batch(t, "packet", record, batch)
    assert x == serve.batch(t, "packet", record, batch, reverse=True)
    response = x[0]["first"]["forecast"]
    assert response["supported"] and not response["issues"]
    assert response["curve"]["targets"]["position"][0] == q["initial"]["position"]
    expected = resolution.values(t, seed, 4)
    n = len(q["time"]) - 1
    np.testing.assert_allclose(
        response["curve"]["targets"]["position"][1:],
        expected[0, :n] * t.data.mesh.unit[0],
    )
    with pytest.raises(ValueError):
        serve.batch(
            t,
            "packet",
            record,
            {
                "packet": "packet",
                "batch": [{"slot": "x", "schedule": q | {"targets": {}}}],
            },
        )
    replacement = replace(t, rows=[])
    assert x == serve.batch(replacement, "packet", record, batch)
    monkeypatch.setattr(serve, "_dense", lambda *_: (None, ["mesh discrepancy"]))
    failed, log = serve.batch(t, "packet", record, batch)
    fallback = failed["first"]["forecast"]
    assert fallback["served"] == "persistence" and not fallback["supported"]
    assert log["first"][0]["id"] == record["primary"]
