"""Known errors, tied mechanisms, abstention and immutable stage keys."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts.shape_screen import controls, diagnose, suite

pytest.importorskip("casadi")


def test_complete_control_resume_and_action(tmp_path):
    check = controls.run(tmp_path, 1)
    assert controls.run(tmp_path, 1) == check
    observed = {
        row["intervention"]: (row["action"], row["locations"])
        for row in check["tasks"].values()
    }
    assert observed.pop("none") == ("keep", [])
    assert observed.pop("coefficient") == ("refit", [])
    assert observed.pop("tie") == ("ask", ["@z", "@z2"])
    assert observed == {k: ("ask", [k]) for k in controls.NAMES}
    for name, row in check["tasks"].items():
        value = sealed_read(tmp_path / name / "report.json")
        assert value["artifact_sha256"] == row["digest"]
    with pytest.raises(ValueError):
        controls.run(tmp_path, 2)


def test_rejects_invalid_design_and_checkpoint(tmp_path):
    ds = controls.schedules(1)
    law = controls.model(ds)
    with pytest.raises(ValueError):
        controls.simulate(ds, "invented")
    ref = controls.simulate(ds, "none")
    rows = [{"targets": v} for v in ref]
    suite.screen(tmp_path, "a", law, rows, ref)
    with pytest.raises(ValueError, match="Checkpoint plan"):
        suite.screen(tmp_path, "b", law, rows, ref)
    ds[0].dt[0] = 0.24
    with pytest.raises(ValueError):
        controls.simulate(ds, "none")


def test_defer_when_starting_grid_or_data_unresolved():
    ds = controls.schedules(3)
    law = controls.model(ds)
    ref = controls.simulate(ds, "none")
    rows = [{"targets": v} for v in ref]
    bad = [{k: np.add(w, 0.3) for k, w in v.items()} for v in ref]
    assert diagnose.assessment(law, rows, bad)["action"] == "defer"
    flat = [{"targets": {k: np.ones_like(w) for k, w in v.items()}} for v in ref]
    assert diagnose.assessment(law, flat, ref)["action"] == "defer"


def test_disagreement_on_location_defers(monkeypatch):
    ds = controls.schedules(4)
    law = controls.model(ds)
    reference = controls.simulate(ds, "none")
    rows = [{"targets": v} for v in reference]
    seq = iter(("y", "q"))
    monkeypatch.setattr(
        diagnose, "rank", lambda *args: {"action": "ask", "locations": [next(seq)]}
    )
    out = diagnose.assessment(law, rows, reference)
    assert out["action"] == "defer"
    assert "decision changes" in out["reason"]
