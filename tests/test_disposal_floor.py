"""The stronger component bound should only move the exclusive readout."""

import pytest

from autoformalism.research.common_input_revision import schedule_pairs
from autoformalism.research.revision_search import ResponseObjective, Search
from scripts import check_disposal_floor as control
from tests.test_revision_feasibility import _example


def _setup():
    base = _example().engine
    base.spec["formula"]["equations"]["d"] = "2*base+y+2-b"
    base.train[1]["auxiliaries"]["b"][-1] = 1.8
    e = Search(
        base.contract, base.spec, base.train, {"fixed": {}, "unused_inputs": []}, 100
    )
    item = {"driver": "u", "target": "y", "pairs": schedule_pairs(e.train, "u")}
    obj = ResponseObjective(e, item)
    m = control.fitting.Projected(obj)
    x = e.start.copy()
    m.residual(x)
    return obj, dict(zip(e.keys, x.tolist(), strict=True))


def test_positive_total_can_hide_negative_component():
    obj, params = _setup()
    e = obj.engine
    changes = control._project(obj, params)
    assert params["base"] < changes["base"]
    assert params["gain"] == changes["gain"] and params["r"] == changes["r"]
    zero = control.fitting.removals(obj)[0]
    old, new = [
        e.model.run([e.model.record(zero)], e.vector(p))[0][0]
        for p in (params, changes)
    ]
    d = e.names.index("d")
    assert 0 <= old[d, -1] < 1.8
    assert new[d, -1] == pytest.approx(1.8 + control.MARGIN_SD * e.scale[d])


def test_changed_coefficients_and_frozen_manifest_rejected(tmp_path):
    obj, params = _setup()
    with pytest.raises(ValueError, match="Unreproduced"):
        control._project(obj, params | {"base": 10})
    control.sealed_write(tmp_path / "frozen.json", {"fits": {}})
    with pytest.raises(ValueError, match="Unexpected fitting panel"):
        control.report._fits(tmp_path, "other")


def test_reuse_only_authenticated_case(monkeypatch, tmp_path):
    monkeypatch.setattr(control, "_intake", lambda: {"case": (None, None)})
    monkeypatch.setattr(control, "_compare", lambda *_: {"value": 3})
    summary = control.run(tmp_path)
    monkeypatch.setattr(control, "_compare", lambda *_: pytest.fail("recomputed"))
    assert control.run(tmp_path) == summary
