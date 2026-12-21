"""Controls for the request decision with no candidate equations supplied."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.curve_families import positive, search, tangent
from scripts.shape_screen import probes

pytest.importorskip("casadi")


def test_starter_and_diagnostic_roles():
    x = np.array([-0.6, 0, 0.1, 0.7])
    first, extra = probes.directions([x, -x])
    assert len(first) == 5 and len(extra) == 10
    for v in [*first, *extra]:
        assert v[1] == pytest.approx(0)
    for y, c in zip(extra[:3], (-0.35, 0, 0.35), strict=True):
        assert np.allclose(y, np.maximum(0, x - c) - max(0, -c))


def test_unnecessary_proposal_stays_off():
    q = probes.scalar(positive.make("linear"))
    assert q["action"] == "keep"
    assert q["comparisons"]["keep"]["mean"] < 1e-12


def test_score_uses_same_input_basis_as_search(monkeypatch):
    data = positive.make("product")
    case = data["case"]
    assert not any(key in case for key in ("status", "comparison"))
    values = []
    stage = tangent.stages
    e = probes.parents.engine(case, case["spec"], 4)
    y = case["target"]
    grid = stage(e, sorted(e.graph["sources"][y]))
    pool = search.menu(data["slots"], search.SEED)
    expected = grid.columns(sorted(pool))
    w = 1 / (e.scale[0] * np.sqrt(len(e.rows[0].time) - 1))

    def score(self, small, larger):
        values.append(small)
        return {"ask": self.original, "starter": self.original}

    monkeypatch.setattr(probes.choice.Panel, "site", score)
    probes.scalar(deepcopy(data))
    np.testing.assert_allclose(
        np.sort(values[0], axis=1), np.sort(expected * w, axis=1), atol=1e-13
    )


def test_no_varying_source():
    with pytest.raises(ValueError):
        probes.scalar(positive.make("linear") | {"slots": {}})
