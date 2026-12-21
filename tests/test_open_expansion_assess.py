"""Check forecast calculations on independent fixtures outside the main panel."""

from copy import deepcopy

import numpy as np
import pytest

from scripts.curve_families import positive
from scripts.equal_expansion import panel, study
from scripts.open_expansion import assess, proposals, search, simulator


def test_protect_forecasts_until_sealed(tmp_path, monkeypatch):
    monkeypatch.setattr(simulator, "simulate", lambda *_: pytest.fail("not sealed"))
    with pytest.raises(FileNotFoundError):
        assess.assess(tmp_path, 1)


@pytest.mark.parametrize("group", simulator.GROUPS)
def test_control_and_integral_error(group):
    law = simulator.Law(0, group, 0, 0, 1.45, -1.73, 0.41)
    template = positive.make("linear")["case"]
    rows = panel.simulate(law, 884043, 6)
    box = study.prepare_parent(template, rows, positive.RATE)
    t = search.Training.make({"box": box, "evidence": proposals.describe(box)})
    model = assess.control(law, t)
    fresh = panel.simulate(law, 884044, 5)
    grids = tuple(assess._layout(box, fresh, n) for n in (24, 48))
    obs = np.array([row["targets"]["y"] for row in fresh])
    record = assess._score(model, law, t.problem, grids, obs, box["scale"])
    assert record["status"] == "ok"
    assert len(record["events"]) == 5
    assert record["nmse"] < 1e-12
    assert record["relative_rate"] < 1e-5
    assert record["max_grid_delta"] < 1e-9
    with pytest.raises(ArithmeticError, match="serialization"):
        assess._score(dict(model, loss=3.0), law, t.problem, grids, obs, box["scale"])
    # Numerical failure of an evaluated domain must be retained.
    invalid = list(deepcopy(grids))
    invalid[0].inputs["u"][0] = np.nan
    result = assess._score(model, law, t.problem, invalid, obs, box["scale"])
    assert result["status"] == "invalid_forecast" and result["nmse"] is None
