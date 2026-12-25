import json

import numpy as np
import pytest

from scripts.probabilistic_assessment.__main__ import run
from scripts.probability_challenge import example


def test_one_state_can_have_memory(tmp_path):
    design = example.signal()
    x = np.asarray(design["experiment"]["b"]["x"])
    assert np.array_equal(x[1, :, 15:], x[0, :, 15:])
    y = example.solve(x)
    assert y[1, 15] - y[0, 15] == pytest.approx(1 - np.exp(-2))
    assert y[1, 20] - y[0, 20] == pytest.approx((1 - np.exp(-2)) * np.exp(-1))
    a = example.run(tmp_path)
    assert a == example.run(tmp_path)
    assert a["outcome"]["decision"]["survive"] == ["H"]
    readings = json.loads((tmp_path / "readings.json").read_text())
    assert (
        len(readings) == 5
        and readings["current_only"]["action"] == "propose_relaxation"
    )
    assert readings["unspecified"]["action"] == "propose_missing_response"
    pair = (tmp_path / "public.json", tmp_path / "separate")
    issued = run("issue", *pair)
    out = run("assess", *pair, issued["issued"], tmp_path / "b.json")
    assert out["survive"] == ["H"]
