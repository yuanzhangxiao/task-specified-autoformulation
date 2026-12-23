"""Fresh, unrelated schemas, arbitrary query slots and a real two-stage lock."""

import json

import numpy as np
import pytest

from scripts.constructed_assessment import apply, task, trial
from tests.test_constructed_study import put
from tests.test_constructed_task import packet


def example():
    return {
        "experiment": packet(query=0, memory=True),
        "statement": "current_only",
        "background": "x1 must influence y. x2 cannot influence y.",
        "assumptions": {
            "inputs": "exact_held",
            "preparation": "common_exact",
            "noise": "independent_gaussian",
            "assessment": "independent_events",
        },
    }


def test_new_study_no_metadata_or_key(tmp_path):
    request, other, root = tmp_path / "case", tmp_path / "b", tmp_path / "out"
    p = example()
    put(request, p)
    first = apply.run("issue", request, root)
    forecasts = json.loads((root / "forecasts.json").read_text())["value"]["graphs"]
    assert first["graphs"] == len(forecasts) > 0
    assert {m["label"] for m in forecasts} == set("NCH")
    for m in forecasts:
        assert ["x1", "y", "path"] in m["support"]
        assert not any(s[0] == "x2" for s in m["support"])
    assert not other.exists()
    x = np.array(p["experiment"]["b"]["x"])
    z = np.zeros_like(x[:, 0])
    for k in range(16):
        z[:, k + 1] = z[:, k] + (1 - np.exp(-0.25)) * (x[:, 0, k] - z[:, k])
    y = 1.25 + 1.5 * z + 0.5 * x[:, 1]
    put(other, {"y": y.tolist()})
    with pytest.raises(ValueError, match="Changed release"):
        apply.run("assess", request, root, "", other)
    result = apply.run("assess", request, root, first["issued"], other)
    assert result["survive"] == ["H"] and result["action"] == "propose_relaxation"
    assert apply.run("assess", request, root, first["issued"], other) == result
    view = json.loads((root / "assessment.json").read_text())["value"]
    assert view["assessment"]["proposal"] == [["H"]]
    assert not view["exploratory_only"]["used_for_exclusion"]
    y[:, 1] += 1.0
    put(other, {"y": y.tolist()})
    with pytest.raises(ValueError, match="commitment"):
        apply.run("assess", request, root, first["issued"], other)


def test_assumptions_and_protected_query():
    p = example()
    cfg = task.settings()
    with pytest.raises(ValueError, match="assumptions"):
        apply.prepare(p | {"assumptions": {}}, cfg)
    with pytest.raises(ValueError, match="queried"):
        apply.prepare(p | {"background": "x0 cannot influence y."}, cfg)
    with pytest.raises(ValueError, match="Unsupported"):
        apply.prepare(p | {"statement": "malformed"}, cfg)
    with pytest.raises(ValueError):
        apply.prepare(
            p | {"experiment": p["experiment"] | {"b": {"x": [], "y": []}}}, cfg
        )
    one = apply.prepare(p, cfg)
    two = apply.prepare(p | {"statement": "influence_forbidden"}, cfg)
    assert one.design_id == two.design_id and one.rule == two.rule


@pytest.mark.parametrize("q,width", [(0, 1), (0, 2), (3, 4), (2, 8)])
def test_other_input_dimensions_and_nonunit_clock(q, width):
    rng = np.random.default_rng(54 + width)
    x = rng.normal(size=(7, width, 15))
    x[:, :, 0] = 0.0
    y = x[:, q].copy()
    b = x[:5].repeat(2, axis=0)
    b[::2, q, 1:8] += 0.9
    packet = {
        "time": np.linspace(-1, 4, 15).tolist(),
        "query": q,
        "sd": 0.3,
        "a": {"x": x.tolist(), "y": y.tolist()},
        "b": {"x": b.tolist()},
    }
    cfg = task.settings() | {"size": 40}
    t = apply.prepare(example() | {"experiment": packet, "background": ""}, cfg)
    law = trial.issue(t, cfg)
    body = trial.evaluate(t, law, b[:, q, 1:].ravel() / 0.3, cfg)
    assert body["submission"]["graph"]["keep"] == ["C", "H"]
