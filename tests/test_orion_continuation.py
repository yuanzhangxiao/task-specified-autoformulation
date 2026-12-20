"""Algebra, eligibility and restart contracts for previously trained candidates."""

from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from scripts.orion_continuation import change, fit
from scripts.orion_cycles import oscillator as cycle
from scripts.orion_feedback.data import prepare
from scripts.orion_feedback.model import _seal
from scripts.orion_nested.scratch import FAMILIES
from scripts.orion_selection.phase import _oriented
from scripts.orion_stability import oscillator as opposing

OLD = {
    "time": 1.1,
    "input": 3.1,
    "input_origin": 2.0,
    "output": 0.77,
    "output_origin": -1.0,
}
NEW = {
    "time": 1.81,
    "input": 1.6,
    "input_origin": 2.0,
    "output": 0.53,
    "output_origin": -2.0,
}


@pytest.mark.parametrize("family,module", [("v3", opposing), ("v4", cycle)])
def test_vector_field_conjugacy_and_start(family, module):
    rng = np.random.default_rng(13)
    for a, b in product([-1, 1], repeat=2):
        old_signs = [-1, 1]
        signs = [a, b]
        r = NEW["time"] / OLD["time"]
        c = -a * OLD["input"] / NEW["input"]
        d = b * OLD["output"] / NEW["output"]
        e = b * (OLD["output_origin"] - NEW["output_origin"]) / NEW["output"]
        diag = np.array([c, b, b * r if family == "v3" else b, d])
        for _ in range(10):
            p = rng.uniform(module.LOW, module.HIGH)
            res = change.transform(
                family,
                dict(zip(module.NAMES, p, strict=True)),
                OLD,
                old_signs,
                NEW,
                signs,
            )
            q = [res[k] for k in module.NAMES]
            y = rng.normal()
            initial = [0.0, p[10], p[11], (y - OLD["output_origin"]) / OLD["output"]]
            other = [0.0, q[10], q[11], b * (y - NEW["output_origin"]) / NEW["output"]]
            np.testing.assert_allclose(diag * initial + [0, 0, 0, e], other)
            u = rng.normal()
            state = rng.uniform(-0.9, 0.9, 4)
            expected = r * diag * np.array(module.field(state, u, p))
            value = module.field(diag * state + [0, 0, 0, e], c * u, q)
            np.testing.assert_allclose(value, expected, rtol=1e-12, atol=1e-12)


def dummy(score, nmse):
    return {
        "training_nmse": nmse,
        "optimizer": {
            "selection": {
                "risk": score,
                "nmse": score,
                "command_change": 0,
                "plateau_penalty": 0,
            }
        },
    }


def test_fixed_margin_and_original_as_default():
    parent = dummy(1, 0.4)
    trials = [
        {"model": dummy(0.96, 0.01)},
        {"model": dummy(0.8, 0.41)},
        {"model": dummy(0.95, 0.4)},
        {"failure": "ineligible"},
    ]
    result = fit.select(parent, trials)
    assert result["slots"] == {"original": None, "polish": None, "expanded": 2}
    assert result["rejections"] == [
        "risk_reduction",
        "training_regression",
        None,
        "unavailable",
    ]
    trials[0] = deepcopy(trials[2])
    assert fit.select(parent, trials)["slots"]["expanded"] == 0
    assert (
        fit.select(dummy(0, 0), [{"model": dummy(0, 0)}])["slots"]["expanded"] is None
    )


def test_projection_and_changed_origin():
    m = FAMILIES["v3"]
    p = dict(zip(m.NAMES, m.HIGH.tolist(), strict=True))
    orig = _seal(
        {
            "parameters": p,
            "orientation": [1, 1],
            "scales": OLD,
            "protocol": m.VERSION,
            "route": "stable",
            "equations": m.equations(),
        }
    )
    s = change.seed("v3", orig, NEW, [-1, -1], 0.55)
    assert s["projected"] and s["start"][1] == 0.55
    assert (np.asarray(s["start"]) >= m.LOW).all()
    assert (np.asarray(s["start"]) <= m.HIGH).all()
    with pytest.raises(ValueError, match="origin"):
        change.seed("v3", orig, NEW | {"input_origin": 1.5}, [1, 1], None)
    with pytest.raises(ValueError, match="Incompatible"):
        change.seed("v4", orig, NEW, [1, 1], None)


@pytest.mark.parametrize("family", ["v3", "v4"])
def test_restart_without_touching_other_sets(tmp_path, monkeypatch, family):
    pytest.importorskip("casadi")
    m = FAMILIES[family]
    monkeypatch.setattr(fit, "CAP", 2)
    monkeypatch.setattr(fit, "POLICY", fit.POLICY | {"cap": 2})
    monkeypatch.setattr(m.search, "PATHS", m.search.PATHS[:1])
    monkeypatch.setattr(m.search, "STRENGTH", (0.0,))
    monkeypatch.setattr(m.search, "HORIZON", (1.0,))
    for k in ("CAP", "POLISH", "FINAL"):
        monkeypatch.setattr(m.search, k, 2)
    if family == "v3":
        monkeypatch.setattr(m.search, "EXPAND", 2)
    t = np.linspace(0, 9, 55)
    rows = [
        {
            "time": t.tolist(),
            "trajectory_id": f"train_{i:03d}",
            "inputs": {"driver": (a * np.sin(t)).tolist()},
            "targets": {
                "telemetry": (
                    np.sin(1.8 * t + 0.13 * a) + 0.1 * i * np.exp(-0.45 * t)
                ).tolist()
            },
            "auxiliaries": {},
            "covariates": {},
        }
        for i, a in enumerate([0, 0, -1, 0.7, 0.5, 0.2])
    ]
    parent = m.fit(rows, checkpoint=tmp_path / "parent")
    inner = m.fit(rows[:-1], checkpoint=tmp_path / "other")
    assert parent["orientation"] == _oriented(prepare(rows)[3])[1]
    bad = deepcopy(inner)
    bad["scales"]["input_origin"] += 0.4
    bad.pop("artifact_sha256")
    args = (rows, family, parent, [inner, _seal(bad), {"failure": "test"}])
    root = tmp_path / "control"
    saved = fit.fit(*args, checkpoint=root)
    assert saved["trials"][1]["origin"] == inner["artifact_sha256"]
    assert saved["trials"][1]["evaluations"] > 0
    assert saved["trials"][0]["evaluations"] > 0
    assert "origin" in saved["trials"][2]["failure"]
    assert saved["trials"][3]["failure"] == "test"
    assert saved == fit.fit(*args, checkpoint=root)
    with pytest.raises(ValueError):
        fit.fit(rows[:-1], *args[1:], checkpoint=root)
    slot = root / "slot-1.json"
    slot.write_bytes((root / "slot-0.json").read_bytes())
    with pytest.raises(ValueError, match="plan"):
        fit.fit(*args, checkpoint=root)
