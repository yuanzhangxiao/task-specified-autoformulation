"""Known-rate controls for the two-start integration stopping decision."""

from itertools import pairwise

import numpy as np
import pytest

from autoformalism.research import adaptive_revision as adaptive
from autoformalism.research import discovery_checks as checks
from autoformalism.research import rate_stopping as stopping
from autoformalism.research.common_input_revision import schedule_pairs
from autoformalism.research.rate_stopping import advance
from autoformalism.research.revision_search import ResponseObjective, Search
from tests.test_revision_feasibility import _example


def _triangle(
    rate: float, monkeypatch, half_width=2, ripple=0.0
) -> tuple[ResponseObjective, dict]:
    """Generate a blank and a triangular pulse using exact segment solutions."""
    initial = _example().engine
    rows = initial.train
    for amplitude, row in enumerate(rows):
        t = np.arange(2 * half_width + 1)
        u = amplitude * (1 - abs(t - half_width) / half_width)
        y = [0.0]
        # Integrate y' = k (u - y) exactly on each linear one-minute segment.
        for a, b in pairwise(u):
            lag = (b - a) * (-np.expm1(-rate)) / rate
            y.append(b + (y[-1] - a) * np.exp(-rate) - lag)
        row["time"] = list(range(len(u)))
        row["inputs"]["u"] = u.tolist()
        row["auxiliaries"]["b"] = [1] * len(u)
        row["targets"] = {
            "y": y,
            "d": (2 + np.array(y) + ripple * (-1.0) ** t).tolist(),
        }
    contract = initial.contract | {
        "external_inputs": ["u"],
        "required_inputs": ["u"],
        "targets": ["y", "d"],
        "mode": "system",
        "directions": [{"kind": "causal_response", "source": "u", "target": "y"}],
    }
    # The synthetic system has no benchmark-specific scientific rubric.
    monkeypatch.setattr(
        checks, "structure", lambda *a: {"violations": [], "valid": True}
    )
    monkeypatch.setattr(
        checks, "audit_staged_directions", lambda *a: {"status": "pass"}
    )
    initial.spec["evidence"]["assignments"] = []
    initial.spec["revision"]["baseline"] = 0.0
    engine = Search(
        contract, initial.spec, rows, {"fixed": {}, "unused_inputs": []}, 100
    )
    item = {"driver": "u", "target": "y", "pairs": schedule_pairs(rows, "u")}
    return ResponseObjective(engine, item), item


@pytest.mark.parametrize("rate,terminal_grid", [(5.0, 8), (19.0, 32)])
def test_stop_recovers_interior_rate_and_gain(rate, terminal_grid, monkeypatch):
    """A small integration gap alone must never certify a weak rate direction."""
    obj, item = _triangle(rate, monkeypatch)
    previous = [
        {"bound": 2.0, "parameters": {"base": 0.5, "gain": g, "r": np.log(6.0)}}
        for g in (1.5, 2.0)
    ]
    for grid in (4, 8, 16, 32):
        current = [
            adaptive.stage(obj, item, start, grid, 200, release=True)
            for start in previous
        ]
        decision = advance(obj, item, previous, current)
        assert decision["rate_support"] != "weak_along_gain_ratio"
        if grid == terminal_grid:
            assert decision["action"] == "interior"
            assert decision["rate_support"] == "locally_separated"
            for shot in current:
                assert shot["rate"] == pytest.approx(rate, rel=0.001)
                assert shot["parameters"]["gain"] == pytest.approx(rate, rel=0.001)
            break
        if grid == 16:
            assert all(s["grid_gap"] < 1e-7 and s["nmse"] < 1e-4 for s in current)
        assert decision["action"] == "refine"
        previous = current


def test_slow_excitation_supports_predictions_but_leaves_fast_rate_weak(monkeypatch):
    """A very fast rate, a broad pulse and a small unmodelled disposal ripple."""
    obj, item = _triangle(100, monkeypatch, half_width=60, ripple=0.1)
    previous = [
        {"bound": 2.0, "parameters": {"base": 0.5, "gain": g, "r": np.log(6.0)}}
        for g in (1.5, 2.0)
    ]
    for grid in (4, 8):
        current = [
            adaptive.stage(obj, item, start, grid, 200, release=True)
            for start in previous
        ]
        if grid == 4:
            assert advance(obj, item, previous, current)["action"] == "refine"
            previous = current
    decision = advance(obj, item, previous, current)
    assert decision["action"] == "retain"
    assert decision["rate_support"] == "weak_along_gain_ratio"
    assert len(decision["probes"]) == 2
    for change in decision["probes"]:
        assert change["qualification"]["passed"] and change["finer"]["stable"]
    assert obj.engine.substeps == 8
    assert all(s["rate"] == pytest.approx(8) for s in current)

    # A feasible candidate cannot license an infeasible or inconsistent witness.
    for probe, reason in (
        ({"passed": False}, "unverified_rate_probe"),
        ({"passed": True, "loss": 1.0}, "finer_rate_response"),
    ):
        monkeypatch.setattr(stopping, "_qualified_probe", lambda *a, p=probe: p)
        result = advance(obj, item, previous, current)
        assert result["rate_support"] == "undetermined"
        assert (result["action"], result["reason"]) == ("refine", reason)
