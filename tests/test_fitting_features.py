"""Training-only evidence for selective emphasis in fitting."""

import json

import numpy as np
import pytest

from autoformalism.research.fitting_features import nominate_features


def _curve(event, y, p):
    return {
        "trajectory_id": f"train_{event:03d}",
        "time": list(range(len(y))),
        "observed": {"response": y},
        "predicted": {"response": p},
    }


def test_early_rise_and_small_late_undershoot_with_endpoint():
    a = _curve(0, [10, 50, 42, 11, 9.1, 9], [10, 31, 27, 11, 10, 10])
    b = _curve(1, [10, 11, 41, 48, 9, 8, 9], [10, 11, 31, 35, 10, 10, 10])
    low = _curve(2, [10, 10.01, 9.99, 9.99], [10, 10, 10, 10])
    out = nominate_features([a, b, low], {"response": 20})
    assert out == nominate_features([b, low, a], {"response": 20})
    json.dumps(out, allow_nan=False)
    assert [p["kind"] for p in out] == ["dip", "dip", "peak", "peak"]
    assert [p["support"] for p in out] == [2] * 4
    assert out[0]["endpoint"] and out[0]["index"] == 5 and out[0]["error"] == 1
    assert not out[1]["endpoint"] and out[1]["time"] == 5
    assert out[2]["error"] == -19


def test_recurrence_requires_signed_error_and_independent_events():
    a = _curve(0, [0, 5, 5], [0, 3, 3])
    b = _curve(1, [0, 5, 5], [0, 7, 7])
    good = _curve(2, [0, 5, 5], [0, 5.2, 5.2])
    assert not nominate_features([a, b, good], {"response": 5})
    with pytest.raises(ValueError, match="distinct"):
        nominate_features([a, a], {"response": 5})


@pytest.mark.parametrize(
    ("y", "p"),
    [
        ([0, 0, 7, 0], [0, 0, 0, 0]),
        ([0, 6, 7, 6], [0, 6, 0, 6]),
        ([0, 1, 2, 1, 2, 1, 2, 1, 2], [0] * 9),
        ([3, 3, 3, 3], [3, 0, 0, 0]),
    ],
)
def test_spikes_roughness_and_flat_sequences_receive_no_extra_weight(y, p):
    assert not nominate_features([_curve(i, y, p) for i in range(3)], {"response": 1})


def test_priority_survives_changes_of_units_and_irregular_time_grid():
    t = [0, 1, 3, 5, 7, 10, 21, 70, 100]
    y = np.array(t) / 10

    def run(a, b):
        curves = [_curve(i, a * y + b, a * y / 2 + b) | {"time": t} for i in [0, 1]]
        return nominate_features(curves, {"response": 3 * a})

    assert run(1, 0)[0]["priority"] == run(100, 273)[0]["priority"] == 0.5


@pytest.mark.parametrize(
    "changes",
    [
        {"trajectory_id": "val_000"},
        {"trajectory_id": "test_000"},
        {"observed": {"response": [1, np.nan, 3]}},
        {"time": [0, 0, 1]},
        {"predicted": {"other": [1, 3, 5]}},
    ],
)
def test_invalid_evidence_rejected(changes):
    a = _curve(0, [1, 2, 3], [1, 3, 5])
    with pytest.raises(ValueError):
        nominate_features([a | changes], {"response": 1})
    with pytest.raises(ValueError):
        nominate_features([a], {"response": 0})
