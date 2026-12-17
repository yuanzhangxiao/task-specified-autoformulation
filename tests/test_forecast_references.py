"""Check causal recursive and measured one-step references separately."""

import json
from copy import deepcopy

import numpy as np
import pytest

from autoformalism.research.integrated_forecast import inputs
from scripts import forecast_references as refs


def _forced(k):
    grid = list(range(8))
    control = [0, 1, 2, 0, 0, 1, -1, 3]
    aux = [0, 0, 1, -1, 2, 0, 0, 0]
    first, second = [2 + k], [10]
    for i in grid[:-1]:
        first.append(0.5 * first[-1] + 2 + 3 * control[i] - 0.2 * aux[i] + k)
        second.append(-0.75 * second[-1] + 1 - 2 * control[i])
    return {
        "trajectory_id": f"train_{k}",
        "time": grid,
        "inputs": {"u": control},
        "auxiliaries": {"v": aux},
        "covariates": {"offset": k, "fixed": 1},
        "targets": {"y": first, "z": second},
    }


def test_joint_inputs_multiple_targets_and_reproducibility():
    train = [_forced(k) for k in (0, 1, 2)]
    model = refs.fit(train)
    assert model == refs.fit(train[::-1]) == json.loads(json.dumps(model))
    assert model["equations"]["y"]["lag"] == pytest.approx(0.5)
    assert model["equations"]["z"]["lag"] == pytest.approx(-0.75)
    held = _forced(5)
    signals = inputs(held)
    pred = refs.predict(model, signals)
    for name, truth in held["targets"].items():
        assert pred[name] == pytest.approx(truth)
    # No prediction at instant i may use a signal measured after i-1.
    changed = deepcopy(signals)
    changed["inputs"]["u"][3] += 3
    other = refs.predict(model, changed)
    assert other["y"][:4] == pred["y"][:4]
    assert other["y"][4] - pred["y"][4] == pytest.approx(9)
    assert other["y"][5] - pred["y"][5] == pytest.approx(4.5)


def test_lagged_observation_differs_from_rollout_and_is_diagnostic_only():
    held = _forced(8)
    m = refs.fit([_forced(0), _forced(1)])
    forecast = refs.predict(m, inputs(held))
    prev = refs.one_step_previous(held["targets"])
    assert prev["y"] == [held["targets"]["y"][0], *held["targets"]["y"][:-1]]
    held["targets"]["y"][1] += 100
    assert refs.one_step_previous(held["targets"])["y"][2] == prev["y"][2] + 100
    assert refs.predict(m, inputs(held)) == forecast
    with pytest.raises(ValueError, match="only matching"):
        refs.predict(m, inputs(held) | {"targets": held["targets"]})
    with pytest.raises(ValueError, match="finite"):
        refs.one_step_previous({"y": [1, float("nan")]})


def _unforced(name, levels):
    return {
        "trajectory_id": "train_" + name,
        "time": list(range(len(levels))),
        "inputs": {},
        "auxiliaries": {},
        "covariates": {},
        "targets": {"y": levels},
    }


@pytest.mark.parametrize("ratio", [2, -2])
def test_unstable_slope_is_bounded_and_intercept_refitted(ratio):
    y = np.array([ratio**k for k in range(6)])
    event = _unforced("a", y.tolist())
    model = refs.fit([event])
    eq = model["equations"]["y"]
    assert eq["lag"] == np.copysign(np.nextafter(1.0, 0.0), ratio)
    expected = (y[1:] - eq["lag"] * y[:-1]).mean()
    assert eq["coefficients"] == pytest.approx([expected])
    p = refs.predict(model, inputs(event))["y"]
    assert p[2] == pytest.approx(eq["lag"] * p[1] + expected)


def test_equal_event_loss_and_constant_training_target():
    first = _unforced("first", [2, 2, 2, 2, 2, 2, 2])
    second = _unforced("second", [2, 6])
    eq = refs.fit([first, second])["equations"]["y"]
    # Six transitions to 2 and one transition to 6 have equal total event weight.
    assert eq["lag"] == 0
    assert eq["coefficients"] == pytest.approx([4])


def test_wrong_split_duplicate_stale_and_irregular_inputs_refused():
    row = _forced(0)
    with pytest.raises(ValueError, match="unique train"):
        refs.fit([row, row])
    for bad in ("val_0", "test_0"):
        with pytest.raises(ValueError, match="unique train"):
            refs.fit([row | {"trajectory_id": bad}])
    model = refs.fit([row])
    irregular = row | {"time": [0, 1, 2, 3, 4, 5, 6, 8]}
    with pytest.raises(ValueError, match="regular grid"):
        refs.fit([irregular])
    with pytest.raises(ValueError, match="regular grid"):
        refs.predict(model, inputs(irregular))
    with pytest.raises(ValueError, match="regular grid"):
        refs.predict(model, inputs(row) | {"time": [i * 2 for i in row["time"]]})
    with pytest.raises(ValueError, match="sealed"):
        refs.predict(model | {"step": 0.5}, inputs(row))
    with pytest.raises(ValueError, match="only matching"):
        refs.predict(model, inputs(row) | {"auxiliaries": {}})
