"""Check contrasts, aggregation and the distinction between two peak criteria."""

from math import isclose

import pytest

from scripts.graph_completion import effects, selector, tally
from scripts.information_revision import comparison


def test_peak_label_can_mask_wrong_lobe_and_time():
    time = [0.0, 0.7, 2.0, 3.0]
    item = effects.peak([0, -0.95, 0, 1], [0, -1.02, 0, 0.93], time, 1e-8)
    assert item["label"] == "same" and not effects.same_extreme(item)
    assert item["steps"] == -2 and item["lag"] == -2.3 and item["signed_ratio"] == 0.93
    assert (
        effects.peak([0, 1, 0, 0], [0, 0, 1, 0], time, 1e-8)["label"]
        == "absent_at_peak"
    )
    assert effects.peak([0, 1, 0, 0], [0, 0, 0, 0], time, 1e-8)["label"] == "absent"
    assert (
        effects.same_extreme(effects.peak([0, 0, 0, 0], [0, 0, 0, 0], time, 1e-8))
        is None
    )
    with pytest.raises(ValueError):
        effects.peak([1, 2], [1, 2], [0, 1], 0)


def event(a: float, b: float):
    # Supply only the first input effect in the prediction.
    time = [0, 1, 2]
    curves = {}
    truth = []
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
        u, v = 2 * i - 1, 2 * j - 1
        truth.append([0.0, *[a * u + b * v + u * v] * 2])
        curves[str(i * 2 + j)] = {
            "forecast": {
                "curve": {
                    "time": time,
                    "targets": {"z": [0.0, a * u, a * u]},
                    "fallback": False,
                },
                "served": "fit",
            }
        }
    truth = {"z": truth}
    var = {"z": 4}
    loss = comparison.scores(curves, truth, var)
    for v in loss["events"].values():
        v.update(curve="id", route="primary", supported=True)
    return (
        loss
        | effects.decompose(curves, truth, var, loss)
        | {"peaks": effects.shape(curves, truth, {"z": 1e-10})}
    ), effects.floors(truth, var)


def test_factorial_and_paired_projection():
    estimate, low = event(3, 2)
    assert low["aggregate"] == {
        "omit_A": 2.5,
        "omit_B": 1.25,
        "omit_both": 3.5,
        "additive": 0.25,
    }
    assert estimate["nmse"] == 1.25
    assert estimate["decomposition"] == {
        "first": 0.0,
        "mean": 0.0,
        "second": 1.0,
        "interaction": 0.25,
    }
    assert estimate["effects"]["B"]["nmse"] == 5
    assert estimate["effects"]["A"]["nmse"] == 1
    with pytest.raises(ValueError):
        effects.split({"x": [[1], [2]]}, {"x": 1})
    assert effects.compare([1.0, None, "exact"], [1.0, None, "exact"]) == (1, 0.0)
    with pytest.raises(ArithmeticError):
        effects.compare(1.0, True)
    with pytest.raises(ValueError):
        effects.compare({"a": 0}, {"b": 0})


def test_combined_always_excludes_known_schedules_and_charges_bad_outcomes():
    data = {}
    for k in ("ordinary", "stress"):
        case = {
            f"{arm}.s{i}": event(
                1, 1 + int(i == 1 and arm == "crossfit" and k == "stress")
            )[0]
            for i in range(2)
            for arm in selector.ARMS
        }
        data[k] = {"new": case}
    assignments, means = tally.fused(data)
    result = tally.paired(data, assignments, "crossfit", selector.BASE)
    assert result["fits"]["loss"] == 1 and result["fits"]["n"] == 2
    assert isclose(means["crossfit"]["nmse"]["new"], (0.5 * 3 + 1.25) / 4)
    assert result["events"]["n"] == 16 and result["targets"]["positive"] > 0
    with pytest.raises(ValueError, match="separate"):
        tally.fused(data | {"original": data["stress"]})
    del data["ordinary"]["new"]["pool.s1"]
    with pytest.raises(ValueError, match="Incomplete"):
        tally.fused(data)
