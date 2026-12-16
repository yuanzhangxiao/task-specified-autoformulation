"""Known and incompatible paired responses, without benchmark fixtures."""

from copy import deepcopy
from fractions import Fraction

import numpy as np
import pytest

from autoformalism.research import decay_conflict as diagnostic
from autoformalism.research import fit_contrasts
from autoformalism.research.insulin_dose_bound import _vector
from autoformalism.research.trajectory_function_fitting import validate_formula
from autoformalism.staged_topology import content_hash
from tests.test_decay_structure import _model


def _case(decay=1.0):
    # A process with two slow control modes and a rapid pulse response.
    spec = _model("-exp(r)*y+z+v", "-exp(s)*z+w+v")
    c = {"targets": ["y"], "external_inputs": ["v"], "required_inputs": ["v"]}
    time = np.arange(101)
    level = 5 + 0.94**time - 0.98**time
    readings = level + np.where(time >= 10, np.exp(-decay * (time - 10)), 0)
    train = [
        {
            "trajectory_id": "train_" + label,
            "time": (2 * time).tolist(),
            "inputs": {
                "v": [0.0] * 101
                if label == "control"
                else (time == 10).astype(float).tolist()
            },
            "targets": {"y": values.tolist()},
            "auxiliaries": {"w": [1.0] * 101},
            "covariates": {},
        }
        for label, values in [("control", level), ("pulse", readings)]
    ]
    return c, spec, train


def _report(c, s, t):
    scales = {"y": 1.0}
    curves = [
        {k: r[k] for k in ("trajectory_id", "time")}
        | {"observed": r["targets"], "predicted": t[0]["targets"]}
        for r in t
    ]
    return {
        "fit": {
            "graph_sha256": content_hash(s["graph"]),
            "formula_sha256": content_hash(validate_formula(s["graph"], s["formula"])),
            "scales": scales,
        },
        "events": {r["trajectory_id"]: {"y": 1e-6} for r in t},
        "per_target": {"y": 1e-6},
        "nmse": 1e-6,
        "contrasts": fit_contrasts.assess(c, t, curves, scales),
    }


def check(c, s, t):
    return diagnostic.assess(c, s, t, _report(c, s, t))


def test_nonunit_grid_detects_incompatibility_independent_of_order_and_units():
    c, s, t = _case()
    report = _report(c, s, t)
    before = deepcopy(report)
    result = diagnostic.assess(c, s, t[::-1], report)
    assert report == before
    assert result["action"] == "review_shared_rates"
    (p,) = result["comparisons"]
    assert p["step"] == 2.0 and p["start"] == 10 and p["waveform_floor"] >= 0.5
    assert p["tail_index"] == 1
    assert Fraction(p["tail_norm_allowed"]) ** 2 >= Fraction(p["event_nmse_cap"]) * 100
    assert all(p["covers"][-1]["leaves"].values())
    for row in t:
        row["time"] = [v / 8 for v in row["time"]]
        row["inputs"]["v"] = [-3.0 * u for u in row["inputs"]["v"]]
    assert check(c, s, t)["comparisons"][0]["covers"] == p["covers"]


def test_unresolved_boxes_do_not_issue_revision_and_affinity_is_required():
    c, s, t = _case(0.06)
    assessment = check(c, s, t)
    assert assessment["action"] == "no_exclusion"
    (p,) = assessment["comparisons"]
    assert p["covers"][-1]["unresolved_example"] and "waveform_floor" not in p
    s["formula"]["equations"]["z"] += "+v*z"
    assert check(c, s, t)["comparisons"][0]["status"] == "unsupported"


@pytest.mark.parametrize("cause", ["grid", "auxiliary", "sign", "tail"])
def test_invalid_pair_abstains(cause):
    c, s, t = _case()
    if cause == "grid":
        for r in t:
            r["time"][2] += 1e-12
    if cause == "auxiliary":
        t[1]["auxiliaries"]["w"][30] += 1e-12
    if cause == "sign":
        t[1]["inputs"]["v"][11] = -0.1
    if cause == "tail":
        for r in t:
            r["auxiliaries"]["w"][-2] = 10
    result = check(c, s, t)
    assert result["action"] == "no_exclusion"
    assert result["comparisons"][0]["status"] == "inconclusive"


def test_changed_reference_and_non_training_data_are_rejected():
    c, s, t = _case()
    r = _report(c, s, t)
    t[0]["targets"]["y"][7] += 1e-8
    with pytest.raises(ValueError, match="reference"):
        diagnostic.assess(c, s, t, r)
    t[0]["trajectory_id"] = "test_1"
    with pytest.raises(ValueError, match="train"):
        diagnostic.assess(c, s, t, r)


def test_exact_contrast_can_represent_low_bits_beyond_binary64():
    tiny = Fraction(1, 2**65)
    assert _vector([1 - tiny, 1 + tiny]) == (2**65 - 1, 2**65 + 1)
    with pytest.raises(ValueError, match="rational"):
        _vector([Fraction(1, 2), Fraction(1, 3)])


def test_control_impossible_alone_does_not_suggest_splitting_input():
    c, s, t = _case()
    for row in t:
        row["targets"]["y"] = [v + (-1) ** i for i, v in enumerate(row["targets"]["y"])]
    result = check(c, s, t)
    (item,) = result["comparisons"]
    assert result["action"] == "review_control"
    assert item["status"] == "control_excluded" and "waveform_floor" not in item
    assert item["covers"][0]["leaves"]["response"] == 0
