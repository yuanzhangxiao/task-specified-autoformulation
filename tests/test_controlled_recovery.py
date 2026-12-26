"""Training-only matched responses, independent of lexical clues and row order."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from scripts.controlled_recovery import assess, contrasts, project
from scripts.feedback_paths.public import Brief
from tests.test_controlled_recovery_design import event
from tests.test_feedback_paths_campaign import brief
from tests.test_rivals_grammar import problem


def rows():
    a, b = event(), event()
    b["inputs"]["drive"] = [4] * 9
    b["targets"]["position"] = [3] * 9
    return [a, b]


def readings(raw):
    return [deepcopy(r["targets"]) for r in raw]


def check(raw, curves=None):
    out = assess(brief(), raw, readings(raw) if curves is None else curves, "u1", "y1")
    return json.loads(json.dumps(out, allow_nan=False))


def test_an_apparent_return_can_be_entirely_due_to_drift():
    raw = rows()
    ok = check(raw)
    assert ok["status"] == "consistent"
    assert ok["counts"]["supported"] == ok["counts"]["consistent"] == 1
    curves = readings(raw)
    curves[1]["position"] = [3, 3, 3, 3, 2, 1, 1, 1, 1]
    report = check(raw, curves)
    assert report["status"] == "conflict"
    assert report["views"]["absolute"]["reproduced"] == 1
    assert report["views"]["controlled"]["reproduced"] == 0
    assert report["reasons"] == ["predicted_controlled_no_return"]
    p = report["pairs"][0]["predicted"]
    assert p["absolute"]["remaining"] == pytest.approx(1 / 3)
    assert p["control_tail"] == -2 and p["controlled"]["remaining"] == 1
    # An identical failure in the measurements invalidates this diagnostic.
    raw[1]["targets"] = curves[1]
    evidence = check(raw)
    assert evidence["status"] == "unresolved"
    assert evidence["reasons"] == ["observed_controlled_no_return"]
    assert contrasts(brief(), raw, "u1", "y1") == []


def test_a_relative_return_alone_does_not_satisfy_absolute_recovery():
    raw = rows()
    curves = readings(raw)
    curves[0]["position"] = [3, 3, 4, 6, 6, 6, 6, 3, 3]
    curves[1]["position"] = [3, 3, 3, 3, 4, 5, 5, 5, 5]
    out = check(raw, curves)
    assert out["status"] == "conflict"
    assert out["reasons"] == ["predicted_absolute_no_return"]
    assert out["views"]["controlled"]["reproduced"] == 1


@pytest.mark.parametrize(
    ("trial", "reason"),
    [
        ([3] * 9, "absolute_flat"),
        ([3, 3, 2, 0, 1, 2, 2, 3, 3], "absolute_opposite_direction"),
        ([3, 3, 3, 6, 0, 4, 4, 3, 3], "absolute_ambiguous_direction"),
        ([3, 3, 3, 4, 5, 6, 6, 3, 3], "absolute_no_return"),
        ([3, 3, 10, 4, 4, 4, 4, 3, 3], "absolute_no_return"),
        ([3, 2, 4, 6, 5, 4, 4, 3, 3], "different_pre_step_history"),
    ],
)
def test_sign_peak_ties_prefix_and_no_credit_from_ramp_or_release(trial, reason):
    raw = rows()
    y = readings(raw)
    y[0]["position"] = trial
    report = check(raw, y)
    assert report["status"] == "conflict"
    assert f"predicted_{reason}" in report["reasons"]


def test_ambiguous_and_discordant_observations_abstain():
    raw = rows()
    raw[0]["targets"]["position"] = [3, 3, 3, 6, 0, 4, 4, 3, 3]
    assert "observed_absolute_ambiguous_direction" in check(raw)["reasons"]
    raw = rows()
    raw[1]["targets"]["position"] = [3, 3, 5, 9, 7, 5, 5, 3, 3]
    out = check(raw)
    assert out["status"] == "unresolved"
    assert out["reasons"] == ["observed_discordant_directions"]


def test_no_usable_design_and_incompatible_preparation_are_explicit():
    raw = rows()
    assert check([])["reasons"] == ["no_sustained_step"]
    assert check(raw[:1])["reasons"] == ["no_exact_control"]
    assert check(raw[1:])["status"] == "unresolved"
    unknown = replace(
        brief(),
        task=brief().task.model_copy(update={"initialization": "observed_initial"}),
    )
    assert assess(unknown, raw, readings(raw), "u1", "y1")["reasons"] == [
        "shared_preparation_not_declared"
    ]
    assert contrasts(unknown, raw, "u1", "y1") == []
    with pytest.raises(ValueError, match="role alias"):
        assess(brief(), raw, readings(raw), "drive", "position")
    with pytest.raises(ValueError, match="one curve"):
        check(raw, readings(raw[:1]))
    with pytest.raises(ValueError, match="fitted curves"):
        assess(brief(), raw, None, "u1", "y1")


def test_exact_control_checks_every_time_knot_start_and_input():
    for field in ("target", "input", "auxiliary", "time"):
        raw = rows()
        b = raw[1]
        v, i = {
            "target": (b["targets"]["position"], 0),
            "input": (b["inputs"]["drive"], 5),
            "auxiliary": (b["auxiliaries"]["load"], 4),
            "time": (b["time"], 3),
        }[field]
        v[i] = np.nextafter(float(v[i]), 100.0)
        out = check(raw)
        assert out["status"] == "unresolved"
        assert out["counts"]["matched_steps"] == 0
        assert out["counts"]["unmatched"] >= 1


def test_multiplicity_and_unmatched_steps_are_not_silently_dropped():
    raw = rows()
    raw.append(deepcopy(raw[1]))
    report = check(raw)
    assert report["counts"]["pairs"] == 2
    assert report["counts"]["matched_steps"] == 1
    pairs = contrasts(brief(), raw, "u1", "y1")
    assert [r["weight"] for r in pairs] == [0.5, 0.5]
    extra = event()
    extra["targets"]["position"][0] = 5
    raw.append(extra)
    assert check(raw)["status"] == "unresolved"
    curves = readings(raw)
    curves[2]["position"] = [3, 3, 3, 3, 2, 1, 1, 3, 3]
    result = check(raw, curves)
    assert result["status"] == "conflict"
    assert result["counts"]["consistent"] == result["counts"]["conflict"] == 1


def test_input_permutation_output_rescaling_time_units_and_no_identifiers():
    task = problem(
        ["basis", "gate"],
        ["bar", "level"],
        [{"source": "gate", "target": "level", "kind": "path"}],
    )
    packet = Brief("A sustained forcing change should be compensated.", task)
    raw = [
        {
            "time": [100 - 0.75 * (10 - t) for t in r["time"]],
            "inputs": {
                "basis": [17] * 9,
                "gate": [1 - 2 * x for x in r["inputs"]["drive"]],
            },
            "targets": {
                "level": [21 - 3 * y for y in r["targets"]["position"]],
                "bar": [5] * 9,
            },
            "trajectory_id": "unused",
        }
        for r in reversed(rows())
    ]
    out = assess(packet, raw, readings(raw), "u2", "y2")
    assert out["status"] == "consistent"
    (p,) = contrasts(packet, raw, "u2", "y2")
    assert (p["on"], p["off"], p["step"]) == (1, 0, -4)
    assert p["controlled"]["direction"] == -1
    assert p["absolute"]["remaining"] == pytest.approx(1 / 3)
    raw[1]["targets"]["bar"][0] = 6
    assert not contrasts(packet, raw, "u2", "y2")


def test_fixed_training_points_are_linear_in_levels_and_sensitivities():
    raw = rows()
    raw[1]["targets"]["position"] = [3, 3, 3, 5, 2, 3, 3, 3, 3]
    (p,) = contrasts(brief(), raw, "u1", "y1")
    assert p["absolute"]["peak"] == 3
    assert p["controlled"]["peak"] == 4
    x = np.array([r["targets"]["position"] for r in raw], dtype=float)
    tangent = np.random.default_rng(1).normal(size=(*x.shape, 2))
    tangent[:, 0] = 0.0
    for mode in ("absolute", "controlled"):
        assert project(p, x.tolist(), mode) == (p[mode]["height"], p[mode]["tail"])
        grad = np.array(project(p, tangent, mode))
        np.testing.assert_array_equal(grad, project(p, tangent.tolist(), mode))
        for j in range(2):
            pert = 1e-5 * tangent[:, :, j]
            diff = np.subtract(project(p, x + pert, mode), project(p, x - pert, mode))
            np.testing.assert_allclose(grad[:, j], diff / (2e-5), atol=1e-9)
    with pytest.raises(ValueError, match="absolute or controlled"):
        project(p, x, "other")


def test_hard_decision_allows_changed_peak_time_but_projection_is_fixed():
    raw = rows()
    curves = readings(raw)
    curves[0]["position"] = [3, 3, 3, 4, 4, 7, 4, 4, 4]
    out = check(raw, curves)
    assert out["status"] == "consistent"
    assert out["pairs"][0]["predicted"]["absolute"]["peak"] == 5
    (p,) = contrasts(brief(), raw, "u1", "y1")
    assert project(p, [r["position"] for r in curves], "absolute") == (1, 1)
