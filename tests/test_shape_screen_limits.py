"""A one-term fit can protect successful comparisons before simulation."""

import numpy as np
import pytest

from scripts.shape_screen import (
    bindings,
    compare,
    diagnose,
    limits,
    protected,
    response,
    tandem,
)


def test_projection_is_nearest_feasible_gain_in_either_direction():
    trial = np.array([4.0, 4, -4, -0.5, 0.3, 1])
    residual = np.array([1.0, -1])
    v = np.array([[2.0, 0, 0, 0, 0, 1], [0, 0, 2, 2, 1, 1]])
    result = limits.clip(trial, residual, v)
    np.testing.assert_allclose(result, [1, 4, -1, -0.5, 0, 0])
    np.testing.assert_array_equal(trial, [4, 4, -4, -0.5, 0.3, 1])
    for i, x in enumerate(v.T):
        assert np.linalg.norm(residual - x * result[i]) <= np.linalg.norm(residual)
    with pytest.raises(ValueError):
        limits.clip(trial, residual * np.nan, v)
    with pytest.raises(ValueError):
        limits.clip(trial, residual, v[:, :-1])


def test_constraints_cover_both_amplitude_and_whole_response():
    # Raising the difference helps one sample, but worsens its mean squared error.
    errors = [np.array([[0.0], [1], [-3]]), np.zeros((3, 1))]
    changes = [np.ones((3, 1, 1)), np.zeros((3, 1, 1))]
    pair = limits.Pair(0, 1, 0, 1, 1)
    for gain in [-0.5, 0.5]:
        assert pair.constrain([gain], errors, changes)[0] == 0


def test_unrestricted_case_matches_existing_score_and_reselects_if_blocked():
    errs = [np.array([[0.0], [v]]) for v in (2.0, 1, 2, 2)]
    changes = [np.array([[[0.0, 0]], [[v, 1]]]) for v in (1.0, 1.1, 2, 2)]
    sd = np.ones(1)
    base = limits.nominate(errs, changes, sd, [])
    assert base["index"] == 0
    other = bindings.nomination(
        diagnose._weight([x[:, :, None] for x in errs], sd).ravel(),
        diagnose._weight(changes, sd),
        (1, 1, 1, 1),
        ["a", "b"],
    )
    for k in ("gain", "index", "residual_score"):
        assert base[k] == pytest.approx(other[k])
    pair = limits.Pair(0, 1, 0, 1, 1)
    guarded = limits.nominate(errs, changes, sd, [pair])
    assert guarded["index"] == 1 and guarded["blocked"] == 1
    assert guarded["gain"] == 1.75
    none = limits.nominate(errs, [x[:, :, :1] for x in changes], sd, [pair])
    assert none["index"] is None


def test_omitted_response_never_restricts_its_own_fold():
    errs = [np.array([[0.0], [x]]) for x in (1.1, 1, 3)]
    v = [np.array([[[0.0]], [[x]]]) for x in (1.0, 0.0, 1.0)]
    out = limits.nominate(errs, v, np.ones(1), [limits.Pair(0, 1, 0, 1, 1)])
    # The first fold permits gain 3, despite the two-event bound of 0.2.
    assert out["gain"] == pytest.approx(0.2)
    assert out["shortened"] == 1
    assert out["residual_score"] == pytest.approx(((1.1 - 3) ** 2 + 1 + 2.8**2) / 3)


def test_reconstructs_only_adequate_mandatory_pairs():
    rows = [
        {
            "trajectory_id": str(i),
            "time": [0, 1, 2],
            "targets": {"t": [0, 3 * i, -5 * i]},
        }
        for i in (0, 1)
    ]
    row = {
        "target": "t",
        "mandatory": True,
        "adequate": True,
        "informative": True,
        "on": "1",
        "off": "0",
        "start": 1,
        "peak_time": 2,
        "observed": -5.0,
    }
    out = limits.resolve(rows, ["t"], [row, row | {"mandatory": False}])
    assert out == [limits.Pair(1, 0, 0, 1, 2)]
    with pytest.raises(ValueError, match="extremum"):
        limits.resolve(rows, ["t"], [row | {"peak_time": 1}])


def test_exact_nonlinear_replay_can_veto_an_edit_inside_the_old_band(monkeypatch):
    from tests.test_shape_screen_response import example

    def case(pred, rmse):
        entry = example(pred, rmse)
        entry["pairs"][0]["mandatory"] = True
        return entry

    monkeypatch.setattr(response, "_pairs", lambda box, spec, n: case(*spec))
    baseline = [case(9.95, 0.8), case(9.96, 0.8)]
    assert protected.recheck({}, baseline, (9.99, 0.7), 2)["preserved"]
    worse = protected.recheck({}, baseline, (8.5, 0.7), 2)
    assert worse["protected"][0]["still_adequate"] and not worse["preserved"]
    assert not protected.recheck({}, baseline, (9.99, 1), 2)["preserved"]
    with pytest.raises(ValueError, match="Missing protected response"):
        monkeypatch.setattr(response, "_pairs", lambda *a: example(9.5, 0.3))
        protected.recheck({}, [example(9.5, 0.6)] * 2, {}, 2)


def test_two_additions_can_preserve_the_difference_when_each_fails_alone():
    errors = [np.array([[0.0], [0.0], [1.0]])] + [np.zeros((3, 1))] * 2
    jac = [np.zeros((3, 1, 2)) for _ in range(3)]
    jac[0][1:, 0, :] = [[1, 2], [1, 0]]
    pairs = [limits.Pair(0, 1, 0, 1, 1)]
    sd = np.ones(1)
    assert limits.nominate(errors, jac, sd, pairs)["index"] is None
    plan = tandem.nominate(errors, jac, sd, pairs)
    assert plan["examined"] == plan["useful"] == 1
    np.testing.assert_allclose(plan["best"]["gains"], [1, -0.5])
    assert plan["best"]["reduction"] == pytest.approx(1 / 6)
    # An independent second peak makes this pair unusable.
    pairs.append(limits.Pair(0, 2, 0, 1, 2))
    assert tandem.nominate(errors, jac, sd, pairs)["best"] is None
    with pytest.raises(ValueError):
        tandem.nominate(errors, jac, sd, [])


def test_two_additions_cannot_spend_error_on_the_remainder_of_a_response():
    errors = [np.zeros((3, 1)), np.zeros((3, 1)), np.array([[0.0], [0.0], [1.0]])]
    jac = [np.zeros((3, 1, 2)) for _ in range(3)]
    jac[0][1:, 0, :] = [[1, 1], [1, 0]]
    jac[2][2, 0, 0] = 1
    item = tandem.nominate(errors, jac, np.ones(1), [limits.Pair(0, 1, 0, 1, 1)])
    assert item["eligible"] == 1 and item["best"] is None


def test_comparison_uses_the_observed_peak_and_checks_the_pair():
    rows = [
        {"trajectory_id": str(i), "time": [0, 1, 2], "targets": {"a": [0, i, 4 * i]}}
        for i in [0, 1]
    ]
    data = {
        "0": {"loss": 0.1, "pred": {"a": [0.0, 0.0, 0.0]}},
        "1": {"loss": 0.3, "pred": {"a": [0.0, 3.0, 2.0]}},
    }
    ref = {
        "off": "0",
        "on": "1",
        "target": "a",
        "peak_time": 2,
        "start": 1,
        "observed": 4,
    }
    out = compare.summarize({"rows": rows}, ref, {"Parent": data})["models"]["Parent"]
    assert out["peak"] == 2 and out["rmse"] == 2
    assert out["nmse"] == 0.2
    with pytest.raises(ValueError, match="protected comparison"):
        compare.summarize({"rows": rows}, ref | {"peak_time": 1}, {"Parent": data})
