"""Controls for dose-balanced shape fitting and original-relative safeguards."""

from dataclasses import replace

import numpy as np
import pytest

from autoformalism.research import multifeature_refit as joint


def example(start=0, offset=0):
    time = np.arange(81 + start, dtype=float)
    t = time - start
    y = 20 + 100 * np.exp(-(((t - 40) / 16) ** 2))
    pred = 20 + 90 * np.exp(-(((t - 36) / 16) ** 2))
    curve = {
        "time": time,
        "trajectory_id": "train_001",
        "observed": {"I": y},
        "predicted": {"I": pred},
    }
    event = {"group_id": "10g", "meal_onset_min": start, "observed_time": 40 + start}
    return joint.Meal.build(curve, event, offset)


def test_shifted_windows_are_post_onset_and_group_mass_is_fixed():
    a = example()
    b = example(start=5, offset=81)
    assert b.section == slice(86, 167) and b.center == 40 and b.allowed == 5
    c = replace(a, group="30g", section=slice(167, 248))
    x = np.zeros((248, 1))
    x[:81, 0] = x[86:167, 0] = np.sin(a.time / 20)
    x[81:86, 0] = 1e8
    x[c.section, 0] = np.cos(a.time / 40)

    def loss(meals):
        return np.mean(joint.residual(meals, x) ** 2)

    assert loss([a, b, c]) == pytest.approx(loss([a, c]))
    assert loss([a, c]) == pytest.approx((loss([a]) + loss([c])) / 2)
    assert loss([a]) == pytest.approx(
        np.mean([np.mean(v**2) for v in a.blocks(x[a.section]).values()])
    )


def test_amplitude_and_timing_are_independent_and_actual_maximum_matters():
    m = example()

    def slack(y):
        return np.array(m.guards((y - m.measured)[:, None], 1.0, True))[:, 0]

    assert min(slack(m.original)) >= 0
    assert min(slack(m.measured)) > 0
    # Correct time, but too low.
    s = slack(0.8 * m.measured)
    assert s[-1] > 0 and min(s[3:5]) < 0
    # Good value at the observed time, but an earlier, even taller spike.
    p = m.measured.copy()
    p[15] = 160.0
    s = slack(p)
    assert s[-1] < 0 and min(s[3:5]) < 0


def test_pre_peak_loss_cannot_hide_in_the_tail():
    m = example()
    err = m.original - m.measured
    edited = err.copy()
    edited[: m.center] *= 1.06
    edited[m.center :] = 0
    s = np.stack(m.guards(edited[:, None], 1.0, False))[:, 0]
    assert s[0] < 0 and s[1] > 0 and s[2] > 0


def test_derivatives_for_window_guards_and_combined_score():
    m = example()
    err = m.original - m.measured
    direction = np.sin(m.time)

    def values(a):
        return np.vstack(
            [joint._square(joint.residual([m], a)), *m.guards(a, 1.0, True)]
        )

    jac = values(np.column_stack((err, direction)))[:, 1]
    plus, minus = (
        values((err + sign * 1e-5 * direction)[:, None])[:, 0] for sign in (1, -1)
    )
    np.testing.assert_allclose(jac, (plus - minus) / 2e-5, atol=1e-7)


def test_insufficient_or_coarsened_windows_fail_closed():
    m = example()
    event = {"group_id": "10g", "meal_onset_min": 0, "observed_time": 40}
    curve = {
        "trajectory_id": m.key,
        "observed": {"I": m.measured},
        "predicted": {"I": m.original},
        "time": m.time,
    }
    with pytest.raises(ValueError, match="one-minute"):
        joint.Meal.build(curve | {"time": 2 * m.time}, event, 0)
    with pytest.raises(ValueError, match="incomplete"):
        joint.Meal.build(curve, event | {"meal_onset_min": 30}, 0)


def test_finer_replay_detects_regression_despite_correct_timing():
    from autoformalism.research.multifeature_assessment import audit

    m = example()

    def check(p):
        rows = [
            {
                "trajectory_id": m.key,
                "time": m.time,
                "observed": {"I": m.measured},
                "predicted": {"I": p},
            }
        ]
        return audit([m], rows, 0.1, 0.1)

    assert not check(m.measured)["issues"]
    result = check(0.8 * m.measured)
    assert "train_001/height" in result["issues"]
    assert "train_001/timing" not in result["issues"]
    tied = m.measured.copy()
    tied[m.center + 1] = tied[m.center]
    assert "train_001/timing" in check(tied)["issues"]
    with pytest.raises(ValueError, match="Changed observation"):
        check(m.measured[:-1])


def test_mixed_starts_and_disjoint_metrics_cannot_qualify():
    from autoformalism.research.multifeature_assessment import recommend

    ok = {"shape": {"issues": [], "shape": 2.0}, "passed": True, "regressions": []}
    veto = ok | {"shape": {"issues": ["train_005/height"], "shape": 1.0}}

    def pair(a, b, stop=True):
        return {"paired_stop": stop, "branches": {"retained": a, "slower": b}}

    assert recommend({"edited-shape": pair(ok, veto)})["action"] == "retain_original"
    assert (
        recommend({"edited-timed": pair(ok, ok, False)})["action"] == "retain_original"
    )
    assert recommend({"edited-timed": pair(ok, ok)})["action"] == "review_edit"
    assert (
        recommend({"edited-timed": pair(ok, ok), "parent-shape": pair(ok, ok)})[
            "action"
        ]
        == "review_refit"
    )
    assert (
        recommend({"edited-shape": pair(ok, ok | {"passed": False})})["choice"] is None
    )


def test_gap_penalty_distinguishes_late_peak_and_tie():
    from scripts.challenge_multifeature_timing import excess

    m = example()
    zero = np.zeros((len(m.time), 1))
    assert excess(m, zero, 1.0)[0] == 0
    zero[-1] = m.measured[m.center] - m.measured[-1]
    assert excess(m, zero, 1.0)[0] == pytest.approx(1e-6)
    zero[-1] += 4.0
    assert excess(m, zero, 1.0)[0] == pytest.approx(4.000001)


def test_old_reference_and_new_start_must_be_disjoint_from_heldout_rows():
    from scripts.run_multifeature_refit import problem

    with pytest.raises(ValueError, match="Different fitting"):
        problem(
            (({}, {}, [{"trajectory_id": "train_999"}]), {"fit_ids": ["train_001"]}),
            "shape",
        )


def test_feedback_uses_observed_clock_and_omits_unresolved_pairs():
    from autoformalism.research.multifeature_assessment import audit
    from scripts.assess_multifeature_refit import _feedback

    m = example()
    pred = np.roll(m.original, -15)
    m = replace(m, original=pred, allowed=10)
    row = {
        "trajectory_id": m.key,
        "time": m.time,
        "observed": {"I": m.measured},
        "predicted": {"I": pred},
    }
    b = {"passed": True, "regressions": [], "shape": audit([m], [row], 0.1, 0.1)}
    record = {"paired_stop": True, "branches": {"retained": b, "slower": b}}
    answer = _feedback({"parent-shape": record})
    detail = answer["verified_pairs"][0]
    assert answer["action"] == "retain_original"
    assert "From minute 20 to 40" in answer["text"]
    assert detail["observed_changes"][0] > 0 > detail["predicted_changes"][0][0]
    assert detail["predicted_changes"][1][1] == pytest.approx(pred[60] - pred[40])
    assert answer["proposal_request"] is None
    modes = {"parent-shape": record, "parent-gap": record}
    assert _feedback(modes)["proposal_request"]["event"] == m.key
    assert _feedback(modes) == _feedback(dict(reversed(modes.items())))
    unsettled = record | {"paired_stop": False}
    assert _feedback(modes | {"edited-shape": unsettled})["proposal_request"] is None
    assert not _feedback({"parent-shape": record | {"paired_stop": False}})[
        "verified_pairs"
    ]


def test_contrast_margin_is_for_optimization_only():
    from scripts.assess_multifeature_refit import POLICY, _contrast_slacks

    signal = np.ones(10)
    delta = np.zeros((10, 1))
    delta[0] = 0.2
    assert list(_contrast_slacks(delta, signal, 0))[1][0] < 0
    delta *= 0.999
    assert min(a[0] for a in _contrast_slacks(delta, signal, 0)) > 0
    assert POLICY["max_relative_peak_error"] == 0.2
    assert POLICY["max_relative_rmse"] == 0.5


def test_reversal_windows_are_paired_and_only_diagnostic():
    from autoformalism.research.multifeature_assessment import excursions

    m = example()
    assert all(a is None for a in excursions(m, m.measured).values())
    pred = m.measured.copy()
    truth = m.measured.copy()
    truth[16] = 70.0
    truth[17] = 4.0
    pred[60] = 12.0
    pred[67] = 95.0
    details = excursions(replace(m, measured=truth), pred)
    drop, rise = details["observed_pre_peak_drop"], details["predicted_rebound"]
    assert drop["minutes"] == [16.0, 17.0]
    assert drop["observed"] == -66 and drop["predicted"] > 0
    assert rise["minutes"] == [60.0, 67.0]
    assert rise["predicted"] == 83 and rise["observed"] < 0
