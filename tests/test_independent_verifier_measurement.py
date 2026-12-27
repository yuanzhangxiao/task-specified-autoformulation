"""Conditions for interpreting recovery with exact or noisy scheduled observations."""

from dataclasses import replace
from statistics import NormalDist

import numpy as np
import pytest

from scripts.controlled_recovery.design import Step
from scripts.independent_verifier import measurement as m
from scripts.independent_verifier.training import Training
from tests.test_controlled_recovery import rows
from tests.test_feedback_paths_campaign import brief


def law():
    return {
        "protocol": "measured-targets-v1",
        "exact": [
            "starts",
            "time",
            "external_inputs",
            "auxiliaries",
            "fixed_covariates",
        ],
        "post_start_errors": "independent_centered_gaussian",
        "clipping": False,
        "target_sd": {"arbitrary": 0.02},
    }


def test_known_error_and_global_cutoff():
    assert m.noise(law(), "arbitrary") == 0.02
    assert m.critical(0) == 0
    assert m.critical(1) == pytest.approx(1.95996398454)
    n = 91_912
    assert 2 * n * NormalDist().cdf(-m.critical(n)) == pytest.approx(0.05)
    for bad in [
        {"exact": ["starts"]},
        {"clipping": True},
        {"post_start_errors": "correlated"},
        {"post_start_errors": "none"},
        {"target_sd": {}},
        {"target_sd": {"arbitrary": -1}},
        {"target_sd": {"arbitrary": float("nan")}},
    ]:
        with pytest.raises(ValueError):
            m.noise(law() | bad, "arbitrary")
    with pytest.raises(ValueError):
        m.critical(-1)


def test_held_series_requires_a_dominant_direction_and_a_distinct_return():
    for sign in (1, -1):
        assert m.direction(sign * np.array([0.5, 3, 1]), 0.9) == sign
    assert m.direction(np.array([2.0, 1.0]), 0.5) == 0
    assert m.direction(np.array([4.0, -3.9, 1]), 0.1) == 0
    assert m.direction(np.array([1.0]), 0) == 0
    with pytest.raises(ValueError):
        m.direction(np.array([np.inf, 1]), 0)


def test_both_views_and_prefix_must_be_compatible():
    pair = m.Pair.restrict(Step(0, 1, 2, 5, 10), 1, np.ones(6, dtype=bool))
    y = np.array([[0.0, 0.1, 2, 8, 4, 0], [0.0, 0, 0, 0, 0, 0]])
    assert pair.count == 9
    assert m.check(pair, y, 0, 0)["established"] == 0
    assert m.check(pair, y, 0.1, 3)["established"] == 1
    y[1] = y[0]
    got = m.check(pair, y, 0.1, 3)
    assert got["absolute"] == 1 and got["controlled"] == got["established"] == 0
    y[1, 0] = 1
    with pytest.raises(ValueError, match="initial"):
        m.check(pair, y, 0.1, 3)


def test_inputs_use_full_clock_and_unobserved_knots_are_never_evidence():
    raw = rows()
    for i, r in enumerate(raw):
        r["trajectory_id"] = f"train_{i}"
        r["covariates"] = {}
        r["observed"] = [True, False, True, False, True, False, True, False, True]
        r["targets"]["position"] = r["targets"]["position"][::2]
    t = Training.prepare(brief(), raw)
    pairs, excluded = m.matched(t, "u1")
    assert excluded == [{"on": 1, "reason": "constant"}]
    assert len(pairs) == 1 and pairs[0].held == (4, 6) and pairs[0].prefix == (0,)
    y = np.array(
        [
            [3.0, np.nan, 4, np.nan, 6, np.nan, 3, np.nan, 3],
            [3.0, np.nan, 3, np.nan, 3, np.nan, 3, np.nan, 3],
        ]
    )
    assert pairs[0].count == 4 and m.check(pairs[0], y, 0, 0)["established"] == 1
    assert m.check(pairs[0], y, 1, 2)["established"] == 0
    with pytest.raises(ValueError, match="calibration"):
        m.check(pairs[0], y, 0.1, 0)
    assert not m.matched(t, "missing")[0]
    changed = replace(
        t.brief, task=t.brief.task.model_copy(update={"initialization": "other"})
    )
    assert not m.matched(replace(t, brief=changed), "u1")[0]
