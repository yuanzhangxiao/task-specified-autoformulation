"""Do not reward ambiguity or exploit the labels of simulated inputs."""

import numpy as np
import pytest

from scripts.shape_arguments import panel, screen, stress


def test_rank_accounts_for_denominator_and_ambiguity():
    good = {
        "resolved": True,
        "pair": ["b", "a"],
        "ranking": [{"template": screen.RATIOS[1], "score": 0.99}],
    }
    other = {**good, "pair": ["c", "a"]}
    result = stress.check([good], ("a", "b"), screen.RATIOS[0])
    assert result["first"] and result["unique_pair"]
    tied = stress.check([other, good], ("a", "b"), screen.RATIOS[0])
    assert tied["tied"] and not tied["first"] and not tied["unique_pair"]
    assert tied["top_two"]
    assert not stress.check(
        [other, good, {**good, "pair": ["c", "b"]}], ("a", "b"), screen.RATIOS[0]
    )["top_two"]
    assert not stress.check([other], ("a", "b"), screen.RATIOS[0])["top_two"]


def test_noise_is_paired_and_confounded_driver_cannot_win_alone():
    raw = panel.simulate(0)

    def build(k):
        rows, _, _ = stress.signals(raw, 0, k)
        return np.array([r["targets"]["response"] for r in rows])

    exact = build("clean")
    np.testing.assert_allclose(
        5 * (build("noise_1pct") - exact), build("noise_5pct") - exact, atol=1e-14
    )
    with pytest.raises(ValueError):
        build("typo")
    assert not stress.one(0, "copy")["unique_pair"]


def test_weak_interventions_recompute_outputs_and_keep_the_original_inputs():
    row = panel.simulate(0)[0]
    weak = stress.interventions(0, "weak_noise_5pct")[0]
    close = stress.interventions(0, "correlated")[0]
    assert not np.allclose(weak["targets"]["y"], row["targets"]["y"])
    assert not np.allclose(close["targets"]["y"], row["targets"]["y"])
    assert np.max(np.abs(weak["inputs"]["u"])) == pytest.approx(0.15)
    assert close["inputs"]["u"] == row["inputs"]["u"]
    assert stress.interventions(0, "clean")[0] == row
