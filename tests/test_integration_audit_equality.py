"""The audit is independent of the numerical search."""

import math

import numpy as np
import pytest

from scripts.integration_audit.equality import Block, blocks, noise_example, projection


def row(out, force, start=1.0):
    return {
        "targets": {"pos": [start, *out]},
        "time": list(range(len(out) + 1)),
        "covariates": {},
        "inputs": {"turn": [0] * (len(out) + 1)},
        "auxiliaries": {"aux": force},
    }


def test_history_includes_start_and_all_linear_knots():
    rows = [
        row([0, 1], [0, 1, 0]),
        row([2, 4], [0, -1, 0]),
        row([20, 20], [0, 1, 0], 2),
    ]
    omit = blocks(rows, "pos", {"turn"}, {"aux", "turn"})
    result = projection(omit, 2)
    assert result["df"] == 2 and result["peak_sd"] == 1.5
    assert result["bound"] == pytest.approx((4 + 9) / 2 / 6 / 4)
    assert result["between"] == pytest.approx(result["bound"])
    assert blocks(rows, "pos", {"aux"}, {"aux", "turn"}) == []
    assert result == projection(
        blocks(list(reversed(rows)), "pos", set(), {"aux", "turn"}), 2
    )


def test_replicate_only_disagreement_cannot_identify_a_signal():
    rows = [row([1], [0, 1]), row([3], [0, 1])]
    groups = blocks(rows, "pos", set(), {"aux", "turn"})
    assert projection(groups, 1) == {
        "groups": 1,
        "df": 0,
        "bound": 1,
        "between": 0,
        "peak_sd": 2,
    }
    assert noise_example(groups, 1)["status"] == "no_independent_contrast"


def test_nested_projection_for_unbalanced_schedules():
    rows = [row([1], [0, 0]), row([3, 0], [0, 0, 1]), row([5, 1], [0, 1, 1])]
    visible = blocks(rows, "pos", set(), {"aux"})
    full = blocks(rows, "pos", {"aux"}, {"aux"})
    a, b = projection(visible, 1.5), projection(full, 1.5)
    assert a["between"] == pytest.approx(a["bound"] - b["bound"])
    assert a["df"] == 2
    assert a["bound"] > b["bound"] > 0


def test_known_sd_means_and_prior_sensitivity():
    groups = [Block((0, 4), (1 / 3, 2 / 3), (0, 1))]
    a = noise_example(groups, 2)
    assert a["statistic"] == pytest.approx(2)
    assert a["null_tail"] == pytest.approx(math.erfc(1))
    assert a["log_bf10"] == pytest.approx((1 - math.log(2)) / 2)
    b = noise_example(groups, 2, prior_effect=0.01)
    assert b["null_tail"] == a["null_tail"] and b["posterior_contrast"] < 0.02
    c = noise_example([Block((0, 0, 2, 2), (1, 1, 1, 1), (0, 0, 1, 1))], 1)
    assert c["df"] == 1 and c["statistic"] == 4


def test_fixed_design_gaussian_reference_and_known_dependence_failure():
    # Pseudoreplicating the same pair collapses the nominal independence.
    rng = np.random.default_rng(184)
    differences = rng.normal(size=(10000, 2, 2)).dot([1, -1])
    raw = np.square(differences).sum(axis=1) / 2
    assert abs(np.mean(raw > -2 * np.log(0.05)) - 0.05) < 0.01
    correlated = np.square(differences[:, 0])
    assert np.mean(correlated > -2 * np.log(0.05)) > 0.07


@pytest.mark.parametrize("bad", [0, -1, math.inf, math.nan])
def test_fail_closed(bad):
    with pytest.raises(ValueError):
        noise_example([], bad)
    with pytest.raises(ValueError):
        projection([], bad)
    with pytest.raises(ValueError):
        Block((1, 2), (1, bad), (0, 1))


def test_bad_design_or_missing_data():
    with pytest.raises(ValueError):
        blocks([row([1], [0])], "pos", set(), {"aux"})
    with pytest.raises(ValueError):
        blocks([row([1], [0, 1])], "pos", {"aux"}, set())
    with pytest.raises(ValueError):
        blocks([row([1], [0, math.nan])], "pos", set(), {"aux"})
