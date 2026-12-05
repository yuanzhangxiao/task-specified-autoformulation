"""Check the constant-input witnesses against a separate pairwise oracle."""

from fractions import Fraction
from itertools import combinations
from random import Random

import numpy as np
import pytest

from autoformalism.research.constant_input_turns import constant_input_turns


def row(values, **supplied):
    return {
        "id": "train_example",
        "time": list(range(len(values))),
        "targets": {"x": values},
        "supplied": supplied,
    }


def check(*rows, **kwargs):
    args = {
        "supplied_names": list(rows[0]["supplied"]),
        "interpolation": "continuous_piecewise_linear",
        "exact_observations": True,
    }
    return constant_input_turns(rows, "x", **(args | kwargs))


def test_rank_both_orientations_and_do_not_pool_different_holds():
    event = row(
        [1, 5, 3, 0, 6, 6, 2, 8, 1],
        a=[1] * 9,
        b=[4] * 4 + [6] * 5,
    )
    result = check(event | {"id": "train_b"}, event | {"id": "train_a"})
    assert result["status"] == "material_turn"
    assert result["holds_examined"] == 4
    assert result["max_error_lower_bound"] == 3
    witnesses = result["witnesses"]
    assert [(w["event"], w["interval_indices"]) for w in witnesses] == [
        ("train_a", [4, 8]),
        ("train_b", [4, 8]),
        ("train_a", [0, 3]),
        ("train_b", [0, 3]),
    ]
    assert witnesses[0]["rise"]["indices"] == [6, 7]
    assert witnesses[0]["fall"]["values"] == [8, 1]
    assert witnesses[0]["input_values"] == {"a": 1, "b": 6}
    assert check(event, min_uniform_error=3)["trigger"] is False
    assert check(event, min_uniform_error=2)["trigger"] is True


def test_hold_including_input_corner_uses_only_its_constant_interior():
    event = row([0, 10, 25, 8, 1, 12], a=[0, 1, 1, 1, 2, 3])
    result = check(event)
    assert result["holds_examined"] == 1
    (witness,) = result["witnesses"]
    assert witness["interval_indices"] == [1, 3]
    assert witness["rise"]["times"] == [1, 2]
    assert witness["fall"]["times"] == [2, 3]
    assert result["max_error_lower_bound"] == 7.5


def test_no_spurious_proof_for_varying_inputs_or_on_reconvergence():
    event = row(
        [2, 7, -4, -4, 10],
        a=[0, 0, 0, 0, 0],
        b=[1.0, 1.0, np.nextafter(1.0, 2), 1.0, 1.0],
    )
    result = check(event)
    assert result["holds_examined"] == 0
    assert not result["trigger"]
    assert result["max_error_lower_bound"] == 0
    with pytest.raises(ValueError, match="exactly the declared"):
        check(event, supplied_names=["a"])


@pytest.mark.parametrize("series", ([1, 3], [1, 2, 2, 5], [5, 4, 0], [1, 1, 1]))
def test_monotone_or_short_holds_supply_no_witness(series):
    assert check(row(series))["witnesses"] == []


def test_agrees_with_all_ordered_pairs_on_random_exact_trajectories():
    random = Random(104)
    for n in range(3, 26):
        y = [random.randint(-10, 15) for i in range(n)]
        changes = [b - a for a, b in combinations(y, 2)]
        exact = min(max(0, max(changes)), max(0, -min(changes))) / 2
        result = check(row(y))
        assert result["max_error_lower_bound"] == exact
        if exact:
            (witness,) = result["witnesses"]
            for name, orientation in (("rise", 1), ("fall", -1)):
                a, b = witness[name]["indices"]
                assert a < b
                assert orientation * (y[b] - y[a]) >= 2 * exact


def test_exact_numbers_and_downward_rounding_near_threshold():
    start = 2**60
    w = check(row([start, start + 3, start]))["witnesses"][0]
    assert w["rise"]["values"] == [start, start + 3]
    assert w["max_error_lower_bound"] == 1.5
    y = [0.01, 0.3, 0.2, 0.01]
    exact = (Fraction(y[1]) - Fraction(y[0])) / 2
    value = check(row(y))["max_error_lower_bound"]
    assert Fraction(value) <= exact <= Fraction(np.nextafter(value, np.inf))


@pytest.mark.parametrize(
    "overrides",
    [
        {"exact_observations": False},
        {"exact_observations": None},
        {"interpolation": "step"},
    ],
)
def test_unknown_noise_or_interpolation_fails_closed(overrides):
    result = check(row([1, 20, 1]), **overrides)
    assert result["status"] == "assumptions_unverified"
    assert result["max_error_lower_bound"] is None
    assert result["witnesses"] == []
    assert not result["trigger"]


@pytest.mark.parametrize(
    ("changes", "overrides", "error"),
    [
        ({"id": "val_x"}, {"exact_observations": None}, "train_"),
        ({"id": "test_x"}, {}, "train_"),
        ({"time": [0, 2, 1]}, {}, "increasing"),
        ({"targets": {"x": [1, 2]}}, {}, "aligned"),
        ({"targets": {}}, {}, "Missing observed"),
        (
            {"supplied": {"u": [0, 0, 0]}},
            {"supplied_names": []},
            "exactly the declared",
        ),
        ({}, {"supplied_names": ["x"]}, "complete supplied"),
        ({}, {"min_uniform_error": -0.1}, "nonnegative"),
        ({}, {"min_uniform_error": np.nan}, "finite"),
        ({}, {"exact_observations": "yes"}, "boolean"),
    ],
)
def test_contract_and_partition_validation(changes, overrides, error):
    with pytest.raises(ValueError, match=error):
        check(row([0, 1, 0]) | changes, **overrides)


def test_duplicate_event_id_rejected():
    with pytest.raises(ValueError, match="distinct"):
        check(row([1, 2, 1]), row([0, 3, 0]))
