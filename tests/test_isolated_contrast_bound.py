"""A single active event must carry the remaining signed contrast."""

from fractions import Fraction

import pytest

from autoformalism.research.isolated_contrast_bound import single_active_bounds


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("weight", [-2, 2])
def test_solve_for_one_output_preserves_sign_and_relaxes_the_threshold(sign, weight):
    # sign * (weight * movable - 3) >= 4. Values during the rest of the
    # trajectory and the movable baseline forecast cannot affect the bound.
    b = {
        "weights": {"train_a": str(weight), "train_b": "-1", "train_c": "0"},
        "index": 1,
        "sign": sign,
        "minimum_change": 4,
    }
    fixed = {"train_a": [0, 200], "train_b": [0, 3], "train_c": [0, 400]}
    exact = Fraction(4 * sign + 3, weight)
    lower = sign * weight > 0
    obs = float(exact) + (-2 if lower else 2)
    y = fixed | {"train_a": [0, obs]}
    (row,) = single_active_bounds([b], {"train_a", "train_c"}, y, fixed, tolerance=0.1)
    assert row["active_members"] == ["train_a"]
    assert row["direction"] == ("at_least" if lower else "at_most")
    assert row["baseline"] == 200 and row["observed"] == obs
    assert row["error_lower_bound"] == pytest.approx(1.95)
    assert row["threshold"] == pytest.approx(float(exact) + (-0.05 if lower else 0.05))
    # A sample on the admissible side gives no forced pointwise error.
    y["train_a"] = [0, float(exact) + (1 if lower else -1)]
    assert single_active_bounds([b], {"train_a"}, y, fixed)[0]["error_lower_bound"] == 0


def test_multiple_or_no_reachable_members_do_not_yield_single_output_claims():
    data = {"train_a": [0], "train_b": [1]}
    b = {
        "weights": {"train_a": "1", "train_b": "-1/2"},
        "index": 0,
        "sign": -1,
        "minimum_change": 0.25,
    }
    for active in [set(), set(data)]:
        (row,) = single_active_bounds([b], active, data, data)
        assert row["status"] == "requires_one_active_member"
        assert "error_lower_bound" not in row
    with pytest.raises(ValueError, match="fitting"):
        single_active_bounds([b], {"val_000"}, data, data)
    with pytest.raises(ValueError, match="sample"):
        single_active_bounds([b | {"index": 1}], set(), data, data)
    with pytest.raises(ValueError, match="contrast"):
        single_active_bounds([b | {"weights": {"train_a": 0}}], set(), data, data)
