"""Preparation rules are conditional and work for arbitrary channel labels."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.model_discovery import measurement_review
from scripts.model_discovery import preparation as p
from tests.test_model_discovery_units import panel


def design(rows):
    return p.design(
        [f"s{k}" for k in range(len(rows[0]))], [str(i) for i in range(len(rows))], rows
    )


@pytest.mark.parametrize("shape", [(4, 3), (3, 9), (1, 1), (2, 2), (8, 5)])
def test_any_reported_mixing_preserves_preparation_and_design_is_minimal(shape):
    raw = np.random.default_rng(19).integers(-5, 7, shape)
    if shape[1] > 2:
        raw[:, 1] = raw[:, 0] - 2 * raw[:, 2] + 1
        raw[:, 0] = raw[:, 2] + 6
    report = design(raw.tolist())
    expected = 0 if len(raw) == 1 else np.linalg.matrix_rank(raw[1:] - raw[0])
    assert report["rank"] == expected
    assert len(report["witness"]) == expected + 1
    assert report["minimum_additional_starts_for_full_rank"] == shape[1] - expected
    for vector in report["permitted_target_mixing_basis"]:
        assert (
            len(
                {
                    sum(Fraction(v) * x for v, x in zip(vector, r, strict=True))
                    for r in raw.tolist()
                }
            )
            == 1
        )
    result = raw.tolist()
    for key in report["vary_individually_if_feasible"]:
        row = raw[0].copy()
        row[report["targets"].index(key)] += 1
        result.append(row.tolist())
        assert design(result)["rank"] == expected + len(result) - len(raw)
    assert not design(result)["permitted_target_mixing_basis"]


def test_collinear_starts_and_exact_input_assumption():
    check = design([[2, 4], [3, 6], [1, 2]])
    assert check["permitted_target_mixing_basis"] == [["-2", "1"]]
    assert check["vary_individually_if_feasible"] == ["s1"]
    exact = design([[1.0], [float(np.nextafter(1.0, 2.0))]])
    assert exact["rank"] == 1
    assert "exact_observed_starts" in exact["assumption"]
    for bad in ([[True]], [["1"]], [[float("inf")]], [[1], [1, 2]]):
        with pytest.raises(ValueError):
            design(bad)
    with pytest.raises(ValueError, match="Shared"):
        p.assess(
            SimpleNamespace(
                brief=SimpleNamespace(task=SimpleNamespace(initialization="estimated"))
            )
        )


def test_one_participant_is_insufficient_if_another_state_can_be_mixed_in():
    sample = panel()
    model = sample["models"]["g"]
    full = design([[0], [1]])
    same = design([[0], [0]])

    def check(d):
        return p.extend(d, sample, model, measurement_review.compare(sample, "g", {}))

    assert check(full)["status"] == "need_one_hidden_coordinate"
    for frame in ["primary", "refined"]:
        del model[frame]["coordinates"]["b"]
    assert check(full)["status"] == "hidden_start_not_shared"
    for frame in ["primary", "refined"]:
        model[frame]["coordinates"]["a"] = [1, 3, 1, 3]
    assert check(same)["status"] == "target_mixing_open"
    result = check(full)
    assert result["status"] == "order_bound_extends"
    assert result["lower_bounds"].keys() == {"alpha"}
    assert result["lower_bounds"]["alpha"]["fixed"]["error"] == 1
    assert not p.extend(full, sample, model, {"status": "unavailable"}).get(
        "lower_bounds"
    )
