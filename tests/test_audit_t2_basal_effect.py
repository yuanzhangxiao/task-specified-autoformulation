import pytest

from scripts.audit_t2_basal_effect import floor_witness, matched_endpoints


def test_basal_floor_applies_with_varying_stimulation_and_respects_initial_value():
    witness = floor_witness([0, 7, 30], [26, 19, 24], 25)
    assert witness["error_lower_bound"] == 6
    assert witness["time_min"] == 7
    assert floor_witness([0, 12], [20, 21], 25)["error_lower_bound"] == 0
    with pytest.raises(ValueError, match="trajectory"):
        floor_witness([0, 0], [22, 11], 25)


def test_paired_coefficient_swap_keeps_level_and_measured_initials():
    parent = {
        "family": "recovery",
        "fit_ids": ["train_001"],
        "normalizers": {},
        "scales": {},
        "substeps": 2,
        "parameters": {"gain": 3.0},
    }
    basal = parent | {"family": "basal", "basal_level": 25, "parameters": {"gain": 4.0}}
    counterfactual = matched_endpoints(parent, basal)["basal_fixed"]
    assert counterfactual["parameters"] == {"gain": 3.0}
    assert counterfactual["basal_level"] == 25
    with pytest.raises(ValueError, match="calibration"):
        matched_endpoints(parent, basal | {"fit_ids": ["train_002"]})
