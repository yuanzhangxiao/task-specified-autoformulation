"""Conditional step responses of the compiled cold ODE, including clamped paths."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from autoformalism.research import fitted_direction_audit as audit
from autoformalism.research import freeze_candidates as equations
from autoformalism.research.pathway_public_contract import load_pathway_contract


def term(kind, channels, gain):
    return {"kind": kind, "channels": channels.split(), "coefficient": gain}


def example():
    model = {
        "targets": ["d", "y"],
        "supplied": ["u", "v"],
        "fitted": True,
        "terms": {"d": [term("level", "v", -1)], "y": [term("level", "u", 2)]},
        "memory": None,
    }
    row = {
        "time": [0.0, 1.0, 2.0],
        "id": "train_001",
        "supplied": {"u": [0.0, 1.0, 2.0], "v": [1.0, 1.0, -2.0]},
        "targets": {"d": [5.0, 0.0, 2.0], "y": [3.0, 4.0, 5.0]},
    }
    rule = {
        "id": "effect",
        "kind": "causal_response",
        "driver": "u",
        "target": "y",
        "public_requirement": "Input increases output.",
        "sign_basis": "Public fixture",
        "expected_sign": 1,
        "readout": "output",
        "interpretation": "Leading response.",
    }
    return model, row, rule


def check(model, row, rule):
    return audit.audit_directions(model, [row], [rule])["findings"][0]


@pytest.mark.parametrize(
    "gain,status", [(2, "pass"), (-2, "fail"), (0, "unresolved"), (1e-12, "unresolved")]
)
def test_direct_effect_and_resolution(gain, status):
    model, row, rule = example()
    model["terms"]["y"][0]["coefficient"] = gain
    finding = check(model, row, rule)
    assert finding["status"] == status
    assert finding["source"] == "u" and finding["witness"]["gain"] == gain
    assert finding["witness"]["derivative_order"] == (1 if gain else None)
    assert finding["witness"]["detection_tolerance"] == audit.DETECTION


def test_product_changes_direction_at_an_observed_knot_and_targets_are_never_drivers():
    model, row, rule = example()
    model["terms"]["y"] = [term("product", "u v", 1), term("square", "u", 0.25)]
    finding = check(model, row, rule)
    assert finding["status"] == "fail"
    assert finding["witness"]["sample_index"] == 2
    assert finding["witness"]["gain"] == -1  # v+0.5*u
    assert finding["knot_counts"] == {
        "pass": 2,
        "fail": 1,
        "unresolved": 0,
        "inactive": 0,
    }
    row["targets"]["d"][1:] = [-2e3, 100]
    assert check(model, row, rule) == finding


def test_coordinate_shift_and_parallel_cancellation():
    model, row, rule = example()
    model["terms"]["y"] += [term("increment", "u", -3)]
    finding = check(model, row, rule)
    assert finding["status"] == "fail" and finding["witness"]["derivative_order"] == 0
    assert finding["witness"]["gain"] == -3
    model["terms"]["d"] = [term("increment", "u", -2)]
    model["terms"]["y"] = [term("level", "d", 1), term("level", "u", 2)]
    assert check(model, row, rule)["knot_counts"]["inactive"] == len(row["time"])


def test_assigned_memory_does_not_borrow_sign_from_parallel_direct_response():
    model, row, rule = example()
    rule.update(kind="delayed_action", driver="d")
    model["memory"] = {
        "name": "z",
        "driver": "d",
        "receiver": "y",
        "tau": 2,
        "center": 3,
    }
    model["pathway_routes"] = [{"requirement_id": "effect", "path": ["d", "z", "y"]}]
    model["terms"]["y"] = [term("level", "d", 4), term("level", "z", -1)]
    finding = check(model, row, rule)
    assert finding["driver_mode"] == "generated_state_clamp"
    assert finding["status"] == "fail" and finding["witness"]["gain"] == -0.5
    assert finding["witness"]["derivative_order"] == 2
    assert finding["witness"]["total_response"]["gain"] == 4
    # Changing the clamped driver's own generator cannot change this experiment.
    model["terms"]["d"] = [term("contrast", "y d", 100)]
    assert check(model, row, rule) == finding
    model["terms"]["y"][-1]["coefficient"] = 1
    assert check(model, row, rule)["status"] == "pass"
    model["pathway_routes"] = []
    assert check(model, row, rule)["status"] == "unresolved"


def test_balance_rate_holds_storage_and_applies_identification_limit():
    model, row, rule = example()
    rule.update(
        kind="delayed_action",
        driver="d",
        expected_sign=-1,
        readout="balance_rate",
        identification_limit="Disposal is indistinguishable from source suppression.",
    )
    model["memory"] = {
        "name": "z",
        "driver": "d",
        "receiver": "y",
        "tau": 2,
        "center": 2,
    }
    model["terms"]["y"] = [term("level", "z", -4), term("level", "y", 8)]
    model["pathway_routes"] = [{"requirement_id": "effect", "path": ["d", "z", "y"]}]
    finding = check(model, row, rule)
    assert (
        finding["status"] == "unresolved"
        and finding["reason"] == rule["identification_limit"]
    )
    assert (
        finding["witness"]["gain"] == -2 and finding["witness"]["derivative_order"] == 1
    )
    # Holding y on its public coordinate removes A*H feedthrough from its own rate.
    rule.update(kind="causal_response", driver="u", identification_limit=None)
    model["terms"]["y"] = [term("increment", "u", 2), term("level", "y", 8)]
    assert check(model, row, rule)["witness"]["derivative_order"] is None


def test_mediated_gain_agrees_with_causal_early_ramp_forecast():
    model, row, rule = example()
    model["terms"]["d"] = [term("level", "u", 1)]
    model["terms"]["y"] = [term("level", "d", 3)]
    f = check(model, row, rule)
    assert f["witness"]["derivative_order"] == 2
    time = np.linspace(0, 0.05, 11)
    values = equations.forecast(
        model, time, {"d": 0.0, "y": 0.0}, {"u": time, "v": np.zeros_like(time)}
    )
    np.testing.assert_allclose(
        values["y"], f["witness"]["gain"] * time**3 / 6, atol=1e-14
    )


def test_unsupported_or_unsigned_rules_and_boundary_errors():
    model, row, rule = example()
    assert check(model, row, rule | {"expected_sign": 0})["status"] == "unresolved"
    assert check(model, row, rule | {"driver": "missing"})["status"] == "unresolved"
    assert audit.audit_directions(model, [row], [])["status"] == "unresolved"
    with pytest.raises(ValueError, match="training"):
        check(model, row | {"id": "val_000"}, rule)
    with pytest.raises(ValueError, match="training"):
        audit.audit_directions(model, [row, row], [rule])
    with pytest.raises(ValueError, match="tolerance"):
        audit.audit_directions(model, [row], [rule], detection_tolerance=-1.0)
    with pytest.raises(ValueError, match="fitted"):
        check(model | {"fitted": False}, row, rule)
    model["terms"]["y"] = [term("unknown", "u", 1)]
    with pytest.raises(ValueError, match="term"):
        check(model, row, rule)


def test_direction_registry_binds_exact_public_requirement_and_endpoints():
    profile = "phase_b_dalla_man_t2_canonical_named_easy"
    packet = Path("artifacts/phase-c-development-final-v2/public") / (
        "phase_c_dalla_man_t2_canonical_named_easy_rates_v1"
    )
    if not packet.exists():
        pytest.skip("local public release unavailable")
    contract = load_pathway_contract(packet, profile)
    loaded = audit.load_direction_rules(contract)
    assert [(r["id"], r["source"], r["expected_sign"]) for r in loaded] == [
        ("meal_pathway", "meal_rate_g_per_min", 1),
        ("delayed_insulin_action", "I", 1),
    ]
    assert all(len(r["rubric_sha256"]) == 64 for r in loaded)
    changed = deepcopy(contract)
    changed["requirements"][0]["text"] += " changed"
    with pytest.raises(ValueError, match="text"):
        audit.load_direction_rules(changed)
    changed = deepcopy(contract)
    changed["required_paths"][0]["source"] = "I"
    with pytest.raises(ValueError, match="endpoints"):
        audit.load_direction_rules(changed)
    with pytest.raises(ValueError, match="profile"):
        audit.load_direction_rules(contract | {"reviewed_profile": "phase_b_other"})


def test_fixed_fitting_scales_preserve_resolution_and_unsigned_coverage():
    model, row, rule = example()
    scales = audit.direction_scales([row])
    altered = deepcopy(row)
    altered["targets"]["y"] = [3, -1e12, 4e12]
    unsigned = rule | {"id": "unassigned", "expected_sign": 0}
    result = audit.audit_directions(model, [altered], [rule, unsigned], scales=scales)
    assert result["status"] == "pass"
    assert result["signed_rule_ids"] == [rule["id"]]
    assert result["unsigned_rule_ids"] == [unsigned["id"]]
    assert result["findings"][0]["witness"]["target_scale"] == scales["y"]
    assert audit.audit_directions(model, [altered], [rule])["status"] == "unresolved"
    with pytest.raises(ValueError, match="scale"):
        audit.audit_directions(model, [row], [rule], scales=scales | {"d": np.inf})
    with pytest.raises(ValueError, match="Duplicate"):
        audit.audit_directions(model, [row], [rule, rule])
    with pytest.raises(ValueError, match="training"):
        audit.direction_scales([row | {"id": "val_002"}])
