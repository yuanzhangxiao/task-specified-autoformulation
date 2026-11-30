"""Exercise transfer, causal rollout and separation of held-out training events."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import audit_equilibrium_family_portability as audit


def make_rows():
    t = np.arange(11, dtype=float)
    result = []
    for i in range(16):
        u = np.ones_like(t) * 5
        if i not in (0, 15):
            u[3:7] -= 1 + (i % 3) * 0.5
        row = {
            "time": t,
            "external_inputs": {"Tjf": u},
            "trajectory_id": f"train_{i:03}",
            "auxiliaries": {"Tj": np.ones_like(t) * 6},
        }
        # Independent analytic synthetic control with driven dips.
        drive = np.maximum(4, u + 1)
        for j in range(1, len(t)):
            row["auxiliaries"]["Tj"][j] = (
                0.4 * row["auxiliaries"]["Tj"][j - 1] + 0.6 * drive[j]
            )
        result.append(row)
    return result


def test_forecast_uses_only_initial_value_and_matches_constant_drive_solution():
    r = make_rows()[0]
    p = audit.forecast(r, "Tj", "Tjf", 2.0)
    truth = 5 + np.exp(-r["time"] / 2.0)
    np.testing.assert_allclose(p, truth, atol=1e-13)
    r["auxiliaries"]["Tj"][1:] = 50000
    np.testing.assert_array_equal(audit.forecast(r, "Tj", "Tjf", 2.0), p)
    with pytest.raises(ValueError, match="Positive lag"):
        audit.forecast(r, "Tj", "Tjf", 0.0)


def test_release_partition_and_automatic_selection_are_blind_to_holdout_measurements():
    rows = make_rows()
    candidate = {
        "candidate_id": "test_jacket",
        "parent_candidate_id": None,
        "states": [{"name": "Tj", "kind": "observed"}],
        "observation_mappings": [{"channel": "Tj", "expression": "Tj"}],
        "parameters": [
            {
                "name": "k",
                "domain": "positive",
                "role": "time_constant",
                "scope": "global",
            }
        ],
        "state_equations": [{"state": "Tj", "rhs": "(Tjf-Tj)/k"}],
    }
    a = audit.cstr_audit(rows, candidate, {"k": 1.0})
    changed = deepcopy(rows)
    for row in changed:
        if row["trajectory_id"] in a["internal_holdout_events"]:
            row["auxiliaries"]["Tj"][1:] += 10000
    b = audit.cstr_audit(changed, candidate, {"k": 1.0})
    assert a["selected_index"] == b["selected_index"]
    assert (
        a["initial_screen"] == b["initial_screen"]
        and a["fixed_screen"] == b["fixed_screen"]
    )
    assert a["scores"][a["selected_index"]]["revision"] == {
        "kind": "modulated",
        "source": "Tjf",
        "direction": -1,
    }
    assert (
        a["scores"][a["selected_index"]]["internal_holdout_nmse"]
        < a["scores"][0]["internal_holdout_nmse"]
    )
    for fit_a, fit_b in zip(a["scores"], b["scores"], strict=True):
        assert fit_a["fit_nmse"] == fit_b["fit_nmse"]
    assert set(a["reference_events"]) == {"train_000", "train_015"}
    changed[0]["trajectory_id"] = "validation_000"
    with pytest.raises(ValueError, match="training events"):
        audit.partition(changed)


def test_ambiguous_controls_and_conserved_basin():
    rows = make_rows()
    rows[15]["external_inputs"]["Tjf"][:] = 7
    assert not audit.reference_events(rows)
    r = {
        "time": [0, 1],
        "trajectory_id": "train_000",
        "external_inputs": {"u": [0, 0]},
        "targets": {"h_down": [1, 1]},
    }
    result = audit.basin_audit([r])["screen"]
    assert result["eligible"] is False
    assert not result["revisions"]
