"""Check the initialization and forcing assumptions of affine superposition."""

from math import nextafter

import pytest

from autoformalism.rebuttal.prefit_replay import sealed_read
from scripts import audit_training_superposition as audit
from tests.test_run_automatic_memory import packet


def records():
    ys = [[10, 10, 10, 10], [10, 11, 10, 10], [10, 10, 11, 10], [10, 11, 15, 10]]
    us = [[0, 0, 0, 0], [0, 1, 0, 1], [0, 0, 0, 2], [0, 1, 0, 3]]
    return [
        {
            "id": f"train_{k}",
            "targets": {"y": y},
            "time": [0, 1, 2, 3],
            "supplied": {"u": u},
        }
        for k, (y, u) in enumerate(zip(ys, us, strict=True))
    ]


def test_exact_four_event_witness_and_compatible_observations():
    rows = records()
    (group,) = audit.search(rows, "y", ["u"])
    witness = group["witness"]
    assert group["relations"] == group["nullity"] == 1
    assert witness["weights"] == {
        "train_0": "1",
        "train_1": "-1",
        "train_2": "-1",
        "train_3": "1",
    }
    assert witness["index"] == 2 and witness["time"] == 2
    assert witness["weighted_output_residual"] == "4"
    assert witness["initial_arguments_identical"]
    assert witness["lower_bound_exact"] == "1" and witness["max_error_lower_bound"] == 1
    rows[-1]["targets"]["y"][2] = 11
    (group,) = audit.search(rows[::-1], "y", ["u"])
    assert group["relations"] == 1 and group["witness"] is None


@pytest.mark.parametrize(
    "change", ["interior_knot", "initial", "extra_driver", "time_grid"]
)
def test_a_missing_exact_premise_removes_the_witness(change):
    rows = records()
    names = ["u"]
    if change == "interior_knot":
        # A tiny difference between equal endpoints must invalidate exact matching.
        rows[-1]["supplied"]["u"][2] = nextafter(0.5, 1.0) - 0.5
    elif change == "initial":
        rows[-1]["targets"]["y"][0] = 11
    elif change == "extra_driver":
        names.append("u2")
        for i, row in enumerate(rows):
            row["supplied"]["u2"] = [0, int(i == 3), 0, 0]
    else:
        rows[-1]["time"][2] = 2.5
    groups = audit.search(rows, "y", names)
    assert all(g["relations"] == 0 and g["witness"] is None for g in groups)


def test_incomplete_or_malformed_forcing_cannot_be_used():
    rows = records()
    with pytest.raises(ValueError, match="All supplied inputs"):
        audit.search(rows, "y", [])
    rows[-1]["time"] = [0, 2, 1, 3]
    with pytest.raises(ValueError, match="increasing"):
        audit.search(rows, "y", ["u"])


def test_audit_uses_only_fitting_events_and_replays(tmp_path):
    unchanged = packet(tmp_path / "public")
    shifted = packet(tmp_path / "different", confirmation_shift=70.0)
    root = tmp_path / "audit"
    result = audit.experiment(root, unchanged)
    assert audit.experiment(root, shifted) == result
    plan = sealed_read(root / "plan.json")
    assert plan["fitting_events"] == [f"train_{i:03d}" for i in range(0, 16, 2)]
    assert result["status"] == "complete"
    noisy = packet(tmp_path / "noisy", noise_sd_fraction=0.1)
    rejected = audit.experiment(tmp_path / "other-audit", noisy)
    assert rejected["reason"] == "exact_observation_contract_unverified"
