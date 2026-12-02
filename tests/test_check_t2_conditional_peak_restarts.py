"""Keep event roles, coefficients and numerical grids paired in the peak audit."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import check_t2_conditional_peak_restarts as audit
from tests.test_t2_conditional_insulin_fit import routed


def test_both_meals_must_match_on_both_grids_for_one_vector(monkeypatch):
    row, fit = routed()
    rows = {}
    for ev in audit.SPLITS:
        r = deepcopy(row)
        r["trajectory_id"] = ev
        t = r["time"]
        r["inputs"][audit.trial.engine.model.base.ode.MEAL] += np.maximum(
            0, 1 - abs(t - 60) / 5
        )
        r["targets"]["I"] += 55 * np.exp(-(((t - 40) / 7) ** 2)) + 45 * np.exp(
            -(((t - 78) / 7) ** 2)
        )
        rows[ev] = r

    def predict(ep, r, src, *, substeps):
        y = r["targets"].copy()
        if (
            src == "measured"
            and r["trajectory_id"] == audit.SPLITS[1]
            and substeps == 4 * ep["reference"]["substeps"]
        ):
            y["I"] = np.roll(y["I"], 12)
        return y

    monkeypatch.setattr(audit.trial.engine, "predict", predict)
    split = {
        "fit_ids": [audit.SPLITS[0]],
        "assessment_ids": [audit.SPLITS[1]],
        "selection_ids": [],
    }
    v = audit.compare_vector(fit, rows, split, dict.fromkeys(row["targets"], 1))
    assert v["matched_on_both_grids"]["measured"] == {
        "events": [audit.SPLITS[0]],
        "both": False,
    }
    assert v["matched_on_both_grids"]["simulated"]["both"]
    assert v["events"][audit.SPLITS[1]]["role"] == "omitted"
    with pytest.raises(ValueError, match="one experimental role"):
        audit.role_of(audit.SPLITS[0], split | {"selection_ids": [audit.SPLITS[0]]})


def test_restart_identity_and_frozen_coefficients():
    ep = {
        "objective": 1.0,
        "parameters": {"x": 1, "y": 2},
        "free_parameters": ["x"],
        "fit_source": "measured",
        "fit_start": "fast",
        "fit_ids": ["train_x"],
        "budget": 50,
    }
    decision = {
        "fold": "a",
        "starts": {"measured": {"fast": {"objective": 1.0}}},
        "winners": {"measured": "fast"},
        "chosen_sha256": {"measured": "receipt"},
        "fit_ids": ep["fit_ids"],
    }
    plan = {"artifact_sha256": "plan", "budget_per_start": 50}
    parent = {"artifact_sha256": "initial", "value": {"parameters": {"x": 0, "y": 2}}}
    receipt = {
        "value": ep,
        "artifact_sha256": "receipt",
        "inputs": {
            "fold": "a",
            "parent": "initial",
            "plan": "plan",
            "source": "measured",
            "start": "fast",
        },
    }
    assert audit.verified_fit(receipt, decision, "fast", plan, parent) == ep
    for altered in (
        receipt | {"artifact_sha256": "wrong"},
        receipt | {"inputs": {}},
        receipt | {"value": ep | {"parameters": {"x": 1, "y": 3}}},
    ):
        with pytest.raises(ValueError, match="disagrees"):
            audit.verified_fit(altered, decision, "fast", plan, parent)
