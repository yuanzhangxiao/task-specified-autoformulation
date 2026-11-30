"""Exercise gain selection and clean frozen endpoint export."""

import numpy as np
import pytest

from autoformalism.rebuttal.prefit_replay import sealed_write
from scripts import export_t2_undershoot_gain as export


def _selection_receipts(dest, winners):
    grid = list(export.search.GAINS)
    plan = {
        "artifact_sha256": "grid",
        "gain_grid": grid,
        "source_choices_sha256": "source",
        "policies": [export.POLICY],
        "required_selection_events": 4,
    }
    source = {"artifact_sha256": "source", "episodes": []}
    lock = {"plan_sha256": "grid", "episodes": {}}
    for i, winner in enumerate(winners):
        name = str(i)
        ids = [f"s{4 * i + j}" for j in range(4)]
        ep = {
            "episode": name,
            "fit_ids": ["fit"],
            "selection_ids": ids,
            "assessment_ids": ["held"],
            "arms": {"parent": {"fit": "basal-start0"}},
        }
        source["episodes"].append(ep)
        hashes = []
        for k in grid:
            rec = sealed_write(
                dest / "selection" / name / f"gain-{k:g}.json",
                {
                    "inputs": {
                        "episode": name,
                        "binding_sha256": "grid",
                        "ids": ids,
                        "gain": k,
                    },
                    "gain": k,
                    "complete": True,
                    "metrics": {export.POLICY: abs(winner - k)},
                },
            )
            hashes.append(rec["artifact_sha256"])
        lock["episodes"][name] = {
            "selection_ids": ids,
            "basal_start": "basal-start0",
            "scores": hashes,
            "gain": {export.POLICY: winner},
        }
    return source, plan, lock


def test_locked_gain_matches_all_four_selection_panels_and_individual_scores(tmp_path):
    choice = _selection_receipts(tmp_path, [1, 1, 1, 1])
    assert export.selected_gain(tmp_path, *choice) == (1, dict.fromkeys("0123", 1))
    choice[2]["episodes"]["2"]["scores"][0] = "changed"
    with pytest.raises(ValueError, match="score receipts"):
        export.selected_gain(tmp_path, *choice)


def test_divergent_panel_refuses_export(tmp_path):
    choice = _selection_receipts(tmp_path, [1, 1, 2, 1])
    with pytest.raises(ValueError, match="unanimous"):
        export.selected_gain(tmp_path, *choice)


def test_endpoint_uses_fit_events_and_excludes_inherited_accuracy_and_status():
    e = export.engine
    times = np.arange(61.0)
    r = {
        "trajectory_id": "train_000",
        "time": times,
        "inputs": {e.MEAL: times * 0, e.INFUSION: times * 0},
        "targets": {"Gp": times * 0 + 100, "I": times * 0 + 20},
    }
    insulin, _ = e.fasting_references([r])
    p = {
        "fit_ids": [r["trajectory_id"]],
        "family": "basal",
        "qualified": True,
        "sampling": "ignored",
        "status": "converged",
        "training_nmse": -99,
        "nfev": 900,
        "budget": 1200,
        "start": 0,
        "basal_level": 20,
        "basal_calibration": insulin,
        "normalizers": {},
        "scales": {},
        "parameters": {"i_offset": 2.0},
        "substeps": 2,
    }
    ep = export.build_endpoint(p, [r], 1.0)
    assert ep["parameters"] == {"i_offset": 2.0, "suppression_gain": 1.0}
    assert ep["fasting_glucose"] == 100
    assert (
        not {"status", "training_nmse", "qualified", "nfev", "budget", "start"}
        & ep.keys()
    )
    with pytest.raises(ValueError, match="calibration"):
        export.build_endpoint(p | {"basal_level": 22}, [r], 1.0)
