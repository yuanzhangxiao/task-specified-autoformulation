"""Only a proved, objective-relevant contradiction cancels an optimizer request."""

from dataclasses import replace
from math import sqrt

import pytest

from scripts import run_screened_family_fits as run


def jobs():
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "covariates": {
                "crest_up": 1,
                "initial_up": 0,
                "area_up": 1,
                "area_down": 10,
                "crest_down": 0,
            },
            "time": [0, 1],
            "inputs": {"inflow_up": [0, 0], "inflow_down": [0, 0]},
            "targets": {"h_down": [h, (1 / sqrt(h) + 0.05) ** -2]},
        }
        for i, h in enumerate([1.0, 4.0])
    ]
    return [
        run.Fit(
            f"basin/f0/{alias}",
            "basin",
            alias,
            "model-plan",
            {},
            {},
            {},
            {},
            rows,
            {},
            ["h_down"],
        )
        for alias in ("simple", "extended")
    ]


def test_only_certified_loss_of_precision_can_prune_a_fit():
    models = jobs()
    scan = run.select_jobs(models, "uniform-error", basin_m=1e-5, t2_rate=1e-10)
    assert scan["queue"] == [models[1].key]
    assert scan["evidence"][models[0].key]["status"] == "certified_reject"
    for obj, limit, expected in (
        ("uniform-error", 1, "pending"),
        ("forecast", None, "forecast_only"),
    ):
        result = run.select_jobs(models, obj, basin_m=1e-5, t2_rate=1e-10, limit=limit)
        assert result["queue"] == [j.key for j in models]
        assert {v["status"] for v in result["evidence"].values()} == {expected}
    with pytest.raises(ValueError, match="training events"):
        run.select_jobs(
            [replace(models[0], rows=[{"trajectory_id": "test_0"}])],
            "forecast",
            basin_m=0.0,
            t2_rate=0.0,
        )


def test_dispatches_only_queued_jobs_and_independent_control_checks_omissions(
    tmp_path, monkeypatch
):
    jobs_ = jobs()
    monkeypatch.setattr(run, "intake", lambda: jobs_)
    calls = []

    def mockfit(folder, job, design):
        calls.append(job.key)
        return {
            "start": {
                "artifact_sha256": job.key,
                "admissible": True,
                "max_sampled_absolute_error": 0.01 if job.family == "simple" else 1e-7,
                "fit": {"training_nmse": 0.0},
            }
        }

    monkeypatch.setattr(run, "fit_job", mockfit)
    run.dispatch(tmp_path, "uniform-error", 1e-5, 1e-10, None, "queue")
    assert not calls
    filtered = run.dispatch(tmp_path, "uniform-error", 1e-5, 1e-10, None, "fit")
    assert calls == [jobs_[1].key]
    control = run.dispatch(tmp_path, "uniform-error", 1e-5, 1e-10, None, "verify")
    assert calls[1:] == [j.key for j in jobs_]
    assert filtered["postfit_eligible"] == control["postfit_eligible"]
    both = run.dispatch(tmp_path, "forecast", 1e-5, 1e-10, None, "fit")
    assert len(both["postfit_eligible"]) == 2


def test_t2_uniform_error_rejection_uses_only_shared_latent_initial():
    rows = [
        {
            "trajectory_id": f"train_{i}",
            "time": [0, 1],
            "inputs": {"dose": [i, 3 - i]},
            "covariates": {},
            "auxiliaries": {"Uii": [1, 1], "Gt": [i, i]},
            "targets": {"U": [float(i * 2), 4.0]},
        }
        for i in range(2)
    ]
    g = {
        "variable_types": {"I_act": "differential", "U": "algebraic"},
        "initializers": {"I_act": {"mode": "value", "scope": "shared_training"}},
        "sources": {"I_act": ["dose"], "U": ["Uii", "I_act"]},
    }
    j = run.Fit(
        "t2/p/simple",
        "t2",
        "action",
        "t2-candidates",
        g,
        {},
        {},
        {},
        rows,
        {"dose": run.disposal.LINEAR},
        [],
    )
    # Two values of U-Uii separated by 2 require a uniform tolerance >=1.
    assert run.t2_screen(j, 0.9, None)["witness"] == [
        ["train_0", 0.0],
        ["train_1", 0.0],
    ]
    assert run.t2_screen(j, 1.0, None)["status"] == "inconclusive"
    assert run.t2_screen(j, 0.0, 1)["status"] == "pending"
    with_gt = replace(j, family="interaction")
    assert run.t2_screen(with_gt, 0.9, None)["status"] == "inconclusive"


def test_original_witness_endpoint_respects_shared_coefficient_range():
    j = jobs()[0]
    bound = {"status": "inconclusive", "k_min": 0.3, "k_max": 0.5}
    assert run.witness_eligible(j, bound, {"parameters": {"k_outflow": 0.5}})
    assert not run.witness_eligible(j, bound, {"parameters": {"k_outflow": 0.51}})
    assert not run.witness_eligible(
        j, {"status": "certified_reject"}, {"parameters": {"k_outflow": 0.4}}
    )
    # T2 uses the repeated-argument certificate for its balanced readout.
    assert run.witness_eligible(replace(j, domain="t2"), {"status": "inconclusive"}, {})
