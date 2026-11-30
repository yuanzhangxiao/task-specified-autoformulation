"""Descriptive replay of the training-selected fixed gain on previously used events."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import t2_insulin_undershoot_fits as engine
from scripts import validate_t2_insulin_undershoot as study


def design(dest: Path) -> dict:
    """Register a secondary, descriptive comparison before predicting or scoring."""
    return sealed_write(
        dest / "design.json",
        {
            "protocol": "descriptive-training-selected-gain-on-reused-t2-validation-1",
            "events": list(study.original.EVENTS),
            "packet_sha256": study.original.VALIDATION,
            "metrics": list(study.METRICS),
            "detection_counts": [
                "undershoot_events",
                "undershoots_captured",
                "undershoot_false_positives",
            ],
            "dip_threshold_pmol_L": study.THRESHOLD,
            "comparison": "Four new forecasts from the frozen training-selected "
            "export, paired with the original sealed basal parent forecasts. "
            "Compare common qualified events.",
            "forecast_order": "Seal all forecasts before scoring.",
            "evaluation_scope": "descriptive_reuse_of_previously_evaluated_validation",
            "primary_registered_comparison": False,
            "fresh_confirmation": False,
            "optimizer_calls": 0,
            "validation_selection": False,
            "benchmark_test_accessed": False,
        },
    )


def prepare(root: Path, dest: Path) -> tuple[dict, dict, dict]:
    """Bind the secondary replay to the frozen export and original parent receipts."""
    spec = design(dest)
    main_plan, main_endpoints = study.prepare(root, engine)
    main_dest = root / "official-validation"
    primary_lock, _ = study._verify_pair(main_dest, main_plan)
    primary_parent_lock = sealed_read(main_dest / "parent/forecast-lock.json")
    inputs = sealed_read(root / "deployment/manifest.json")
    model = sealed_read(root / "fixed-gain/model.json")
    gp = sealed_read(root / "fixed-gain/plan.json")
    choices = sealed_read(root / "fixed-gain/choices.json")
    parent, revised = main_endpoints["parent"], model["endpoint"]
    gain = revised["parameters"]["suppression_gain"]
    if (
        model["inputs"]["manifest"] != inputs["artifact_sha256"]
        or model["inputs"]["training_plan"] != inputs["plan_sha256"]
        or model["inputs"]["parent_model"] != inputs["models"]["parent"]
        or model["inputs"]["gain_choices"] != choices["artifact_sha256"]
        or model["inputs"]["gain_plan"] != gp["artifact_sha256"]
        or choices["plan_sha256"] != gp["artifact_sha256"]
        or model["constructor_sha256"] != study._hash(Path(engine.__file__))
        or not revised["qualified"]
        or revised["family"] != "glucose_suppression"
        or revised["parameters"] != parent["parameters"] | {"suppression_gain": gain}
        or any(
            revised[k] != parent[k]
            for k in ("fit_ids", "normalizers", "scales", "basal_level", "substeps")
        )
        or model["gain_selection"]["metric"] != "observed_nadir_mae"
        or gain <= 0
        or len(model["gain_selection"]["choices"]) != 4
        or set(model["gain_selection"]["choices"].values()) != {gain}
    ):
        raise ValueError(
            "Fixed-gain export differs from its frozen selection or parent"
        )
    curves = {
        k: sealed_read(main_dest / "parent/forecasts" / f"{k}.json")
        for k in spec["events"]
    }
    plan = sealed_write(
        dest / "comparison/plan.json",
        {
            "design_sha256": spec["artifact_sha256"],
            "models": {
                "parent": inputs["models"]["parent"],
                "revised": model["artifact_sha256"],
            },
            "events": spec["events"],
            "primary_paired_lock": primary_lock["artifact_sha256"],
            "primary_parent_lock": primary_parent_lock["artifact_sha256"],
            "primary_parent_forecasts": primary_parent_lock["receipts"],
            "script_sha256": study._hash(Path(__file__)),
        },
    )
    return plan, {"parent": parent, "revised": revised}, curves


def forecast(
    dest: Path,
    plan: dict,
    endpoints: dict,
    rows: dict,
    curves: dict,
    predictor=engine.predict,
) -> dict:
    """Use the archived control verbatim and compute four new causal predictions."""

    def paired_predict(ep: dict, available: dict) -> dict:
        if ep is endpoints["revised"]:
            return predictor(ep, available)
        event = available["trajectory_id"]
        c = curves[event]
        if c["error"] is not None:
            raise ValueError(c["error"])
        return c["predicted"]

    # Verify source identity and schedule before any model error can be treated
    # as a qualification failure by the forecast recorder.
    for key in plan["events"]:
        c, r = curves[key], rows[key]
        if (
            c["artifact_sha256"] != plan["primary_parent_forecasts"][key]
            or c["id"] != key
            or not np.array_equal(c["time"], r["time"])
            or not np.array_equal(c["meal_rate"], r["inputs"][engine.MEAL])
            or not np.array_equal(c["infusion_rate"], r["inputs"][engine.INFUSION])
        ):
            raise ValueError("Archived parent forecast or input schedule changed")
    return study.forecast_pair(
        dest / "comparison", plan, endpoints, rows, paired_predict
    )


def score(dest: Path, plan: dict, endpoints: dict, rows: dict) -> dict:
    """Compute the same metrics as the primary study after all forecasts are sealed."""
    raw = study.score_pair(dest / "comparison", plan, endpoints, rows)
    return sealed_write(
        dest / "summary.json",
        {
            **{k: v for k, v in raw.items() if k != "artifact_sha256"},
            "paired_scores_sha256": raw["artifact_sha256"],
            "design_sha256": plan["design_sha256"],
            "evaluation_scope": "descriptive_reuse_of_previously_evaluated_validation",
            "primary_registered_comparison": False,
            "fresh_confirmation": False,
            "validation_selection": False,
            "optimizer_calls": 0,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("design", "prepare", "forecast", "score", "run"),
        default="run",
        nargs="?",
    )
    parser.add_argument("--root", type=Path, default=study.DEFAULT)
    args = parser.parse_args()
    dest = args.root / "fixed-gain/reused-validation"
    with _lock(dest):
        if args.stage == "design":
            result = design(dest)
        else:
            plan, ends, curves = prepare(args.root, dest)
            result = plan
            if args.stage != "prepare":
                rows = study.original.load_validation()
                if args.stage in ("forecast", "run"):
                    result = forecast(dest, plan, ends, rows, curves)
                if args.stage in ("score", "run"):
                    result = score(dest, plan, ends, rows)
        print(result["artifact_sha256"])
