"""Replay selection and omitted forecasts at two integration resolutions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_peak_revision as trial
from scripts import run_t2_sustained_glucose_drive as base
from scripts.check_t2_sustained_glucose_drive import _features
from scripts.t2_paired_peak_scores import TOLERANCE_MIN


def labels(score: dict) -> dict:
    """Include individual peak, lag, first-window sample and fasting decisions."""
    checks = _features(score)
    pair = score["paired_peaks"]
    if pair["applicable"]:
        for key in ("glucose_error_min", "insulin_error_min", "lag_error_min"):
            error = pair[key]
            checks[key] = error is not None and abs(error) <= TOLERANCE_MIN
    if score["meal_count"]:
        obs, pred = (score["prominent_peaks"][k] for k in ("observed", "forecast"))
        checks["peak_count"] = len(obs) == len(pred)
        for j, time in enumerate(obs):
            checks[f"ordered_peak_{j + 1}"] = (
                j < len(pred) and abs(pred[j] - time) <= TOLERANCE_MIN
            )
        profile = score["first_profile"]
        for pct, error in zip((25, 50, 75, 100), profile["phase_errors"], strict=True):
            checks[f"first_window_pct_{pct}"] = abs(error) <= profile["phase_tolerance"]
        checks["first_window_peak_time"] = (
            abs(profile["peak_time_error_min"]) <= TOLERANCE_MIN
        )
    return checks


def differences(old: dict, new: dict) -> dict:
    """Preserve both values of any changed criterion, including unavailable values."""
    if old.keys() != new.keys():
        raise ValueError("Criterion applicability changed between grids")
    return {k: [v, new[k]] for k, v in old.items() if v != new[k]}


def compare_event(
    row: dict, curves: dict, fine: dict, variances: dict, case: dict | None
) -> tuple[dict, dict, dict]:
    """Verify the omitted curves first, then evaluate both on the observation times."""
    for k in variances:
        if not np.isfinite([curves[k], fine[k]]).all():
            raise ValueError("Nonfinite replay")
    nominal, refined = (base.scores.measure(row, y, variances) for y in (curves, fine))
    if case is not None:
        for name in variances:
            np.testing.assert_allclose(
                curves[name], case["predictions"][name], rtol=1e-11, atol=1e-9
            )
        if case["metrics"] != nominal:
            raise ValueError("Recorded event metrics differ from recomputation")
    observation = {
        "changed_checks": differences(labels(nominal), labels(refined)),
        "max_target_difference": {
            k: float(np.max(np.abs(np.subtract(curves[k], fine[k])))) for k in variances
        },
    }
    if nominal["meal_count"]:
        observation.update(
            prominent_peaks_min={
                "observed": nominal["prominent_peaks"]["observed"],
                "original": nominal["prominent_peaks"]["forecast"],
                "refined": refined["prominent_peaks"]["forecast"],
            },
            lag_min={
                k: s["paired_peaks"]["forecast"]["lag_min"]
                for k, s in (("original", nominal), ("refined", refined))
            },
        )
    return nominal, refined, observation


def load_case(root: Path, fold: str, row: dict, choices: str) -> dict:
    """Tie the recorded time grid, forcings and observations to their training row."""
    event = row["trajectory_id"]
    receipt = sealed_read(root / "curves" / "omitted" / f"{event}.json")
    case = receipt["value"]
    if (
        receipt["inputs"] != {"event": event, "choices": choices, "fold": fold}
        or case["fold"] != fold
        or case["time"] != row["time"]
        or case["inputs"] != row["inputs"]
        or case["observed"] != row["targets"]
    ):
        raise ValueError("Omitted curve or public case differs")
    return case


def run(root: Path, source: Path = base.DEFAULT) -> dict:
    """Recompute all fitted-arm forecasts and compare frozen selection decisions."""
    summary, plan, choices = (
        sealed_read(root / f"{name}.json") for name in ("summary", "plan", "choices")
    )
    rows = base.primary.prior.base.load_rows()
    panels = base.primary.prior.panels(set(rows))
    if (
        trial.plan_for(source, rows, plan["fit_budget_per_endpoint"])
        != {k: v for k, v in plan.items() if k != "artifact_sha256"}
        or summary["choices"] != choices["artifact_sha256"]
        or not summary["plan"] == choices["plan"] == plan["artifact_sha256"]
        or content_sha256(rows) != plan["training_sha256"]
        or panels != plan["panels"]
        or set(choices["decisions"]) != panels.keys()
    ):
        raise ValueError("Training events, plan or locked decisions differ")
    results = {role: {} for role in ("selection", "omitted")}
    decisions = {}
    original_omitted = {}
    for fold, split in panels.items():
        dec = sealed_read(root / "decisions" / f"{fold}.json")
        prior = sealed_read(source / "decisions" / f"{fold}.json")
        if (
            prior["artifact_sha256"] != plan["source_choices"]["decisions"][fold]
            or dec["variances"] != prior["variances"]
            or dec["selection"][base.primary.OLD]
            != prior["selection"][base.primary.OLD]
            or dec["endpoints"].keys() != plan["equations"].keys()
            or dec["artifact_sha256"] != choices["decisions"][fold]
            or dec["plan"] != plan["artifact_sha256"]
            or dec["fold"] != fold
            or dec != summary["decisions"][fold]
            or any(dec[key] != ids for key, ids in split.items())
        ):
            raise ValueError("Fold selection or identities differ")
        cases = {
            e: load_case(root, fold, rows[e], choices["artifact_sha256"])
            for e in split["assessment_ids"]
        }
        decisions[fold] = {}
        reference = dec["selection"][base.primary.OLD]
        for arm, digest in dec["endpoints"].items():
            receipt = sealed_read(root / "fits" / fold / f"{arm}.json")
            model = receipt["value"]
            if (
                digest != receipt["artifact_sha256"]
                or receipt["inputs"]
                != {
                    "plan": plan["artifact_sha256"],
                    "start": prior["endpoints"][model["family"] + "_combined"],
                    "arm": arm,
                    "fold": fold,
                }
                or sorted(model["fit_ids"]) != split["fit_ids"]
            ):
                raise ValueError("Fit belongs to a different fold or experiment")
            selected = {}
            refined_selection = {}
            for role, ids in (
                ("selection", split["selection_ids"]),
                ("omitted", split["assessment_ids"]),
            ):
                records = results[role].setdefault(arm, {})
                for event in ids:
                    if event in records:
                        raise ValueError("Repeated event in the same assessment role")
                    row = rows[event]
                    original = trial.predict(arm, model, row)
                    fine = trial.predict(
                        arm, model, row, substeps=4 * model["reference"]["substeps"]
                    )
                    case = (
                        {k: cases[event][k][arm] for k in ("metrics", "predictions")}
                        if role == "omitted"
                        else None
                    )
                    nom, ref, records[event] = compare_event(
                        row, original, fine, dec["variances"], case
                    )
                    if role == "selection":
                        selected[event], refined_selection[event] = nom, ref
                    else:
                        original_omitted.setdefault(arm, {})[event] = nom
            original = base.scores.summarize(rows, selected)
            if original != dec["selection"][arm]:
                raise ValueError("Recorded selection metrics differ")
            nominal = base.eligibility(original, reference)
            if nominal != dec["eligibility"][arm] or (
                nominal["all_criteria"] != (arm in dec["retained"])
            ):
                raise ValueError("Recorded selection verdict differs")
            fine = base.eligibility(
                base.scores.summarize(rows, refined_selection), reference
            )
            decisions[fold][arm] = differences(nominal, fine)
    for arm, events in original_omitted.items():
        if (
            events.keys() != rows.keys()
            or base.scores.summarize(rows, events) != summary["omitted"][arm]
        ):
            raise ValueError("Assessment coverage or scores differ")
    counts = {}
    for role, arms in results.items():
        entries = [e for arm in arms.values() for e in arm.values()]
        counts[f"{role}_event_arms"] = len(entries)
        counts[f"{role}_event_arms_with_flips"] = sum(
            bool(e["changed_checks"]) for e in entries
        )
    decision_checks = [a for f in decisions.values() for a in f.values()]
    counts.update(
        selection_decisions=len(decision_checks),
        selection_decisions_with_flips=sum(bool(s) for s in decision_checks),
        retention_flips=sum("all_criteria" in s for s in decision_checks),
    )
    return sealed_write(
        root / "grid.json",
        {
            "summary": summary["artifact_sha256"],
            "refinement_factor": 4,
            "counts": counts,
            "events": results,
            "selection_decision_changes": decisions,
            "comparison": (
                "Same fitted coefficients and observation times; four times the "
                "integration steps. The selection NMSE reference is the frozen parent."
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.DEFAULT)
    parser.add_argument("--source", type=Path, default=base.DEFAULT)
    args = parser.parse_args()
    audit = run(args.root, args.source)
    print(audit["counts"])
