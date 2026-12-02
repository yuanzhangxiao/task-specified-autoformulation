"""Replay frozen T2 insulin fits and their decisions on a fourfold finer grid."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import check_t2_meal_peak_revision as prior
from scripts import run_t2_peak_recovery_fit as study

FACTOR = 4
CHECKS = ("peak_pass", "height_pass", "recovery_pass", "peak_recovery_pass")
DOUBLE_PEAK_EVENTS = ("train_009", "train_010")


def split_meal_replay(ep: dict, row: dict, split: dict, variances: dict) -> dict:
    """Describe each restart on the two double-peak meals after decisions freeze."""
    event = row["trajectory_id"]
    roles = [
        role
        for role, key in (
            ("fit", "fit_ids"),
            ("selection", "selection_ids"),
            ("omitted", "assessment_ids"),
        )
        if event in split[key]
    ]
    if len(roles) != 1 or sorted(ep["fit_ids"]) != split["fit_ids"]:
        raise ValueError("Restart and split-meal role must match the registered fold")
    out = {}
    for signal in study.engine.SOURCES:
        out[signal] = {}
        for grid, multiplier in (("original", 1), ("refined", FACTOR)):
            y = study.engine.predict(
                ep, row, signal, substeps=multiplier * ep["reference"]["substeps"]
            )
            metric = study.old.prior.scores.measure(row, y, variances)
            obs, score = study.recovery_details(metric, row, y["I"], signal)
            if obs["meal_count"] != 2 or len(obs["peaks"]) != 2:
                raise ValueError(
                    "Expected a split meal with two observed insulin peaks"
                )
            out[signal][grid] = {
                k: score[k]
                for k in (
                    *CHECKS,
                    "joint_timing",
                    "peaks",
                    "peak_height_errors",
                    "lag_min",
                    "end_level_error",
                    "late_change_error",
                )
            }
    return {"role": roles[0], "signals": out}


def compare(row, ep, signal, variances, saved, observed):
    """Reproduce the archived scores and summarize integration-grid sensitivity."""
    scores, metrics, checks, predictions = [], [], [], []
    for multiplier in (1, FACTOR):
        pred = study.engine.predict(
            ep, row, signal, substeps=multiplier * ep["reference"]["substeps"]
        )
        metric = study.old.prior.scores.measure(row, pred, variances)
        obs, score = study.recovery_details(metric, row, pred["I"], signal)
        if obs != observed or (multiplier == 1 and score != saved):
            raise ValueError("Archived training event or original-grid replay differs")
        metrics.append(metric)
        scores.append(score)
        checks.append(prior.labels(metric) | {k: score[k] for k in CHECKS})
        predictions.append(pred)
    nom, fine = scores
    return metrics, {
        "changed_checks": prior.differences(*checks),
        "max_curve_difference": {
            k: float(np.max(np.abs(predictions[1][k] - predictions[0][k])))
            for k in variances
        },
        "original": nom,
        "refined": fine,
    }


def run(root: Path, source: Path, reference: Path) -> dict:
    """Exercise identical selected parameters, forcings and observation grids."""
    plan, choices, summary = (
        sealed_read(root / f"{file}.json") for file in ("plan", "choices", "summary")
    )
    rows = study.old.prior.primary.prior.base.load_rows()
    if (
        study.make_plan(source, reference, rows, plan["budget_per_start"])
        != {k: v for k, v in plan.items() if k != "artifact_sha256"}
        or not plan["artifact_sha256"] == summary["plan"] == choices["plan"]
        or choices["artifact_sha256"] != summary["choices"]
        or choices["decisions"].keys() != plan["panels"].keys()
    ):
        raise ValueError("Replays must use the original training plan and choices")

    gates, events, restarts = {}, {"selection": {}, "omitted": {}}, {}
    for fold, split in plan["panels"].items():
        decision = sealed_read(root / "decisions" / f"{fold}.json")
        baseline = sealed_read(reference / "decisions" / f"{fold}.json")
        if (
            decision["artifact_sha256"] != choices["decisions"][fold]
            or baseline["artifact_sha256"] != plan["reference_decisions"][fold]
            or decision["plan"] != plan["artifact_sha256"]
            or any(decision[k] != ids for k, ids in split.items())
        ):
            raise ValueError("Fold differs from locked choices")
        reference_score = baseline["selection"][study.old.prior.primary.OLD]
        _, models = study.selection_models(source, fold, plan)
        for arm, start in decision["winners"].items():
            models[arm] = study.read_winner(
                root, fold, arm, start, decision["chosen_sha256"][arm]
            )
        restarts[fold] = {}
        for signal in study.engine.SOURCES:
            for mode in study.engine.MODES:
                arm = f"{signal}_{mode}"
                for start in study.engine.STARTS:
                    name = f"{arm}-{start}"
                    rec = sealed_read(root / "fits" / fold / f"{name}.json")
                    ep = rec["value"]
                    if rec["inputs"] != {
                        "plan": plan["artifact_sha256"],
                        "parent": decision["parents"][signal],
                        "fold": fold,
                        "signal": signal,
                        "mode": mode,
                        "start": start,
                    } or any(
                        ep[k] != v for k, v in decision["starts"][arm][start].items()
                    ):
                        raise ValueError(
                            "Restart does not match the frozen fitting receipt"
                        )
                    restarts[fold][name] = {
                        "fit_sha256": rec["artifact_sha256"],
                        "selected": start == decision["winners"][arm],
                        "events": {
                            e: split_meal_replay(
                                ep, rows[e], split, decision["variances"]
                            )
                            for e in DOUBLE_PEAK_EVENTS
                        },
                    }
        gates[fold] = {}
        for arm, ep in models.items():
            selection = [{}, {}]
            for role, ids in (
                ("selection", split["selection_ids"]),
                ("omitted", split["assessment_ids"]),
            ):
                by_event = events[role].setdefault(arm, {})
                for event in ids:
                    if event in by_event or event in ep["fit_ids"]:
                        raise ValueError(
                            "Repeated or fitted event used for grid assessment"
                        )
                    saved = summary["events"][role][fold][event]
                    by_event[event] = {}
                    for signal in study.engine.SOURCES:
                        pair, result = compare(
                            rows[event],
                            ep,
                            signal,
                            decision["variances"],
                            saved["scores"][arm][signal],
                            saved["observed"],
                        )
                        by_event[event][signal] = result
                        if role == "selection" and signal == "simulated":
                            for dest, value in zip(selection, pair, strict=True):
                                dest[event] = value
            original, refined = (
                study.old.prior.previous.eligibility(
                    study.old.prior.scores.summarize(rows, subset), reference_score
                )
                for subset in selection
            )
            if original != decision["acceptance"][arm]:
                raise ValueError("Original selection gate differs")
            gates[fold][arm] = {
                "original": original,
                "refined": refined,
                "changed_checks": prior.differences(original, refined),
            }
    for arms in events.values():
        for by_event in arms.values():
            if by_event.keys() != rows.keys():
                raise ValueError("Incomplete public-event coverage")
    return sealed_write(
        root / "grid.json",
        {
            "protocol": "t2-peak-recovery-grid-2",
            "summary": summary["artifact_sha256"],
            "refinement_factor": FACTOR,
            "selection_gates": gates,
            "events": events,
            "double_peak_restart_replays": restarts,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.DEFAULT)
    parser.add_argument("--source", type=Path, default=study.old.DEFAULT)
    parser.add_argument("--reference", type=Path, default=study.old.prior.DEFAULT)
    args = parser.parse_args()
    print(run(args.root, args.source, args.reference)["artifact_sha256"])
