"""Check fresh prefit-queue endpoints against original training-selection forecasts."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts import basin_family_stability as basin
from scripts import evidence_decision_panels as archive
from scripts import run_screened_family_fits as run
from scripts.construction_functions import file_hash
from scripts.matched_equation_experiment import _registered


def score(root: Path, objective: str, basin_m: float = 0.001) -> dict:
    """Freeze training-selection forecasts before reading reference NMSEs."""
    if objective not in ("forecast", "witness"):
        raise ValueError("Reference study used forecast and witness objectives")
    fitted = run.dispatch(root, objective, basin_m, run.disposal.SLACK, None, "fit")
    jobs = {j.key: j for j in run.intake()}
    base = _registered(archive.disposal.DEFAULT / "plan.json", archive.DISPOSAL_PLAN)
    selections = {}
    for p in base["panels"]:
        packet = _registered(
            archive.disposal.SOURCE / "packets" / f"{p['other_packet_id']}.json",
            p["other_packet"],
        )
        if content_hash(packet["train_rows"]) != p["opposite_sha256"]:
            raise ValueError("T2 training selection pool differs")
        events = {r["trajectory_id"]: r for r in packet["train_rows"]}
        for i, rotation in enumerate(p["choice_rotations"]):
            ids = rotation["selection_ids"]
            archive._valid_ids(p["fit_ids"], ids, 8, 4)
            selections[f"t2/{p['panel_id']}/r{i}"] = [events[k] for k in ids]
    basin_events = _registered(archive.INPUTS / "train.json", archive.TRAIN)["train"][
        archive.BASIN
    ]
    for i, event in enumerate(basin_events):
        selections[f"basin/fold{i}"] = [event]
    forecasts = {}
    for label, rows in selections.items():
        t2 = label.startswith("t2/")
        cohort = label.rsplit("/", 1)[0] if t2 else label
        scores = {}
        for alias in ("simple", "extended"):
            key = f"{cohort}/{alias}"
            chosen = fitted["postfit_eligible"].get(key)
            scores[alias] = None
            if chosen is None:
                continue
            j = jobs[key]
            rec = _registered(
                root / "fits" / key / f"{chosen['start']}.json", chosen["fit"]
            )
            form = j.formula | {"parameters": j.starts[chosen["start"]]}
            if t2:
                data = [
                    archive.disposal.prior._forecast(
                        j.graph, form, rec["fit"], r, j.nonnegative
                    )
                    for r in rows
                ]
                if all(d["status"] == "scored" for d in data):
                    scores[alias] = mean(d["nmse"] for d in data)
            else:
                archive._valid_ids(
                    [r["trajectory_id"] for r in j.rows],
                    [rows[0]["trajectory_id"]],
                    5,
                    1,
                )
                d = basin._held_score(j.graph, form, rec["fit"], rows[0])
                if d["status"] == "scored" and d["negative_samples"]["h_down"] == 0:
                    scores[alias] = d["pooled_nmse"]
        forecasts[label] = scores
    with _lock(root):
        folder = root / "selection" / fitted["artifact_sha256"]
        fresh = sealed_write(
            folder / "fresh.json",
            {
                "fit_stage": fitted["artifact_sha256"],
                "code": file_hash(Path(__file__)),
                "scores": forecasts,
            },
        )
        metric = "raw_selection_loss" if objective == "forecast" else "selection_loss"
        differences = {"basin": [], "t2": []}
        best = {"basin": [], "t2": []}
        for ref in [*archive._t2_panels(), *archive._basin_panels(basin_m)]:
            label = ref["panel_id"]
            sample = []
            for alias, value in forecasts[label].items():
                original = ref["candidates"][alias][metric]
                if (value is None) != (original is None):
                    raise ValueError(
                        f"Selection qualification differs for {label}/{alias}"
                    )
                if value is not None:
                    differences[ref["benchmark"]].append(abs(value - original))
                    sample.append(value)
            if sample:
                best[ref["benchmark"]].append(min(sample))
        return sealed_write(
            folder / "comparison.json",
            {
                "forecasts": fresh["artifact_sha256"],
                "objective": objective,
                "basin_tolerance_m": basin_m,
                "train_only": True,
                "families_qualified_by_domain": {
                    k: len(v) for k, v in differences.items()
                },
                "panels_returning_model_by_domain": {
                    k: len(v) for k, v in best.items()
                },
                "mean_selected_training_selection_nmse": {
                    k: mean(v) if v else None for k, v in best.items()
                },
                "maximum_absolute_score_difference_from_archive": {
                    k: max(v, default=None) for k, v in differences.items()
                },
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    cli.add_argument("--objective", choices=("forecast", "witness"), default="forecast")
    cli.add_argument("--basin-m", type=float, default=0.001)
    args = cli.parse_args()
    print(score(args.root, args.objective, args.basin_m))
