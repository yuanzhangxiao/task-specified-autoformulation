"""Audit the order test, separate feasibility fits and locked paired forecasts."""

from __future__ import annotations

from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.rebuttal.prefit_replay import sealed_read

from . import feedback, paired_outcomes, paired_starts, return_study


def difference(pair: dict, measurements: bool) -> np.ndarray:
    """Use the value from the lower start minus the value from the higher start."""
    low, high = pair["low"], pair["high"]
    if not measurements:
        low, high = low["predicted"], high["predicted"]
    return np.subtract(low, high)


def checked_pairs(scores: dict, predictions: dict, sd: float) -> dict:
    """Recompute all paired errors, including the original order restrictions."""
    truth = scores["target"]
    if scores["norm"] != sd or set(predictions) != set(scores["results"]):
        raise ValueError("Changed training scale or incomplete comparison")
    limits = paired_outcomes.limits(truth, sd)
    if limits != scores["limits"]:
        raise ValueError("Different order bounds")
    summaries = {}
    for name, rows in predictions.items():
        evidence = paired_outcomes.measure(truth, rows, sd)
        if evidence["review"] or evidence != scores["results"][name]:
            raise ValueError("Unverified trajectory or changed score")
        summaries[name] = {k: evidence[k] for k in ("mean", "contrast")}
    records = []
    for i, pair in enumerate(truth):
        signals = {"observed": difference(pair, True)}
        signals.update(
            {name: difference(rows[i], False) for name, rows in predictions.items()}
        )
        loss = {
            k: {m: scores["results"][k]["pairs"][i][m] for m in ("mean", "contrast")}
            for k in predictions
        }
        for k in predictions:
            error = (signals[k][1:] - signals["observed"][1:]) / sd
            if not np.isclose(
                np.mean(error**2), loss[k]["contrast"], rtol=1e-12, atol=1e-15
            ):
                raise ValueError("Stored difference score changed")
        records.append(
            {
                "curves": {k: z.tolist() for k, z in signals.items()},
                "levels": {
                    side: {
                        "observed": pair[side],
                        **{k: v[i][side]["predicted"] for k, v in predictions.items()},
                    }
                    for side in paired_outcomes.SIDES
                },
                "peaks": {k: float(z[1:].max() / sd) for k, z in signals.items()},
                "loss": loss,
            }
        )
    primary = scores["decisions"]["complete"]
    for name in ("observed", *predictions):
        v = summaries.setdefault(name, {})
        v["reversals"] = sum(d["peaks"][name] > 2 * feedback.TOL for d in records)
        v["peak_sd"] = fmean(d["peaks"][name] for d in records)
        if name != "observed":
            for metric in ("mean", "contrast"):
                v[metric + "_wins"] = sum(
                    d["loss"][name][metric] < d["loss"][primary][metric] - 1e-8
                    for d in records
                )
    return {"summary": summaries, "pairs": records, "scale": sd, "bounds": limits}


def after_input(row: dict, time: list[float], sd: float) -> dict:
    """Measure error after the command changes, with decisions held fixed."""
    u = np.asarray(row["input"])
    if (
        not len(u)
        or u.shape != (len(time),)
        or not np.isfinite(u).all()
        or not 0 < sd < np.inf
    ):
        raise ValueError("Expected one finite input at each time and a positive scale")
    changed = np.flatnonzero(u != u[0])
    if not len(changed):
        return {}
    start = int(changed[0])
    early = np.max(np.array(row["curves"]["observed"][:start])) > 2 * feedback.TOL * sd
    losses = {}
    for model in row["loss"]:
        residuals = []
        for side in row["levels"].values():
            z = np.subtract(side[model], side["observed"])[start:] / sd
            residuals.append(float(np.mean(z**2)))
        losses[model] = fmean(residuals)
    return {
        "first_changed_knot": time[start],
        "crossed_before_change": bool(early),
        "nmse": losses,
    }


def prospective(root: Path, public: Path, name: str, decision: dict) -> dict:
    """Check the same training decision, schedules, forecasts and scoring receipts."""
    _, pairs, conf, fore = paired_starts.locked(
        root / (name + "-paired"), public, root / name, root / (name + "-return")
    )
    folder = root / (name + "-scored")
    plan = sealed_read(folder / "plan.json")
    result = sealed_read(folder / "results.json")
    if (
        result["plan"] != plan["artifact_sha256"]
        or result["issued"] != fore["artifact_sha256"]
        or plan["config"]["issued"] != result["issued"]
        or conf["decision"] != decision["artifact_sha256"]
        or result["decisions"] != decision["choices"]
    ):
        raise ValueError("Broken link between decision, predictions and scores")
    sd = decision["observation"]["tolerance"] / feedback.TOL
    if not np.isclose(sd, result["norm"], rtol=1e-13, atol=0):
        raise ValueError("Different normalization")
    brief = checked_pairs(result, fore["predictions"], result["norm"])
    for row, schedule in zip(brief["pairs"], pairs, strict=True):
        row["shape"] = schedule["shape"]
        row["input"] = next(iter(schedule["low"]["inputs"].values()))
        row["post_input"] = after_input(row, schedule["low"]["time"], sd)
    return brief | {
        "time": pairs[0]["low"]["time"],
        "issued": result["issued"],
        "score": result["artifact_sha256"],
    }


def overlaps(rows: list[dict], decision: dict, points: dict) -> list[dict]:
    """Display only the common input history preceding each robust reversal."""
    source = {row["trajectory_id"]: row for row in rows}
    results = []
    for witness in decision["observation"]["reversals"]:
        names = (witness["low"], witness["high"])
        length = witness["sample"] + 1
        left, right = [source[n] for n in names]
        clock = left["time"][:length]
        if (
            clock != right["time"][:length]
            or clock[-1] != witness["time"]
            or any(
                v[:length] != right["inputs"][key][:length]
                for key, v in left["inputs"].items()
            )
        ):
            raise ValueError(
                "Reversal requires a shared input up to the specified time"
            )
        gap = np.subtract(
            *(next(iter(e["targets"].values()))[:length] for e in (left, right))
        )
        if gap[0] >= 0 or gap[-1] != witness["gap"]:
            raise ValueError("Different initial ordering or reversal size")
        lines = {"observed": gap.tolist()}
        for role in ("complete", "feedback", "constrained"):
            k = decision["choices"]["feedback" if role == "constrained" else role]
            if role == "constrained":
                if not points.get(k, {}).get("qualified"):
                    continue
                fit = points[k]["replay"]
            else:
                fit = decision["trials"][k]["result"]
            lines[role] = np.subtract(
                *(fit["curves"][n]["predicted"][:length] for n in names)
            ).tolist()
        results.append({"events": names, "time": clock, "differences": lines})
    return results


def panel(root: Path, name: str, public: Path, paired: bool) -> dict:
    """Keep constrained feasibility fits distinct from prospective decisions."""
    rows, decision = return_study.locked_decision(
        root / (name + "-return"), public, root / name
    )
    path = root / (name + "-feasible")
    conf = sealed_read(path / "plan.json")
    feasibility = sealed_read(path / "results.json")
    if (
        feasibility["plan"] != conf["artifact_sha256"]
        or conf["config"]["training_decision"] != decision["artifact_sha256"]
        or feasibility["eligible_for_selection"] is not False
    ):
        raise ValueError("Incorrect training-only control")
    points = feasibility["points"]
    trials = decision["trials"]
    return {
        "choices": decision["choices"],
        "training": {
            k: {
                "mean": v["result"]["mean"],
                "addition": v.get("addition"),
                "model": v["model"],
            }
            for k, v in trials.items()
        },
        "status": decision["observation"]["status"],
        "deletions": decision["deletions"],
        "witnesses": overlaps(rows, decision, points),
        "tolerance": feedback.TOL,
        "feasibility": {
            k: {
                key: value
                for key, value in point.items()
                if key in ("calls", "status", "verified_gap", "model", "qualified")
            }
            | {"mean": point.get("replay", {}).get("mean")}
            for k, point in points.items()
        },
        "prospective": prospective(root, public, name, decision) if paired else None,
        "receipts": [decision["artifact_sha256"], feasibility["artifact_sha256"]],
    }


def csv_records(systems: dict) -> list[dict]:
    """Keep the pair as one unit, averaging both starts with equal weight."""
    out = []
    for name, test in systems.items():
        result = test["prospective"]
        if result is None:
            continue
        for i, row in enumerate(result["pairs"]):
            for model, loss in row["loss"].items():
                out.append(
                    {
                        "system": name,
                        "schedule": i + 1,
                        "shape": row["shape"],
                        "model": model,
                        "selected": model == test["choices"]["triggered"],
                        "mean_nmse": loss["mean"],
                        "difference_nmse": loss["contrast"],
                        "first_changed_knot": row.get("post_input", {}).get(
                            "first_changed_knot"
                        ),
                        "observed_crossed_before_change": row.get("post_input", {}).get(
                            "crossed_before_change"
                        ),
                        "post_input_nmse": row.get("post_input", {})
                        .get("nmse", {})
                        .get(model),
                        "observed_peak_gap_sd": row["peaks"]["observed"],
                        "predicted_peak_gap_sd": row["peaks"][model],
                        "threshold_sd": 2 * test["tolerance"],
                    }
                )
    return out
