"""Dispatch the registered basin and T2 training fits after an exact prefit screen."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from importlib.metadata import version
from math import isfinite
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import trajectory_nonnegative_fitting as bounded
from autoformalism.staged_topology import content_hash
from scripts import evidence_decision_panels as domain
from scripts import screen_evidence_incrementally as early
from scripts import screen_t2_disposal_dependencies as disposal
from scripts.construction_functions import file_hash
from scripts.matched_equation_experiment import _registered

ROOT = domain.OUTPUT / "accuracy-constrained-real-fits-20261129"


@dataclass
class Fit:
    """Original graph, function, optimizer starts, and permitted fitting events."""

    key: str
    domain: str
    family: str
    plan: str
    graph: dict
    formula: dict
    starts: dict
    budget: dict
    rows: list[dict]
    interpolation: dict
    nonnegative: list[str]


def intake() -> list[Fit]:
    """Load only pre-fit model plans and training observations for both studies."""
    t = _registered(domain.disposal.DEFAULT / "plan.json", domain.DISPOSAL_PLAN)
    jobs = []
    for panel in t["panels"]:
        pkt = _registered(
            domain.disposal.SOURCE / "packets" / f"{panel['packet_id']}.json",
            panel["packet"],
        )
        rows = pkt["train_rows"]
        if [r["trajectory_id"] for r in rows] != panel["fit_ids"]:
            raise ValueError("T2 fitting events differ")
        for alias, family in domain.T2_FORMS.items():
            c = panel["candidates"][family]
            if c["arm"] != "balanced" or c["law"] != family.removeprefix("balanced_"):
                raise ValueError("Expected the registered U = Uii + D family")
            jobs.append(
                Fit(
                    f"t2/{panel['panel_id']}/{alias}",
                    "t2",
                    c["law"],
                    t["artifact_sha256"],
                    c["graph"],
                    c["formula"],
                    c["starts"],
                    t["per_start_budget"],
                    rows,
                    pkt["interpolation"],
                    t["nonnegative_targets"],
                )
            )
    study = _registered(domain.BASIN_ROOT / "plan.json", domain.BASIN_STUDY)
    models = _registered(domain.BASIN_ROOT / "family/plan.json", study["model_plan"])
    train = _registered(domain.INPUTS / "train.json", domain.TRAIN)["train"][
        domain.BASIN
    ]
    if [r["trajectory_id"] for r in train] != study["events"] or study["starts"] != [
        None
    ]:
        raise ValueError("Unexpected basin event or start policy")
    for i, held in enumerate(study["events"]):
        rows = [r for r in train if r["trajectory_id"] != held]
        domain._valid_ids([r["trajectory_id"] for r in rows], [held], 5, 1)
        for alias, (idx, p) in domain.BASIN_FORMS.items():
            m = models["models"][idx]
            if (m["up"], m["down"], m["formula"]) != (p, p, domain.basin.formula(p, p)):
                raise ValueError(
                    "Expected registered threshold outlet and volume balance"
                )
            jobs.append(
                Fit(
                    f"basin/fold{i}/{alias}",
                    "basin",
                    alias,
                    models["artifact_sha256"],
                    models["graph"],
                    m["formula"],
                    {"original": m["formula"]["parameters"]},
                    models["budget"],
                    rows,
                    {},
                    ["h_down"],
                )
            )
    return jobs


def t2_screen(job: Fit, tol: float, limit: int | None) -> dict:
    """Short-circuit repeated argument signatures for the registered disposal law."""
    extra = domain.disposal.LAWS[job.family]
    rows = domain.rollout._rows(job.rows, "train")
    schedules, _ = disposal._schedules(job.graph, extra, rows, job.interpolation)
    signatures = (
        ((schedules[i][t], *(r.auxiliaries[n][t] for n in extra)), (i, t))
        for t in range(max(len(r.time) for r in rows))
        for i, r in enumerate(rows)
        if t < len(r.time)
    )

    def response(point):
        i, t = point
        return Fraction(rows[i].targets["U"][t]) - Fraction(
            rows[i].auxiliaries["Uii"][t]
        )

    result = early.equality_screen(signatures, response, tol, limit)
    if "witness" in result:
        result["witness"] = [
            [rows[i].trajectory_id, rows[i].time[t]] for i, t in result["witness"]
        ]
    return result


def select_jobs(
    jobs: list[Fit],
    objective: str,
    *,
    basin_m: float,
    t2_rate: float,
    limit: int | None = None,
) -> dict:
    """Make an executable queue. Unresolved checks always continue to fitting."""
    if objective not in ("forecast", "witness", "uniform-error"):
        raise ValueError("Unknown forecast objective")
    if not all(isfinite(x) and x >= 0 for x in (basin_m, t2_rate)):
        raise ValueError("Need finite nonnegative measurement tolerances")
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("Probe allowance must be a nonnegative integer")
    evidence, queue, intervals = {}, [], {}
    for job in jobs:
        if job.key in evidence:
            raise ValueError("Duplicate proposed fit")
        if any(not r["trajectory_id"].startswith("train_") for r in job.rows):
            raise ValueError("Prefit evidence requires training events")
        if objective == "forecast":
            result = {"status": "forecast_only"}
        elif job.domain == "t2":
            result = t2_screen(job, t2_rate, limit)
        elif job.domain == "basin":
            panel_id = (job.plan, tuple(r["trajectory_id"] for r in job.rows))
            if panel_id not in intervals:
                dry = domain.dry_intervals(job.rows)
                intervals[panel_id] = early.head_order(
                    [r for r in dry if min(r["heads"]) > basin_m]
                )
            power = domain.BASIN_FORMS[job.family][1]
            result = early.basin_screen(intervals[panel_id], power, basin_m, limit)
        else:
            raise ValueError("Unregistered domain")
        evidence[job.key] = result
        if result["status"] != "certified_reject":
            queue.append(job.key)
    return {"evidence": evidence, "queue": queue}


def _fit_start(job: Fit, form: dict) -> dict:
    """Use exactly the fitter and start budget of the original training study."""
    if job.domain == "basin":
        return domain.basin.fit_formula(job.graph, form, job.rows, **job.budget)
    return bounded.fit_nonnegative(
        job.graph, form, job.rows, targets=job.nonnegative, **job.budget
    )


def fit_job(folder: Path, job: Fit, design: str) -> dict:
    """Checkpoint each fit and replay its fixed parameters on training events."""
    y = "h_down" if job.domain == "basin" else "U"
    starts = {}
    for key, parameters in job.starts.items():
        form = job.formula | {"parameters": parameters}
        path = folder / f"{key}.json"
        tag = {
            "design": design,
            "key": job.key,
            "start": key,
            "formula": content_hash(form),
        }
        if path.exists():
            rec = sealed_read(path)
            if any(rec[k] != v for k, v in tag.items()):
                raise ValueError("Saved fit identity differs")
        else:
            fit = _fit_start(job, form)
            admissible = (
                domain.basin._admissible(fit)
                if job.domain == "basin"
                else (fit["status"] == "fitted")
            )
            worst = None
            if admissible:
                if (fit["graph_sha256"], fit["formula_sha256"]) != (
                    content_hash(job.graph),
                    content_hash(form),
                ):
                    raise ValueError("Unexpected fitted model")
                names = sorted(fit["scales"])
                check = domain.rollout._check_grid(
                    job.graph,
                    form,
                    domain.rollout._rows(job.rows, "train"),
                    fit["parameters"],
                    names,
                    np.array([fit["scales"][n] for n in names]),
                    curves=True,
                )
                admissible = check["status"] == "scored" and all(
                    check["negative_samples"][n] == 0 for n in job.nonnegative
                )
                if admissible:
                    worst = max(
                        float(
                            np.max(
                                np.abs(np.subtract(c["predicted"][y], c["observed"][y]))
                            )
                        )
                        for c in check["curves"]
                    )
            rec = sealed_write(
                path,
                tag
                | {
                    "fit": fit,
                    "admissible": admissible,
                    "max_sampled_absolute_error": worst,
                },
            )
        starts[key] = rec
    return starts


def witness_eligible(job: Fit, bound: dict, result: dict) -> bool:
    """Apply the original witness objective to one fitted endpoint."""
    if bound["status"] == "certified_reject":
        return False
    if job.domain == "t2":
        return True
    coefficient = result["parameters"]["k_outflow"]
    return coefficient >= bound["k_min"] and (
        bound["k_max"] is None or coefficient <= bound["k_max"]
    )


def dispatch(
    root: Path,
    objective: str,
    basin_m: float,
    t2_rate: float,
    limit: int | None,
    action: str,
) -> dict:
    """Freeze the queue before dispatch and optionally fit omitted controls."""
    if action not in ("queue", "fit", "verify"):
        raise ValueError("Unknown action")
    jobs = intake()
    with _lock(root):
        design = sealed_write(
            root / "design.json",
            {
                "protocol": "qualified-prefit-queue-1",
                "training_only": True,
                "versions": {p: version(p) for p in ("casadi", "numpy", "scipy")},
                "code": {
                    Path(m).name: file_hash(Path(m))
                    for m in (
                        __file__,
                        early.__file__,
                        domain.__file__,
                        disposal.__file__,
                        domain.disposal.__file__,
                        domain.basin.__file__,
                        bounded.__file__,
                        domain.rollout.__file__,
                    )
                },
                "inputs": {
                    j.key: {
                        "source_plan": j.plan,
                        "train": content_hash(j.rows),
                        "graph": content_hash(j.graph),
                        "formula": content_hash(j.formula),
                        "starts": content_hash(j.starts),
                        "budget": j.budget,
                    }
                    for j in jobs
                },
            },
        )
        config = {
            "objective": objective,
            "basin_m": basin_m,
            "t2_rate": t2_rate,
            "probe_limit": limit,
            "design": design["artifact_sha256"],
        }
        folder = root / "runs" / content_hash(config)
        plan = sealed_write(
            folder / "queue.json",
            config
            | select_jobs(
                jobs, objective, basin_m=basin_m, t2_rate=t2_rate, limit=limit
            ),
        )
        if action == "queue":
            return {"queue": plan["queue"], "queue_path": str(folder / "queue.json")}
        keys = set(plan["queue"])
        records, actionable = {}, {}
        for j in jobs:
            if j.key not in keys and action == "fit":
                continue
            recs = fit_job(root / "fits" / j.key, j, design["artifact_sha256"])
            tol = basin_m if j.domain == "basin" else t2_rate
            bound = plan["evidence"][j.key]
            if objective == "witness" and (
                action == "verify" or bound["status"] == "pending"
            ):
                # Recheck a limited or pruned queue against all registered evidence.
                if j.domain == "basin":
                    bound = domain.dry_check(
                        domain.dry_intervals(j.rows),
                        domain.BASIN_FORMS[j.family][1],
                        tol,
                    )
                else:
                    bound = t2_screen(j, tol, None)
            kept = {}
            for name, rec in recs.items():
                if not rec["admissible"]:
                    continue
                if (
                    objective == "uniform-error"
                    and rec["max_sampled_absolute_error"] > tol
                ):
                    continue
                if objective == "witness" and not witness_eligible(
                    j, bound, rec["fit"]
                ):
                    continue
                kept[name] = rec
            selected = min(
                kept, key=lambda k: (kept[k]["fit"]["training_nmse"], k), default=None
            )
            records[j.key] = {k: rec["artifact_sha256"] for k, rec in recs.items()}
            if selected:
                actionable[j.key] = {
                    "start": selected,
                    "fit": kept[selected]["artifact_sha256"],
                }
        if lost := actionable.keys() - keys:
            raise ValueError(
                f"Prefit and exhaustive endpoint qualification disagree: {lost}"
            )
        return sealed_write(
            folder / f"{action}.json",
            {
                "queue": plan["artifact_sha256"],
                "objective": objective,
                "mode": action,
                "candidates": len(jobs),
                "dispatched": len(records),
                "starts_evaluated_or_reused": sum(map(len, records.values())),
                "survivors_by_domain": dict(Counter(k.split("/")[0] for k in keys)),
                "postfit_eligible": actionable,
                "fits": records,
                "postfit_criterion": (
                    "Verified sampled training rollout with nonnegative targets"
                    + {
                        "forecast": "",
                        "witness": " and the registered witness checks",
                        "uniform-error": " and maximum target error within tolerance",
                    }[objective]
                ),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("queue", "fit", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--objective",
        choices=("forecast", "witness", "uniform-error"),
        default="forecast",
    )
    parser.add_argument("--basin-m", type=float, default=0.001)
    parser.add_argument("--t2-rate", type=float, default=disposal.SLACK)
    parser.add_argument("--probe-limit", type=int)
    args = parser.parse_args()
    out = dispatch(
        args.root,
        args.objective,
        args.basin_m,
        args.t2_rate,
        args.probe_limit,
        args.action,
    )
    print({k: v for k, v in out.items() if k not in ("fits", "postfit_eligible")})
    if "postfit_eligible" in out:
        print("Qualified training endpoints:", len(out["postfit_eligible"]))


if __name__ == "__main__":
    main()
