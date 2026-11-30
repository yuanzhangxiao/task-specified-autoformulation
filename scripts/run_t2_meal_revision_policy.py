"""Compare equal-budget fit restarts, fixed equations and residual-guided revision."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import t2_meal_forecast_metrics as metrics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "output/t2-meal-revision-policy-20261129"
CONFIG = ROOT / "configs/t2_meal_revision_policy_v1.json"
ARMS = ("restarts", "fixed", "revision")
PARENT = "parent-start0"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _groups(config: dict) -> dict[str, list[str]]:
    groups = {k: [f"train_{v:03d}" for v in vs] for k, vs in config["groups"].items()}
    members = sorted(n for group in groups.values() for n in group)
    if members != [f"train_{i:03d}" for i in range(16)]:
        raise ValueError("Training groups must partition the 16-event pool")
    if any(len(row) != 4 or set(row) != set(groups) for row in config["folds"]):
        raise ValueError("Fitting, selection and assessment groups must be disjoint")
    scored = [g for row in config["folds"] for g in row[2:]]
    if sorted(scored) != sorted(groups):
        raise ValueError("Each event must receive one assessment")
    return groups


def nominate(
    rows: dict, attempted: set[str], sd: float, config: dict
) -> tuple[str, dict]:
    """Select a new equation from measured fitting residuals and unused families."""
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Positive fitting insulin scale required")
    meals = [r for r in rows.values() if r["meal_count"] > 0]
    if not meals:
        raise ValueError("No fitting meal to diagnose")
    reasons = {
        "timing": float(
            np.mean([max(-r["peak_time_error_min"], 0) for r in meals]) / 60
        ),
        "recovery": float(
            np.mean(
                [
                    abs(r["late_change_error"])
                    for r in meals
                    if r["late_change_error"] is not None
                ]
            )
            / sd
        ),
        "amplitude": float(np.mean([abs(r["rise_error"]) for r in meals]) / sd),
    }
    if not all(np.isfinite(list(reasons.values()))):
        raise ValueError("No finite fitting evidence for a revision")
    for reason in sorted(reasons, key=reasons.get, reverse=True):
        for family in config[reason]:
            if family not in attempted:
                return family, {"reason": reason, "normalized_errors": reasons}
    raise ValueError("No untried revision remains")


def _score(endpoint, rows, variances, engine, *, curves=False):
    results, traces, failed = {}, {}, {}
    for row in rows:
        eid = row["trajectory_id"]
        # Isolate the model interface from the future target data used in scoring.
        available = {**row, "targets": {n: [v[0]] for n, v in row["targets"].items()}}
        try:
            forecast = engine.predict(endpoint, available)
            if any(np.min(forecast[n]) < -1e-8 for n in metrics.TARGETS):
                raise ValueError("negative forecast")
            meal = row["inputs"]["meal_rate_g_per_min"]
            results[eid] = metrics.event_metrics(
                row["time"], meal, row["targets"], forecast, variances
            )
            if curves:
                traces[eid] = {
                    "time": np.asarray(row["time"]).tolist(),
                    "meal_rate": np.asarray(meal).tolist(),
                    "observed": {
                        k: np.asarray(v).tolist() for k, v in row["targets"].items()
                    },
                    "predicted": {
                        k: np.asarray(forecast[k]).tolist() for k in metrics.TARGETS
                    },
                }
        except (FloatingPointError, OverflowError, ValueError) as error:
            failed[eid] = str(error)
    return results, traces, failed


def _ranking(endpoint, rows, variances, engine) -> dict:
    if not endpoint["qualified"]:
        return {"score": None, "failed": {"fit": "unqualified fitting endpoint"}}
    events, _, failed = _score(endpoint, rows, variances, engine)
    summary = metrics.summarize_events(events) if events else {}
    score = (
        None if failed else metrics.selection_score(summary, np.sqrt(variances["I"]))
    )
    return {"score": score, "summary": summary, "events": events, "failed": failed}


def _best(entries: dict) -> str | None:
    accepted = [key for key, result in entries.items() if result["score"] is not None]
    return min(accepted, key=lambda k: entries[k]["score"], default=None)


def _endpoint(path, rows, family, start, limit, engine, plan_sha):
    inputs = {
        "family": family,
        "start": start,
        "budget": limit,
        "plan_sha256": plan_sha,
        "train_ids": [row["trajectory_id"] for row in rows],
    }
    if path.exists():
        receipt = sealed_read(path)
        if receipt["inputs"] != inputs:
            raise ValueError("Cached fit inputs differ")
        return receipt
    endpoint = engine.fit(rows, family, start, limit)
    if not 0 < endpoint["nfev"] <= limit:
        raise ValueError(
            "Fitter exceeded the registered allowance or made no evaluation"
        )
    return sealed_write(path, {"inputs": inputs, "endpoint": endpoint})


def _prepare(root: Path, config: dict, rows: dict, engine):
    _groups(config)
    if set(rows) != {f"train_{i:03d}" for i in range(16)}:
        raise ValueError("Only the complete 16-event training pool is supported")
    sources = [Path(__file__), Path(metrics.__file__), Path(engine.__file__)]
    return sealed_write(
        root / "plan.json",
        {
            "config": config,
            "training_sha256": content_sha256(rows),
            "code": {p.name: _hash(p) for p in sources},
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def _panel(root, name, ids, rows, config, plan_sha, engine):
    fitrows = [rows[n] for n in ids]
    variances = {
        n: float(
            np.var(np.concatenate([np.asarray(row["targets"][n]) for row in fitrows]))
        )
        for n in metrics.TARGETS
    }
    endpoints, records, fit_scores = {}, {}, {}
    requests = {}

    def acquire(family, start):
        key = f"{family}-start{start}"
        if key not in endpoints:
            receipt = _endpoint(
                root / "fits" / name / (key + ".json"),
                fitrows,
                family,
                start,
                config["residual_evaluations_per_fit"],
                engine,
                plan_sha,
            )
            records[key] = receipt["artifact_sha256"]
            endpoints[key] = receipt["endpoint"]
            fit_scores[key] = _ranking(endpoints[key], fitrows, variances, engine)
        return key

    pilot = acquire("parent", 0)
    requests["restarts"] = [pilot, acquire("parent", 1), acquire("parent", 2)]
    requests["fixed"] = [pilot, *(acquire(f, 0) for f in config["fixed"])]
    adaptive = [pilot]
    attempted, journal = {"parent"}, []
    for _ in range(config["fits_per_arm_per_fold"] - 1):
        incumbent = _best({k: fit_scores[k] for k in adaptive})
        if incumbent is None:
            family = next(f for f in config["fixed"] if f not in attempted)
            reason = {"reason": "fitting failed", "normalized_errors": {}}
        else:
            family, reason = nominate(
                fit_scores[incumbent]["events"],
                attempted,
                np.sqrt(variances["I"]),
                config,
            )
        journal.append({"incumbent": incumbent, "proposed": family, **reason})
        attempted.add(family)
        adaptive.append(acquire(family, 0))
    requests["revision"] = adaptive
    panel = sealed_write(
        root / "panels" / (name + ".json"),
        {
            "fit_ids": ids,
            "variances": variances,
            "plan_sha256": plan_sha,
            "requests": requests,
            "fit_digests": records,
            "nfev": {k: ep["nfev"] for k, ep in endpoints.items()},
            "fitting_metrics": fit_scores,
            "traces": journal,
        },
    )
    return panel, endpoints


def select(root: Path, config: dict, rows: dict, engine) -> dict:
    """Lock choices for all four rotations before the separate assessment stage."""
    plan = _prepare(root, config, rows, engine)
    groups = _groups(config)
    panels, episodes = {}, []
    for a, b, c, d in config["folds"]:
        name = a + b
        ids = groups[a] + groups[b]
        panel, endpoints = _panel(
            root, name, ids, rows, config, plan["artifact_sha256"], engine
        )
        panels[name] = panel["artifact_sha256"]
        for selection, assessment in ((c, d), (d, c)):
            batch = [rows[n] for n in groups[selection]]
            scores = {
                k: _ranking(ep, batch, panel["variances"], engine)
                for k, ep in endpoints.items()
            }
            arms = {}
            for arm, requested in panel["requests"].items():
                candidates = {k: scores[k] for k in requested}
                arms[arm] = {"fit": _best(candidates), "candidates": candidates}
            episodes.append(
                {
                    "episode": name + "-" + selection,
                    "panel": name,
                    "fit_ids": ids,
                    "selection_ids": groups[selection],
                    "assessment_ids": groups[assessment],
                    "arms": arms,
                }
            )
    return sealed_write(
        root / "choices.json",
        {
            "plan_sha256": plan["artifact_sha256"],
            "panels": panels,
            "episodes": episodes,
        },
    )


def assess(root: Path, config: dict, rows: dict, engine) -> dict:
    """Score frozen plans without using their outcomes to choose any fit."""
    plan = _prepare(root, config, rows, engine)
    choice = sealed_read(root / "choices.json")
    if plan["artifact_sha256"] != choice["plan_sha256"]:
        raise ValueError("Assessment choices do not match the frozen plan")
    outputs = {
        arm: {"events": {}, "choices": {}, "failed": {}, "nfev": 0, "fit_requests": 0}
        for arm in ARMS
    }
    for name, digest in choice["panels"].items():
        panel = sealed_read(root / "panels" / (name + ".json"))
        if panel["artifact_sha256"] != digest:
            raise ValueError("Panel provenance differs")
        for arm in ARMS:
            requests = panel["requests"][arm]
            outputs[arm]["fit_requests"] += len(requests)
            outputs[arm]["nfev"] += sum(panel["nfev"][key] for key in requests)
        for episode in (ep for ep in choice["episodes"] if ep["panel"] == name):
            ids = episode["assessment_ids"]
            for arm in ARMS:
                key = episode["arms"][arm]["fit"]
                dest = outputs[arm]
                dest["choices"][episode["episode"]] = key
                if key is None:
                    dest["failed"].update(
                        dict.fromkeys(ids, "no qualified model on selection")
                    )
                    continue
                receipt = sealed_read(root / "fits" / name / (key + ".json"))
                if receipt["artifact_sha256"] != panel["fit_digests"][key]:
                    raise ValueError("Chosen endpoint digest differs")
                values, traces, failed = _score(
                    receipt["endpoint"],
                    [rows[i] for i in ids],
                    panel["variances"],
                    engine,
                    curves=True,
                )
                sealed_write(
                    root / "curves" / episode["episode"] / (arm + ".json"),
                    {
                        "fit": key,
                        "events": traces,
                        "failed": failed,
                        "choices_sha256": choice["artifact_sha256"],
                    },
                )
                dest["events"].update(values)
                dest["failed"].update(failed)
    for arm in outputs.values():
        arm["assessment_attempted"] = len(arm["events"]) + len(arm["failed"])
        arm["assessment_qualified"] = len(arm["events"])
        arm["metrics"] = (
            metrics.summarize_events(arm["events"]) if arm["events"] else {}
        )
    return sealed_write(
        root / "summary.json",
        {
            "choices_sha256": choice["artifact_sha256"],
            "arms": outputs,
            "physical_distinct_fits": sum(
                len(sealed_read(root / "panels" / (k + ".json"))["nfev"])
                for k in choice["panels"]
            ),
            "protocol": config["protocol"],
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("select", "assess", "run"), default="run", nargs="?"
    )
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    from scripts import t2_meal_revision_fits as engine

    rows = engine.load_rows()
    config = json.loads(CONFIG.read_text())
    with _lock(args.root):
        if args.stage != "assess":
            select(args.root, config, rows, engine)
        if args.stage != "select":
            result = assess(args.root, config, rows, engine)
            print(
                json.dumps(
                    {k: a["metrics"] for k, a in result["arms"].items()}, indent=2
                )
            )


if __name__ == "__main__":
    main()
