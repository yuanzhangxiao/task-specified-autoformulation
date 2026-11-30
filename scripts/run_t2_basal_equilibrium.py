"""Compare training-calibrated basal insulin with the matched T2 recovery equation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_meal_revision_policy as prior
from scripts import t2_meal_forecast_metrics as meal
from scripts import t2_meal_revision_fits as original

DEFAULT = prior.ROOT / "output/t2-basal-equilibrium-20261130"
CONFIG = prior.ROOT / "configs/t2_basal_equilibrium_v1.json"


def _fasting_stop(meal_rate, infusion_rate):
    """Return exclusive sample index at first positive input knot, or event length."""
    rates = np.asarray([meal_rate, infusion_rate], dtype=float)
    if rates.ndim != 2 or not np.isfinite(rates).all() or np.any(rates < 0):
        raise ValueError(
            "Fasting windows require nonnegative finite intervention rates"
        )
    positive = np.flatnonzero(np.any(rates > 0, axis=0))
    return int(positive[0]) if len(positive) else rates.shape[1]


def fasting_metrics(time, meal_rate, infusion_rate, observed_I, predicted_I) -> dict:
    """Measure fasting after initialization and until the first ramp begins."""
    time = np.asarray(time, dtype=float)
    actual, estimate = np.asarray([observed_I, predicted_I], dtype=float)
    if time.ndim != 1 or any(
        len(x) != len(time) for x in (meal_rate, infusion_rate, actual, estimate)
    ):
        raise ValueError("Fasting samples must share the event time axis")
    if np.any(np.diff(time) <= 0) or not np.isfinite([time, actual, estimate]).all():
        raise ValueError("Require finite samples and an increasing time grid")
    stop = _fasting_stop(meal_rate, infusion_rate)
    errors = estimate[1:stop] - actual[1:stop]
    return {
        "fasting_mae": float(np.mean(np.abs(errors))) if len(errors) else None,
        "fasting_samples": len(errors),
        "no_intervention": stop == len(time),
        "final_insulin_observed": float(actual[-1]),
        "final_insulin_predicted": float(estimate[-1]),
    }


def summarize_events(records: dict) -> dict:
    """Summarize all original meal outcomes plus equal-event fasting outcomes."""
    result = meal.summarize_events(records)
    fast = [r["fasting_mae"] for r in records.values() if r["fasting_mae"] is not None]
    ends = [
        abs(r["final_insulin_predicted"] - r["final_insulin_observed"])
        for r in records.values()
        if r["no_intervention"]
    ]
    return result | {
        "fasting_mae": float(np.mean(fast)) if fast else None,
        "fasting_events": len(fast),
        "no_intervention_end_mae": float(np.mean(ends)) if ends else None,
        "no_intervention_events": len(ends),
    }


def _scales(rows):
    variances = {
        k: float(np.var(np.concatenate([row["targets"][k] for row in rows])))
        for k in meal.TARGETS
    }
    fasting = []
    for row in rows:
        stop = _fasting_stop(
            row["inputs"][original.MEAL], row["inputs"][original.INFUSION]
        )
        if stop > 1:
            fasting.append(np.mean(row["targets"]["I"][1:stop]))
    if not fasting or min(variances.values()) <= 0 or np.mean(fasting) <= 0:
        raise ValueError(
            "Require positive fitting scales and informative fasting samples"
        )
    return {"variances": variances, "fasting_level": float(np.mean(fasting))}


def _score(endpoint, rows, scales, engine, *, curves=False):
    """Project allowed forecasts and then score against separately held observations."""
    events, trajectories, failures = {}, {}, {}
    for row in rows:
        key, time, inputs = row["trajectory_id"], row["time"], row["inputs"]
        allowed = {
            "trajectory_id": key,
            "time": time,
            "inputs": inputs,
            "auxiliaries": row["auxiliaries"],
            "targets": {n: [row["targets"][n][0]] for n in ("Gp", "I")},
        }
        try:
            predicted = engine.predict(endpoint, allowed)
            if any(np.min(predicted[k]) < -1e-8 for k in meal.TARGETS):
                raise ValueError("Negative target on the forecast grid")
            rate = inputs[original.MEAL]
            events[key] = meal.event_metrics(
                time, rate, row["targets"], predicted, scales["variances"]
            )
            events[key].update(
                fasting_metrics(
                    time,
                    rate,
                    inputs[original.INFUSION],
                    row["targets"]["I"],
                    predicted["I"],
                )
            )
            if curves:
                trajectories[key] = {
                    "time": list(time),
                    "meal_rate": list(rate),
                    "infusion_rate": list(inputs[original.INFUSION]),
                    "observed": {k: list(row["targets"][k]) for k in meal.TARGETS},
                    "predicted": {
                        k: np.asarray(predicted[k]).tolist() for k in meal.TARGETS
                    },
                }
        except (ValueError, ArithmeticError) as exc:
            events.pop(key, None)
            failures[key] = str(exc)
    summary = summarize_events(events) if events else {}
    return {"events": events, "metrics": summary, "failures": failures}, trajectories


def _rank(endpoint, rows, scales, engine):
    if not endpoint["qualified"]:
        return {"score": None, "failures": {"fit": "unqualified endpoint"}}
    result, _ = _score(endpoint, rows, scales, engine)
    m = result["metrics"]
    score = None
    if not result["failures"] and m["fasting_mae"] is not None:
        prior_score = meal.selection_score(m, np.sqrt(scales["variances"]["I"]))
        score = (
            4 * prior_score + (m["fasting_mae"] / scales["fasting_level"]) ** 2
        ) / 5
    return {"score": score, **result}


def prepare(root, config, rows, engine):
    prior._groups(config)
    if set(rows) != {f"train_{i:03d}" for i in range(16)}:
        raise ValueError("Require all sixteen public training events")
    return sealed_write(
        root / "plan.json",
        {
            "config": config,
            "training_sha256": content_sha256(rows),
            "code": {
                p.name: prior._hash(p)
                for p in map(
                    Path,
                    (
                        __file__,
                        engine.__file__,
                        original.__file__,
                        meal.__file__,
                        prior.__file__,
                    ),
                )
            },
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def _fits(root, name, ids, plan, config, rows, engine):
    fit_rows = [rows[n] for n in ids]
    scales = _scales(fit_rows)
    endpoints, digests, nfev = {}, {}, {}
    for arm, family in config["arms"].items():
        endpoints[arm] = {}
        for start in config["starts"]:
            key = f"{family}-start{start}"
            receipt = prior._endpoint(
                root / "fits" / name / (key + ".json"),
                fit_rows,
                family,
                start,
                config["residual_evaluations_per_fit"],
                engine,
                plan["artifact_sha256"],
            )
            ep = receipt["endpoint"]
            endpoints[arm][key] = ep
            digests[key] = receipt["artifact_sha256"]
            nfev[key] = ep["nfev"]
    panel = sealed_write(
        root / "panels" / (name + ".json"),
        {
            "plan_sha256": plan["artifact_sha256"],
            "fit_ids": ids,
            "fit_digests": digests,
            "nfev": nfev,
            "scales": scales,
            "requests": {arm: list(choices) for arm, choices in endpoints.items()},
        },
    )
    return panel, endpoints


def _choices(endpoints, selection_rows, scales, engine):
    result = {}
    for arm, candidates in endpoints.items():
        scores = {
            k: _rank(ep, selection_rows, scales, engine) for k, ep in candidates.items()
        }
        result[arm] = {"fit": prior._best(scores), "candidates": scores}
    return result


def select(root, config, rows, engine):
    plan = prepare(root, config, rows, engine)
    groups = prior._groups(config)
    panels, episodes = {}, []
    for a, b, c, d in config["folds"]:
        ids, name = groups[a] + groups[b], a + b
        panel, endpoints = _fits(root, name, ids, plan, config, rows, engine)
        panels[name] = panel["artifact_sha256"]
        for s, h in ((c, d), (d, c)):
            episodes.append(
                {
                    "episode": name + "-" + s,
                    "panel": name,
                    "fit_ids": ids,
                    "selection_ids": groups[s],
                    "assessment_ids": groups[h],
                    "arms": _choices(
                        endpoints, [rows[i] for i in groups[s]], panel["scales"], engine
                    ),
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


def assess(root, config, rows, engine):
    plan = prepare(root, config, rows, engine)
    choice = sealed_read(root / "choices.json")
    if choice["plan_sha256"] != plan["artifact_sha256"]:
        raise ValueError("Different plan used to select models")
    out = {
        arm: {"events": {}, "failures": {}, "choices": {}, "fit_requests": 0, "nfev": 0}
        for arm in config["arms"]
    }
    for name, digest in choice["panels"].items():
        panel = sealed_read(root / "panels" / (name + ".json"))
        if panel["artifact_sha256"] != digest:
            raise ValueError("Different panel than at selection")
        for arm, dest in out.items():
            keys = panel["requests"][arm]
            dest["fit_requests"] += len(keys)
            dest["nfev"] += sum(panel["nfev"][key] for key in keys)
            for ep in (e for e in choice["episodes"] if e["panel"] == name):
                key = ep["arms"][arm]["fit"]
                ids = ep["assessment_ids"]
                dest["choices"][ep["episode"]] = key
                if key is None:
                    dest["failures"].update(
                        dict.fromkeys(ids, "no model qualified on selection")
                    )
                    continue
                receipt = sealed_read(root / "fits" / name / (key + ".json"))
                if receipt["artifact_sha256"] != panel["fit_digests"][key]:
                    raise ValueError("Different endpoint than at selection")
                metrics, curves = _score(
                    receipt["endpoint"],
                    [rows[i] for i in ids],
                    panel["scales"],
                    engine,
                    curves=True,
                )
                sealed_write(
                    root / "curves" / ep["episode"] / (arm + ".json"),
                    {
                        "choices_sha256": choice["artifact_sha256"],
                        "fit": key,
                        "events": curves,
                        "failures": metrics["failures"],
                    },
                )
                dest["events"].update(metrics["events"])
                dest["failures"].update(metrics["failures"])
    for arm in out.values():
        if set(arm["events"]) | set(arm["failures"]) != set(rows):
            raise ValueError("Incomplete internal assessment")
        arm["assessment_attempted"] = len(rows)
        arm["assessment_qualified"] = len(arm["events"])
        arm["metrics"] = summarize_events(arm["events"]) if arm["events"] else {}
    return sealed_write(
        root / "summary.json",
        {"choices_sha256": choice["artifact_sha256"], "arms": out},
    )


def export(root, config, rows, engine):
    """Fit both prospectively named families to all training data under one rule."""
    plan = prepare(root, config, rows, engine)
    choice = sealed_read(root / "choices.json")
    if choice["plan_sha256"] != plan["artifact_sha256"]:
        raise ValueError("Deployment plan mismatch")
    ids = sorted(rows)
    panel, endpoints = _fits(root, "ALL", ids, plan, config, rows, engine)
    selections = _choices(endpoints, [rows[k] for k in ids], panel["scales"], engine)
    models = {}
    for arm, result in selections.items():
        key = result["fit"]
        if key is None:
            raise ValueError(f"No eligible all-training {arm} model")
        endpoint = endpoints[arm][key]
        model = sealed_write(
            root / "deployment" / arm / "model.json",
            {
                "plan_sha256": plan["artifact_sha256"],
                "panel_sha256": panel["artifact_sha256"],
                "fit_sha256": panel["fit_digests"][key],
                "fit": key,
                "endpoint": endpoint,
                "equations": engine.equations(endpoint["family"]),
                "training_selection": result,
                "training_metrics": result["candidates"][key]["metrics"],
                "constructor": "scripts/t2_basal_equilibrium_fits.py",
                "constructor_sha256": plan["code"][Path(engine.__file__).name],
            },
        )
        models[arm] = model["artifact_sha256"]
    return sealed_write(
        root / "deployment/manifest.json",
        {
            "models": models,
            "plan_sha256": plan["artifact_sha256"],
            "choices_sha256": choice["artifact_sha256"],
            "fit_ids": ids,
            "selection": "best five-component training score within each fixed family",
            "test_accessed": False,
            "official_validation_accessed": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("plan", "select", "assess", "export", "run"),
        default="run",
        nargs="?",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    from scripts import t2_basal_equilibrium_fits as engine

    config = json.loads(CONFIG.read_text())
    rows = original.load_rows()
    with _lock(args.root):
        if args.stage == "run":
            select(args.root, config, rows, engine)
            export(args.root, config, rows, engine)
            result = assess(args.root, config, rows, engine)
        else:
            acts = {
                "plan": prepare,
                "select": select,
                "assess": assess,
                "export": export,
            }
            result = acts[args.stage](args.root, config, rows, engine)
    print(
        json.dumps({"stage": args.stage, "artifact_sha256": result["artifact_sha256"]})
    )


if __name__ == "__main__":
    main()
