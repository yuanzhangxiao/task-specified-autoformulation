"""Cross-validate six suppression gains with every other basal coefficient fixed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock, content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import run_t2_insulin_undershoot as trial
from scripts import t2_insulin_undershoot_fits as engine
from scripts import validate_t2_insulin_undershoot as metrics

GAINS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
POLICIES = ("gain_zero", "nmse", "observed_nadir_mae")


def source_endpoint(root: Path, episode: dict, panel: dict, rows: dict) -> dict | None:
    """Attach the fitting-panel glucose reference to the frozen selected parent."""
    key = episode["arms"]["parent"]["fit"]
    if key is None:
        return None
    rec = sealed_read(root / "fits" / episode["panel"] / f"{key}.json")
    endpoint = rec["endpoint"]
    if (
        panel["fit_digests"][key] != rec["artifact_sha256"]
        or panel["fit_ids"] != episode["fit_ids"]
        or endpoint["fit_ids"] != episode["fit_ids"]
        or endpoint["family"] != "basal"
        or not endpoint["qualified"]
    ):
        raise ValueError("Selected basal endpoint differs from its fitting panel")
    insulin, glucose = engine.fasting_references([rows[i] for i in episode["fit_ids"]])
    if (
        insulin != endpoint["basal_calibration"]
        or insulin["basal_level"] != endpoint["basal_level"]
    ):
        raise ValueError("Basal calibration differs")
    return endpoint | {
        "family": "glucose_suppression",
        "fasting_glucose": glucose["fasting_glucose"],
        "glucose_calibration": glucose,
    }


def gain_choice(candidates: list[dict], policy: str) -> float | None:
    """Eligible gains forecast all four events. Exact ties go to the smaller gain."""
    if policy not in POLICIES:
        raise ValueError("Unknown gain policy")
    choices = [
        c
        for c in candidates
        if c["complete"] and (policy != "gain_zero" or c["gain"] == 0)
    ]
    if not choices:
        return None
    loss = "nmse" if policy == "gain_zero" else policy
    return min(choices, key=lambda c: (c["metrics"][loss], c["gain"]))["gain"]


def summarize(events: dict) -> dict:
    """Equal-event mean errors and detection and timing on matched physical events."""
    if not events:
        return {}
    main = trial.basal.summarize_events(events)
    dips = [e["undershoot"] for e in events.values()]
    timing = [
        abs(d["predicted_nadir_time_min"] - d["observed_nadir_time_min"])
        for d in dips
        if d["captured"]
    ]
    return main | {
        "undershoot_depth_mae": float(
            np.mean([abs(d["predicted_depth"] - d["observed_depth"]) for d in dips])
        ),
        "observed_nadir_mae": float(
            np.mean([abs(d["error_at_observed_nadir"]) for d in dips])
        ),
        "observed_dips": sum(d["observed_depth"] > metrics.THRESHOLD for d in dips),
        "captured": len(timing),
        "false_positives": sum(d["false_positive"] for d in dips),
        "captured_nadir_time_mae_min": float(np.mean(timing)) if timing else None,
    }


def _score(
    dest: Path,
    role: str,
    binding: str,
    ep: dict,
    endpoint: dict,
    gain: float,
    rows: dict,
    scales: dict,
) -> dict:
    ids = ep[role + "_ids"]
    path = dest / role / ep["episode"] / f"gain-{gain:g}.json"
    inputs = {
        "binding_sha256": binding,
        "episode": ep["episode"],
        "ids": ids,
        "gain": gain,
    }
    if path.exists():
        rec = sealed_read(path)
        if rec["inputs"] != inputs:
            raise ValueError("Gain forecast identity changed")
        return rec
    model = endpoint | {
        "parameters": endpoint["parameters"] | {"suppression_gain": gain}
    }
    scores, curves = trial.basal._score(
        model, [rows[i] for i in ids], scales, engine, curves=True
    )
    for key, curve in curves.items():
        scores["events"][key]["undershoot"] = metrics.undershoot(
            curve["time"],
            curve["observed"]["I"],
            curve["predicted"]["I"],
            model["basal_level"],
        )
    return sealed_write(
        path,
        {
            "inputs": inputs,
            "complete": len(scores["events"]) == len(ids) == 4,
            "gain": gain,
            "events": scores["events"],
            "failures": scores["failures"],
            "metrics": summarize(scores["events"]),
            "event_forecasts": len(ids),
        },
    )


def run(root: Path, dest: Path) -> dict:
    """Lock every gain choice before evaluating any episode's assessment outcomes."""
    train = engine.load_rows()
    plan = sealed_read(root / "plan.json")
    choices = sealed_read(root / "choices.json")
    if (
        plan["training_sha256"] != content_sha256(train)
        or choices["plan_sha256"] != plan["artifact_sha256"]
    ):
        raise ValueError("Training events or source choices changed")
    sources = [
        Path(f)
        for f in (
            engine.__file__,
            engine.ode.__file__,
            trial.basal.__file__,
            trial.basal.meal.__file__,
            engine.basal.__file__,
        )
    ]
    if any(trial.basal.prior._hash(p) != plan["code"][p.name] for p in sources):
        raise ValueError("Forecast code differs from the frozen training plan")
    settings = sealed_write(
        dest / "plan.json",
        {
            "source_choices_sha256": choices["artifact_sha256"],
            "gain_grid": list(GAINS),
            "policies": list(POLICIES),
            "tie": "smaller gain",
            "code": {
                p.name: trial.basal.prior._hash(p)
                for p in (Path(__file__), Path(metrics.__file__), *sources)
            },
            "observed_nadir_mae": (
                "Event mean absolute error at first post-initial observed minimum"
            ),
            "required_selection_events": 4,
            "optimizer_calls": 0,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )
    panels, endpoints, decisions = {}, {}, {}
    selections = 0
    for ep in choices["episodes"]:
        name = ep["episode"]
        ids = [*ep["fit_ids"], *ep["selection_ids"], *ep["assessment_ids"]]
        if (
            len(ids) != len(set(ids))
            or set(ids) != set(train)
            or len(ep["selection_ids"]) != 4
            or len(ep["assessment_ids"]) != 4
        ):
            raise ValueError(
                "Gain selection and assessment must use disjoint four-event groups"
            )
        panel = sealed_read(root / "panels" / (ep["panel"] + ".json"))
        if panel["artifact_sha256"] != choices["panels"][ep["panel"]]:
            raise ValueError("Wrong original panel")
        panels[name] = panel
        ep_model = endpoints[name] = source_endpoint(root, ep, panel, train)
        trials = (
            []
            if ep_model is None
            else [
                _score(
                    dest,
                    "selection",
                    settings["artifact_sha256"],
                    ep,
                    ep_model,
                    k,
                    train,
                    panel["scales"],
                )
                for k in GAINS
            ]
        )
        selections += sum(t["event_forecasts"] for t in trials)
        decisions[name] = {
            "basal_start": ep["arms"]["parent"]["fit"],
            "selection_ids": ep["selection_ids"],
            "assessment_ids": ep["assessment_ids"],
            "gain": {policy: gain_choice(trials, policy) for policy in POLICIES},
            "scores": [t["artifact_sha256"] for t in trials],
        }
    lock = sealed_write(
        dest / "choices.json",
        {"plan_sha256": settings["artifact_sha256"], "episodes": decisions},
    )
    results = {p: {"events": {}, "failures": {}} for p in POLICIES}
    n_assessment = 0
    for ep in choices["episodes"]:
        name = ep["episode"]
        chosen = decisions[name]["gain"]
        selected_gains = sorted({k for k in chosen.values() if k is not None})
        scores = {
            k: _score(
                dest,
                "assessment",
                lock["artifact_sha256"],
                ep,
                endpoints[name],
                k,
                train,
                panels[name]["scales"],
            )
            for k in selected_gains
        }
        n_assessment += sum(t["event_forecasts"] for t in scores.values())
        for policy, k in chosen.items():
            arm = results[policy]
            if k is None:
                arm["failures"].update(
                    dict.fromkeys(ep["assessment_ids"], "no eligible selection")
                )
                continue
            arm["events"].update(scores[k]["events"])
            arm["failures"].update(scores[k]["failures"])
    intersection = sorted(
        set.intersection(*(set(a["events"]) for a in results.values()))
    )
    for arm in results.values():
        if set(arm["events"]) | set(arm["failures"]) != set(train):
            raise ValueError("Incomplete assessment coverage")
        arm["metrics"] = summarize({k: arm["events"][k] for k in intersection})
    return sealed_write(
        dest / "summary.json",
        {
            "choices_sha256": lock["artifact_sha256"],
            "policies": results,
            "common_events": intersection,
            "selection_event_forecasts": selections,
            "distinct_assessment_event_forecasts": n_assessment,
            "optimizer_calls": 0,
            "official_validation_accessed": False,
            "test_accessed": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=trial.DEFAULT)
    args = parser.parse_args()
    dest = args.root / "fixed-gain"
    with _lock(dest):
        result = run(args.root, dest)
    print(
        json.dumps({p: r["metrics"] for p, r in result["policies"].items()}, indent=2)
    )


if __name__ == "__main__":
    main()
