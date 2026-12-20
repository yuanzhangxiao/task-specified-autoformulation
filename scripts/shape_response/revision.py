"""Checkpointed training-only response repair with a conservative fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import measure
from scripts.forecast_all import graph, issue, score
from scripts.graph_release import locks, release

from . import affine, criteria, landmarks, menu, profile


def identity():
    return {
        "driver": "response-split-v1",
        "forecast": issue.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in [
                Path(score.__file__),
                Path(measure.__file__),
                Path(__file__),
                *(
                    Path(__file__).with_name(key + ".py")
                    for key in (
                        "affine",
                        "anchors",
                        "cascade",
                        "coupling",
                        "criteria",
                        "landmarks",
                        "menu",
                        "profile",
                        "transfer",
                        "waves",
                    )
                ),
            ]
        },
    }


def _difference(left, right, scales):
    return max(
        float(np.max(abs(np.subtract(x[k], y[k]))) / s)
        for x, y in zip(left, right, strict=True)
        for k, s in scales.items()
    )


def _base(model, m, rows, events, scales):
    if m["muted_only"] is None:
        return affine.batch(m, events)
    old = model | {"scales": scales}
    parsed = solver._rows(rows, "train")
    low, high = (graph._grid(old, parsed, n) for n in (4, 8))
    if _difference(low, high, scales) > 1.0e-5:
        raise ArithmeticError("Original nonlinear response unresolved on replay")
    return high


def compact(d):
    return {k: v for k, v in d.items() if k != "events"}


def _trial(job, problem, rows, state):
    try:
        model = menu.fit(job, problem, rows)
        if not menu.stability(model):
            return {"failure": "unstable or inactive transfer", "fit": model}
        m, d = state["affine"], problem.d
        requests, off = state["events"], state["neutral"]
        low, high = (
            menu.response(m, d, model, requests, off, factor=k) for k in (2, 4)
        )
        scales = state["scales"]
        gap = _difference(low, high, scales)
        if gap > 1.0e-4:
            return {
                "failure": "inadequate temporal resolution",
                "grid_gap": gap,
                "fit": model,
            }
        checks = criteria.protected(rows, high, state["original"], scales, d)
        report = criteria.stage(rows, high, scales, d, state["domains"])
        review = criteria.review(state["prior"], report, checks)
        delta = {
            k: max(
                float(np.max(abs(np.subtract(x[k], y[k]))) / s)
                for x, y in zip(high, off, strict=True)
            )
            for k, s in scales.items()
        }
        if min(delta.values()) < 1.0e-5:
            review["reasons"].append("effect_unresolved")
        return {
            **model,
            "grid_gap": gap,
            "pulse_effect_sd": delta,
            "metrics": criteria.report(report),
            "review": review,
            "training_curves": content_hash(high),
        }
    except (ArithmeticError, np.linalg.LinAlgError) as err:
        return {"failure": str(err)}


def screen(model, rows):
    candidates = landmarks.support(rows)
    if not candidates:
        return {"reason": "no_repeated_one_sided_input"}
    if model is None or model["scope"]["basis"] != "parsed":
        return {"reason": "no_interpreted_parent"}
    scales = score._scales(rows)
    if min(scales.values()) <= 0:
        return {"reason": "constant_target"}
    if len(candidates) != 1:
        return {"reason": "multiple_eligible_drivers"}
    d = candidates[0]
    scope = model["scope"]
    required = set(scales) | {d["driver"]}
    if not all(required <= set(scope["permitted"][k]) for k in scales):
        return {"reason": "route_restricted"}
    events = [inputs(r) for r in rows]
    try:
        d = profile.normalize(rows, d)
        m = affine.compile_graph(model, pulse=d)
        base = _base(model, m, rows, events, scales)
        off = affine.batch(m, events, neutral=d)
    except (ValueError, ArithmeticError) as e:
        return {"reason": "unsupported_parent", "detail": str(e)}
    before = criteria.stage(rows, base, scales, d, scope["domains"])
    if not before["pulses"]["eligible"]:
        return {"reason": "no_repeated_error", "before": criteria.report(before)}
    return {
        "events": events,
        "driver": d,
        "affine": m,
        "scales": scales,
        "domains": scope["domains"],
        "prior": before,
        "original": base,
        "neutral": off,
    }


def _fit(model, rows, stage):
    state = screen(model, rows)
    if "reason" in state:
        return {"status": "unchanged", **state}
    d, m = state["driver"], state["affine"]
    problem = profile.Problem(m, rows, state["neutral"], d, state["scales"])
    design = stage("menu", lambda: menu.plans(m, rows, problem))
    trials = {
        k: stage(k, lambda job=job: _trial(job, problem, rows, state))
        for k, job in design["trials"].items()
    }

    def select(fn):
        return criteria.choose(trials, include=lambda r: fn(r["kind"], r["fit"]))

    chosen = criteria.choose(trials)
    alternatives = {
        "selected": chosen,
        "allow_losses": criteria.choose(trials, relax=True),
        "parallel": select(lambda kind, fit: kind == "parallel"),
        "no_activation": select(
            lambda kind, fit: kind == "coupled" and not fit["graph"]["adapt"]
        ),
        "coupled": select(lambda kind, fit: kind == "coupled"),
        "no_turns": criteria.choose(
            trials,
            include=lambda r: r["kind"] == "coupled" and not r["fit"]["anchored"],
        ),
    }
    return {
        "status": "revised" if chosen else "retained",
        "affine": m,
        "driver": compact(problem.d),
        "training_effects": d["events"],
        "domains": state["domains"],
        "scales": state["scales"],
        "prior": criteria.report(state["prior"]),
        "repeated": state["prior"]["pulses"]["repeated"],
        "alternatives": alternatives,
        "trials": trials,
        "menu": design,
        "curves_before": state["original"],
        "baseline": state["neutral"],
    }


def fit(root: Path, model, rows):
    config = {"model": content_hash(model), "rows": content_hash(rows)}
    with _lock(root):
        method = identity()
        plan = locks.pin(root, config, method)

        def stage(name, fn):
            return locks.stage(root, name, plan, fn)

        result = stage("result", lambda: _fit(model, rows, stage))
        if method != identity() or config != {
            "model": content_hash(model),
            "rows": content_hash(rows),
        }:
            raise ValueError("Method or inputs changed")
        return sealed_write(
            root / "export.json",
            {
                "plan": plan,
                "method": content_hash(method),
                "training_only": True,
                "source": config,
                "scientific_status": "unchanged_assessment",
                **result,
            },
        )


def check(export):
    if not (
        release._verified(export)
        and export["training_only"]
        and export["method"] == content_hash(identity())
        and export["scientific_status"] == "unchanged_assessment"
    ):
        raise ValueError("Unverified response change")


def forecast(export, requests: list[dict], arm="selected", factor=4):
    """Requires input designs and measured starts. No later target data."""
    check(export)
    if not requests or not (key := export.get("alternatives", {}).get(arm)):
        raise ValueError("Use earlier forecast for this comparison")
    a, d = export["affine"], export["driver"]
    neutral = affine.batch(a, requests, neutral=d)
    return menu.response(a, d, export["trials"][key], requests, neutral, factor=factor)
