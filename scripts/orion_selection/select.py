"""Whole-event selector. Scientific and numerical decisions have different scopes."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import fmean

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.forecast_all import reference
from scripts.graph_release import locks
from scripts.orion_feedback import model

from . import base, blocks, phase

PROTOCOL = "nested-feedback-1"
ALL = (*base.PRIMARY, "phase", "linear")
PRODUCTS = ("ode", "numerical", "expanded", "expanded_numerical")


def identity():
    return (
        base.identity()
        | phase.identity()
        | {"selector": content_hash(Path(__file__).read_text())}
    )


def dispatch(arm, model_fit, request, target):
    """Apply the same strict input contract to all arms."""
    if "failure" in model_fit:
        raise ValueError(model_fit["failure"])
    if arm == "linear":
        curve = reference.predict(model_fit, request)
    elif arm == "phase":
        curve = phase.predict(model_fit, request)
    elif arm in base.PRIMARY:
        curve = model.predict(model_fit, request)
    else:
        raise ValueError("Unknown arm")
    if (
        set(curve) != {target}
        or len(curve[target]) != len(request["time"])
        or not np.isfinite(curve[target]).all()
        or curve[target][0] != request["initial"][target]
    ):
        raise ValueError("Unresolved prediction")
    return curve


def _evaluate(value, rows):
    target = value["target"]
    reports = {a: [] for a in ALL}
    for r in rows:
        req = inputs(r)
        for arm in ALL:
            try:
                curve = dispatch(arm, value["models"][arm], req, target)
                diff = (
                    np.asarray(curve[target][1:]) - r["targets"][target][1:]
                ) / value["sd"]
                mse = float(np.mean(np.square(diff)))
                if not math.isfinite(mse):
                    raise ValueError("Nonfinite loss")
                item = {"nmse": mse, "forecast": content_hash(curve)}
            except (ValueError, ArithmeticError) as exc:
                item = {"nmse": None, "error": str(exc)}
            reports[arm].append(item)
    return reports


def decide(scores, models):
    """A forecast baseline can win numerically without qualifying as an ODE."""
    good = {
        k: v for k, v in scores.items() if v is not None and "failure" not in models[k]
    }

    def choose(keys):
        eligible = [k for k in keys if k in good]
        if not eligible:
            return None
        return min(
            eligible, key=lambda k: (good[k], models[k]["complexity"]["estimated"])
        )

    def numerical(ode):
        if "linear" in good and (ode is None or good["linear"] < good[ode]):
            return "linear"
        return ode

    a = choose(base.PRIMARY)
    b = choose((*base.PRIMARY, "phase"))
    return {
        "ode": a,
        "numerical": numerical(a),
        "expanded": b,
        "expanded_numerical": numerical(b),
    }


def history(original: Path, extra: Path, value: dict) -> dict:
    """Bind the individual attempts, including work on rejected candidates."""
    totals = {a: 0 for a in ALL if a != "linear"}
    hashes = {}
    for directory in (original / "feedback", extra):
        plan = sealed_read(directory / "plan.json")
        if plan["config"]["training"] != value["training"]:
            raise ValueError("Start history from another subset")
        pin = plan["artifact_sha256"]

        def check(arm, label, folder=directory, parent=pin):
            item = sealed_read(folder / f"{label}.json")
            if item["plan"] != parent:
                raise ValueError("Mismatched optimizer stage")
            hashes[label] = item["artifact_sha256"]
            raw = item["value"]
            optimizer = raw if arm == "phase" else raw["optimizer"]
            totals[arm] += optimizer["evaluations"]
            return optimizer

        if directory == extra:
            if "work" in value["models"]["phase"]:
                for i in range(len(phase.STARTS) + 1):
                    check("phase", f"start-{i}")
        else:
            for a in base.PRIMARY:
                trials = [check(a, f"{a}-{i}") for i in range(len(model.STARTS))]
                if any(r["loss"] is not None for r in trials):
                    check(a, f"{a}-polish")
    for arm, count in totals.items():
        work = value["models"][arm].get("work")
        if work is not None and count != work["evaluations"]:
            raise ValueError("Inconsistent work count")
    return {"evaluations": totals, "stages": hashes}


def _resolve(rows, original, extra):
    src, target, _, _ = model.prepare(rows)
    records = {}
    costs = {arm: 0 for arm in ALL if arm != "linear"}
    inner = {}
    pieces = blocks.subsets(rows)
    for name, (train, hold) in pieces.items():
        value = base.slot(original / name, train)
        extra_model = phase.fit(train, extra / name)
        value = {**value, "models": value["models"] | {"phase": extra_model}}
        runs = history(original / name, extra / name, value)
        for a in costs:
            costs[a] += runs["evaluations"][a]
        records[name] = {
            "training": value["training"],
            "value": content_hash(value),
            "held": len(hold),
            "optimizer": runs,
        }
        if hold:
            inner[name] = _evaluate(value, [rows[i] for i in hold])
        else:
            final = value
    metrics = {}
    for a in ALL:
        v = [r["nmse"] for per_fold in inner.values() for r in per_fold[a]]
        if len(v) != len(rows):
            raise ValueError("Incomplete event partition")
        metrics[a] = fmean(sorted(v)) if None not in v else None
    choices = decide(metrics, final["models"])
    return model._seal(
        {
            "protocol": PROTOCOL,
            "target": target,
            "input": src,
            "code": content_hash(identity()),
            "training": content_hash(rows),
            "training_only": True,
            "choices": choices,
            "models": final["models"],
            "original": final["v1"],
            "decisions": {
                k: {
                    "status": "abstain"
                    if v is None
                    else "numerical_reference"
                    if v == "linear"
                    else "structural_candidate",
                    "arm": v,
                }
                for k, v in choices.items()
            },
            "evidence": {
                "scores": metrics,
                "inner": inner,
                "records": records,
                "evaluations": costs,
                "policy": base.POLICY,
            },
            "scope": "Numerical checks only. A reference cannot provide "
            "feedback pathway evidence. No automatic scientific approval.",
        }
    )


def resolve(rows, root, original, extra):
    """Separate checkpoint roots let each engine resume without retraining the other."""
    with _lock(root):
        code = identity()
        pin = locks.pin(
            root, {"training": content_hash(rows), "policy": base.POLICY}, code
        )
        # Reload each bound fit on resume, and replay its inner forecasts.
        item = _resolve(rows, original, extra)
        if code != identity():
            raise ValueError("Changed selection code")
        persisted = locks.stage(root, "decision", pin, lambda: item)
        if persisted != item:
            raise ValueError("Changed decision on resume")
        return item


def fit(rows: list[dict], *, checkpoint: Path) -> dict:
    """Use a distinct reusable checkpoint directory for each fitting subset."""
    return resolve(rows, checkpoint, checkpoint / "original", checkpoint / "phase")


def predict(
    bundle: dict, request: dict, *, product: str = "ode"
) -> dict[str, list[float]]:
    """Predict with the named locked product. Never silently change an arm."""
    if product not in PRODUCTS:
        raise ValueError("Unknown product")
    if (
        bundle.get("protocol") != PROTOCOL
        or bundle.get("code") != content_hash(identity())
        or bundle.get("artifact_sha256")
        != content_hash({k: v for k, v in bundle.items() if k != "artifact_sha256"})
    ):
        raise ValueError("Incompatible selection receipt")
    if bundle["choices"] != decide(bundle["evidence"]["scores"], bundle["models"]):
        raise ValueError("Inconsistent routing")
    arm = bundle["choices"][product]
    if arm is None:
        raise ValueError("No qualified candidate for this product")
    model.event(request, bundle["input"], bundle["target"], training=False)
    return dispatch(arm, bundle["models"][arm], request, bundle["target"])
