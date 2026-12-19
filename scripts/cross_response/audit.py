"""Audit the full fitted model with the original public, response and rollout checks."""

from __future__ import annotations

import numpy as np

from autoformalism.research import (
    common_admission,
    integrated_forecast,
    intervention_guards,
)
from autoformalism.staged_topology import content_hash
from scripts import orion_crossfit
from scripts.graph_release import guard_replay, protected

from . import measure, runtime, structure


def baseline(model: dict, rows: list[dict]) -> tuple[dict, dict]:
    """Resolve the failed response from all output pairs on this complement."""
    structure.verify(model)
    c, s, f = model["contract"], model["spec"], model["fit"]
    rp = common_admission.replay(s, f, rows, "train", c)
    if rp["reasons"] or not rp["curves"]:
        raise ValueError("Original decision failed measured replay")
    report = measure.describe(c, rows, rp, f["scales"])
    curves = {r["trajectory_id"]: r for r in rp["curves"]}
    return report, curves


def finding(model: dict, rows: list[dict]) -> dict:
    ref, curves = baseline(model, rows)
    queue = measure.priorities(ref)
    pair = queue[0] if queue else None
    return {
        "parent": model["artifact_sha256"],
        "nmse": ref["nmse"],
        "per_target": ref["per_target"],
        "counts": measure.counts(ref),
        "reversals": queue,
        "primary": pair,
        "contrast_companions": measure.related(ref, pair) if pair else [],
        "lower_bound": measure.fixed_control_bound(pair, ref, curves) if pair else None,
        "responses_sha256": content_hash(ref["contrasts"]),
    }


def _reported_domain(model, forecasts):
    for name, domain in model["contract"]["target_domains"].items():
        if domain not in {"positive", "nonnegative", "unspecified"}:
            raise ValueError("Unrecognized domain")
        for row in forecasts:
            guard_replay.validate(row[name], domain)


def inspect(
    model: dict, rows: list[dict], parent: dict, reference: dict, pair: dict
) -> dict:
    """No refitter can certify its own result. Replay using just authorized inputs."""
    structure.verify(model)
    if (
        model["contract"] != parent["contract"]
        or model["layout"] != parent["layout"]
        or model.get("guarded") != parent.get("guarded")
        or model.get("domain_policy") != parent.get("domain_policy")
        or model["fit"]["scales"] != reference["scales"]
        or model["fit"]["rk4_substeps"] != parent["fit"]["rk4_substeps"]
    ):
        raise ValueError("Inconsistent fitting contract or numerical grid")
    c, s, f = model["contract"], model["spec"], model["fit"]
    replay = common_admission.replay(s, f, rows, "train", c)
    if not replay["curves"]:
        return {
            "eligible": False,
            "protected": False,
            "reasons": replay["reasons"] or ["no_finite_replay"],
        }
    after = measure.describe(c, rows, replay, f["scales"])
    trial = measure.lookup(after, pair)
    violations = measure.preserved(reference, after, pair)
    contrast = after["contrasts"]
    reasons = set(violations + after["reasons"])
    if contrast["failures"] or contrast["unresolved"]:
        reasons.add("required response unresolved")
    graph = protected.review(model, rows)
    if not graph["admissible"]:
        reasons.add("effective graph inadmissible")
    review = common_admission.assess(c, s, f, rows)
    reasons.update(review["reasons"])
    if c.get("directions"):
        incumbent = common_admission.assess(c, parent["spec"], parent["fit"], rows)
        reasons.update(
            intervention_guards.losses(
                orion_crossfit._engine(parent, rows),
                {"audit": incumbent, "fit": parent["fit"]},
                {"audit": review, "fit": f},
            )
        )
    reasons.update(common_admission.qualify(c, s, f, rows, replay)["reasons"])
    predictions = [r["predicted"] for r in replay["curves"]]
    try:
        blind = runtime.predict(model, [integrated_forecast.inputs(r) for r in rows])
        if blind != predictions:
            reasons.add("input-only forecast changed")
        _reported_domain(model, blind)
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        reasons.add("forecast guard/" + str(exc)[:160])
    parent_curves = reference.get("curves")
    same = (
        {
            n: float(
                max(
                    np.max(np.abs(np.subtract(a["predicted"][n], b["predicted"][n])))
                    for a, b in zip(replay["curves"], parent_curves, strict=True)
                )
            )
            for n in c["targets"]
        }
        if parent_curves
        else {}
    )
    return {
        "protected": not reasons,
        "eligible": bool(not reasons and trial["resolved"]),
        "reasons": sorted(reasons),
        "lost": violations,
        "primary": trial,
        "companions": [
            measure.lookup(after, p) for p in measure.related(reference, pair)
        ],
        "counts": measure.counts(after),
        "nmse": after["nmse"],
        "per_target": after["per_target"],
        "grid_gap": replay["features"]["grid_gap"],
        "graph_admissible": graph["admissible"],
        "inactive": graph["inactive"],
        "forecast_sha256": content_hash(predictions),
        "max_abs_change": same,
    }


def assess(*args) -> dict:
    """Numerical domain failures leave a recorded rejection, never an issued model."""
    try:
        return inspect(*args)
    except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        return {
            "protected": False,
            "eligible": False,
            "reasons": [type(exc).__name__ + "/" + str(exc)[:160]],
        }
