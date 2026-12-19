"""Separate necessary responses on fitting events from Bayesian comparison.

Use only shared, deterministic initializations and known input histories.
The screen constrains graphs. It never certifies fitted coefficients, counts
an intervention twice or forces a direct edge to the measured variable.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.special import logsumexp

from autoformalism.research import specification_revision as revision
from autoformalism.research.public_freeze_policy import _ancestors
from autoformalism.research.trajectory_function_fitting import _rows
from scripts import history_certificate as history
from scripts import recovery_evidence as evidence
from scripts import response_resolution as rr


def _prefix_bounds(events: list) -> dict[str, float]:
    """Report the largest half-gap *before* any supplied histories separate."""
    bounds = dict.fromkeys(events[0].targets, 0.0)
    for a, b in combinations(events, 2):
        if (
            a.time != b.time
            or a.covariates != b.covariates
            or any(a.targets[n][0] != b.targets[n][0] for n in bounds)
        ):
            continue
        left, right = a.inputs | a.auxiliaries, b.inputs | b.auxiliaries
        end = len(a.time)
        for name in left:
            changes = np.flatnonzero(np.not_equal(left[name], right[name]))
            if len(changes):
                end = min(end, int(changes[0]))
        for n in bounds:
            gap = abs(np.subtract(a.targets[n][:end], b.targets[n][:end]))
            bounds[n] = max(bounds[n], float(gap.max(initial=0)) / 2)
    return bounds


def _capabilities(spec: dict, events: list, scales: dict) -> dict:
    """Overapproximate ongoing paths and paths through any dynamic state.

    A differential output counts as memory itself. Never infer that a
    particular hidden mediator is necessary. All allowed initial channels,
    including the changing input's initial value, match in each witness.
    """
    graph = spec["graph"]
    edges = graph["sources"]
    result = {}
    for target, _, drivers, _ in history._scope(spec, events, scales):
        states = _ancestors(target, edges)[0]
        dynamic = states.intersection(graph["initializers"])
        past = set().union(*(_ancestors(n, edges)[1] for n in dynamic))
        result[target] = {revision.NONE: set(drivers), revision.NOW: past}
    return result


def screen(
    rows: list[dict],
    specs: list[dict],
    *,
    initialization: str,
    scales: dict[str, float],
    fraction: float,
) -> dict:
    """Condition on A only. Every slot must supply a validated equation graph."""
    if (
        not specs
        or type(fraction) not in (int, float)
        or not np.isfinite(fraction)
        or fraction < 0
        or any(not np.isfinite(s) or s <= 0 for s in scales.values())
    ):
        raise ValueError("Need graphs, positive scales and a finite error fraction")
    events = _rows(rows, "train")
    errors = {k: fraction * v for k, v in scales.items()}
    result = revision.screen(rows, initialization=initialization, errors=errors)
    conflict = revision._prefix_conflict(events, errors)
    diagnostic = {
        "events": sorted(r.trajectory_id for r in events),
        "initialization": initialization,
        "allowance": errors,
        "prefix_floor": _prefix_bounds(events),
        "conflict": conflict,
        "inputs": result,
    }
    if initialization not in revision.SHARED or conflict:
        return diagnostic | {"status": "review_preparation", "kept": None}
    checks = [
        (driver, target, restriction)
        for driver, finding in result.items()
        for restriction, targets in finding["excluded"].items()
        for target in targets
    ]
    failures = []
    for spec in specs:
        paths = _capabilities(spec, events, scales)
        failures.append(
            [
                {"source": d, "target": t, "exclusion": r}
                for d, t, r in checks
                if d not in paths[t][r]
            ]
        )
    kept = [i for i, f in enumerate(failures) if not f]
    return diagnostic | {
        "status": "compare" if kept else "expand_family",
        "failures": failures,
        "kept": kept,
    }


def restrict(prior: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Condition the original log prior without redistributing pattern mass."""
    if (
        keep.dtype != bool
        or prior.ndim != 1
        or prior.shape != keep.shape
        or not keep.any()
        or not np.isfinite(prior).all()
        or abs(logsumexp(prior)) > 1e-10
    ):
        raise ValueError("Require a nonempty subset of a normalized log prior")
    return prior[keep] - logsumexp(prior[keep])


def assess(guard: dict, rows: list[dict], pred: dict, blocks: dict) -> dict:
    """Update only surviving models on distinct B events, then cross-predict B."""
    if guard["status"] != "compare":
        return {"status": guard["status"]}
    events = _rows(rows, "train")
    if set(guard["events"]).intersection(e.trajectory_id for e in events):
        raise ValueError("Cannot reuse fitting outcomes in the likelihood")
    labels = np.array([r["truth"] for r in pred["rows"]])
    if (
        labels.dtype != bool
        or labels.shape != (len(guard["failures"]), len(pred["claims"]))
        or len(pred["predictions"]) != len(labels)
        or guard["kept"] != [i for i, f in enumerate(guard["failures"]) if not f]
    ):
        raise ValueError("Incorrect mask or unaligned forecast labels")
    keep = np.array([not bad for bad in guard["failures"]], dtype=bool)
    reduced = {k: block[:, :, keep, :] for k, block in blocks.items()}
    survivors = {
        **pred,
        **{k: [pred[k][i] for i in guard["kept"]] for k in ("rows", "predictions")},
    }
    arms = {}
    for method in ("pattern", "candidate"):
        prior = evidence._prior(labels, method)
        conditional = restrict(prior, keep)
        arms[method] = {
            "retained_mass": float(np.exp(logsumexp(prior[keep]))),
            "path": rr.summarize(reduced, conditional, labels[keep]),
            "predictive": rr.leave_out(reduced, conditional, rows, survivors),
        }
    judgments = []
    for i, c in enumerate(pred["claims"]):
        required = (
            c["kind"] == "input"
            and revision.NONE in guard["inputs"][c["source"]]["excluded"]
        )
        if required:
            # A possible graph path can vanish after fitting. A zero gain
            # calls for checking the fit, never for reversing the proof.
            status = "required" if labels[keep, i].all() else "required, review fit"
        else:
            status = rr.sensitivity(arms, i)
        judgments.append(status)
    return {"status": "assessed", "judgments": judgments, "arms": arms}
