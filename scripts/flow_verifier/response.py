"""Require a common contributing state across the informative matched steps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.feedback_paths import graph, integrate
from scripts.independent_verifier import measurement, training

from . import actors, clamp, features
from .actors import verdict
from .language import Claim


@dataclass(frozen=True)
class Comparison:
    schedule: clamp.Schedule | None
    steps: tuple[dict, ...]
    unmatched: bool

    @classmethod
    def build(
        cls, t: training.Training, q: Claim, sigma: float, cutoff: float
    ) -> Comparison:
        pairs, issues = measurement.matched(t, q.source)
        if not pairs:
            return cls(None, (), True)
        m = t.data.mesh
        name = t.brief.keys[q.target]
        y = np.asarray([row["targets"][name] for row in t.rows])
        steps = []
        for p in pairs:
            info = measurement.check(p, y, sigma, cutoff)
            steps.append(info | {"on": p.on, "off": p.off, "n": len(p.held)})
        return cls(
            clamp.Schedule.prepare(m, pairs),
            tuple(steps),
            any(r["reason"] == "no_control" for r in issues),
        )


def matched_features(pair: measurement.Pair, y, time, radius) -> dict:
    """Show both returns and both interval estimates, retaining the actual clock."""
    if len(pair.held) < 2:
        return {}
    on, off = y[pair.on], y[pair.off]
    k = pair.prefix[-1]
    idx = list(pair.held)
    x = on[idx] - on[k]
    z = x - (off[idx] - off[k])
    t = np.asarray(time)[idx]
    width = float(radius * np.sqrt(1 + int(k > 0)))

    def row(v, h):
        value = features.bounds(t, v, 0.0)
        outer = features.bounds(t, v, float(h))
        return {
            "peak": value.peak[0],
            "time": value.times[0] if value.times else None,
            "tail": float(abs(v[-1])),
            "fraction": value.recovery[0] if value.recovery else None,
            "bounds": list(outer.recovery) if outer.recovery else None,
        }

    return {"raw": row(x, width), "adjusted": row(z, np.sqrt(2) * width)}


def combine(steps: list[dict], participants: dict, unmatched: bool) -> dict:
    """An existential quantifier over states is outside the universal over steps."""
    need = len(steps)
    witnesses = []
    per_step = [False] * need
    for a, trials in participants.items():
        if len(trials) != need:
            raise ValueError("Incomplete matched interventions")
        passed = [t["pass"] for t in trials]
        per_step = [x or y for x, y in zip(per_step, passed, strict=True)]
        if all(passed) and need:
            witnesses.append(a)
    exact = not unmatched and need and all(s["established"] for s in steps)
    if exact and witnesses:
        return verdict("consistent", "same_actor_recovers", actors=sorted(witnesses))
    if not exact:
        reason = "measurement_or_matching"
    elif all(per_step):
        reason = "different_actors"
    elif not participants:
        reason = "no_identified_intervention"
    else:
        reason = "incomplete_counteraction"
    return verdict("unresolved", reason)


def attribute(
    r: actors.Realization,
    q: Claim,
    assessment: Comparison,
    field: integrate.Field | None,
    mesh: integrate.Mesh,
    theta,
    curves: np.ndarray,
) -> dict:
    """Attribution is an intervention on the mathematical fit, not on a subject."""
    if not assessment.schedule:
        return verdict("unresolved", "no_matched_steps")
    signs = [o["established"] for o in assessment.steps]
    sch = assessment.schedule
    predicted = [measurement.check(p, curves, 0, 0)["established"] for p in sch.pairs]
    report = {
        "expected": signs,
        "fitted": predicted,
        "reproduced": sum(
            bool(a and a == b) for a, b in zip(signs, predicted, strict=True)
        ),
        "matched": len(signs),
        "missing_controls": assessment.unmatched,
    }
    if field is None or r.endpoint != "rate":
        return verdict("unresolved", "no_controlled_rate", **report)
    proof = actors.cooperative(r, q.source, q.target)
    if proof:
        return verdict("conflict", "all_walks_reinforce", orientation=proof, **report)

    def attached(a):
        paths = r.profile.declared
        return graph.paths(paths, q.source, a) and graph.paths(paths, a, q.target)

    states = tuple(a for a in r.participants(q) if attached(a))
    if not states:
        return verdict("conflict", "no_affected_actor_reaches_target", **report)
    result = clamp.simulate(field, mesh, theta, sch, states, q.target)
    for y, p in zip(result.held, sch.pairs, strict=True):
        if result.valid[0] and result.valid[1]:
            ref = curves[[p.off, p.on], : p.end + 1]
            if np.any(
                np.max(abs(ref - y[:2]), axis=1)
                > result.error[:2]
                + 1e-5
                * np.maximum(
                    np.abs(ref).max(axis=1), mesh.unit[field.states.index(q.target)]
                )
            ):
                return verdict("unresolved", "different_numerical_response", **report)
    details = {}
    for i, a in enumerate(result.actors, 2):
        rows = []
        idx = [0, 1, i]
        for k, (p, y) in enumerate(zip(sch.pairs, result.held, strict=True)):
            if not all(result.valid[j] for j in idx):
                rows.append({"pass": False, "reason": "invalid_or_unstable"})
            elif predicted[k] != signs[k] and signs[k]:
                reason = "opposite" if predicted[k] else "no_clear_fitted_return"
                rows.append({"pass": False, "reason": reason})
            else:
                rows.append(clamp.witness(y[idx], p, result.error[idx], signs[k]))
        details[a] = rows
    return (
        combine(list(assessment.steps), details, assessment.unmatched)
        | report
        | {"substeps": result.steps, "attribution": details}
    )
