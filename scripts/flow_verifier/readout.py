"""A common recovery test on fitted rates and algebraic observations."""

from __future__ import annotations

import numpy as np

from scripts.feedback_paths import graph
from scripts.independent_verifier import figures, measurement, training
from scripts.mechanism_effects import measure
from scripts.mechanism_effects.system import System

from . import actors, clamp, observation, response, verify
from .actors import verdict
from .language import Claim


def _step_result(
    item: observation.Check, index: int, step, sign: int, pred: int
) -> dict:
    coords = [0, 1, index]
    bad = next((item.paths.issues[j] for j in coords if item.paths.issues[j]), "")
    if bad:
        return {"pass": False, "reason": bad}
    if pred != sign and sign:
        return {
            "pass": False,
            "reason": "opposite" if pred else "no_clear_fitted_return",
        }
    return clamp.witness(item.paths.values[coords], step, item.error[coords], sign)


def agreement(item: observation.Check, reference: np.ndarray, unit: float) -> dict:
    """Expose actual maximum discrepancies and decision scales per pair."""
    a = item.paths.values[:2]
    if not np.isfinite(a).all():
        return {"issues": list(item.paths.issues)}
    errors = abs(reference - a)
    return {
        "issues": list(item.paths.issues),
        "max_change": np.max(errors, axis=1).tolist(),
        "time_index": np.argmax(errors, axis=1).tolist(),
        "allowed": (measure.MESH * np.maximum(unit, np.max(abs(a), axis=1))).tolist(),
    }


def attribute(
    t: training.Training,
    m: verify.Fit,
    q: Claim,
    cmp: response.Comparison,
    sys: System,
    *,
    display: bool = False,
) -> dict:
    """Intervene on named dynamical coordinates and leave the readout intact."""
    sch = cmp.schedule
    if sch is None:
        return verdict("unresolved", "no_matched_steps")
    signs = [s["established"] for s in cmp.steps]
    z = t.brief.y.index(q.target)
    curves = m.predictions[:, z]
    predicted = [measurement.check(p, curves, 0, 0)["established"] for p in sch.pairs]
    report = {
        "expected": signs,
        "fitted": predicted,
        "reproduced": sum(
            a == b and bool(a) for a, b in zip(signs, predicted, strict=True)
        ),
        "matched": len(signs),
        "missing_controls": cmp.unmatched,
    }
    proof = actors.cooperative(m.r, q.source, q.target)
    if proof:
        return verdict("conflict", "all_walks_reinforce", orientation=proof, **report)
    p = m.r.profile
    f = observation.Field.bind(
        sys, t.data.mesh, m.r, m.field.starts(m.theta) if m.field is not None else None
    )
    participants = tuple(
        a
        for a in m.r.participants(q)
        if a in f.states
        and graph.paths(p.declared, q.source, a)
        and graph.paths(p.declared, a, q.target)
    )
    if not participants:
        if m.r.endpoint != "rate":
            return verdict("unresolved", "no_clamp_for_readout", **report)
        return verdict("conflict", "no_affected_actor_reaches_target", **report)
    checks = observation.simulate(f, sch, participants, q.target, curves)
    report["numerics"] = [
        agreement(w, curves[[p.off, p.on], : p.end + 1], t.data.mesh.unit[z])
        for w, p in zip(checks, sch.pairs, strict=True)
    ]
    detail = {}
    for j, name in enumerate(participants, 2):
        detail[name] = [
            _step_result(w, j, pair, d, v)
            for w, pair, d, v in zip(checks, sch.pairs, signs, predicted, strict=True)
        ]
    result = (
        response.combine(list(cmp.steps), detail, cmp.unmatched)
        | report
        | {"attribution": detail, "substeps": checks[0].steps, "endpoint": m.r.endpoint}
    )
    if display:
        result["figures"] = [
            chart(t, participants, pair, check)
            for pair, check in zip(sch.pairs, checks, strict=True)
        ]
    return result


def chart(t, names, pair, check):
    cols = [pair.prefix[-1], *pair.held]
    y = check.paths.values[:, cols]
    if not np.isfinite(y[:2]).all() or any(
        check.paths.issues[j]
        in {"nonfinite_or_unbounded", "outside_output_domain", "outside_state_domain"}
        for j in (0, 1)
    ):
        return None
    take = [0, 1] + [i for i in range(2, len(names) + 2) if not check.paths.issues[i]]
    names = ["control", "ordinary", *names]
    return {
        "labels": [names[i] for i in take],
        "index": cols,
        "on": pair.on,
        "off": pair.off,
        "time": np.asarray(t.rows[pair.on]["time"])[cols].tolist(),
        "series": figures.packed(y[take][None, :]),
    }
