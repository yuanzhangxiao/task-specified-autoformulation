"""Would exchanging only this fitted hidden trajectory change an output?"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import numpy as np

from scripts.feedback_paths import integrate
from scripts.flow_verifier import clamp, observation
from scripts.mechanism_effects import measure, system

from . import channels, comparisons


@dataclass(frozen=True)
class Hold:
    off: int
    on: int
    end: int


def batched(sequence, n):
    it = iter(sequence)
    while items := tuple(islice(it, n)):
        yield items


def differences(t, trial: dict, pairs: list[comparisons.Pair]) -> dict:
    """Compare equal-time command responses at two integrator resolutions."""
    sizes = [len(e["time"]) for e in t.rows]
    cut = np.cumsum(sizes)[:-1]
    lo = channels.trace(t, trial, integrate.FINE)
    hi = channels.trace(t, trial, 2 * integrate.FINE)
    out = {}
    for name, x in hi.items():
        rows = np.split(x, cut)
        eps = measure.FLOOR * float(np.max(abs(x)))
        delta = [2 * float(np.max(abs(v))) for v in np.split(x - lo[name], cut)]
        out[name] = []
        for p in pairs:
            v = float(np.max(np.abs(p.difference(rows))))
            uncertainty = delta[p.i] + delta[p.j] + eps
            out[name].append(
                {"change": v, "margin": uncertainty, "resolvable": v > uncertainty}
            )
    return out


def path_detail(
    check: observation.Check, index: int, sd: float, coordinate: dict
) -> dict:
    """A changed output alone does not demonstrate that this coordinate moved."""
    paths = check.paths
    issues = [s for i, s in enumerate(paths.issues) if i in (0, 1, index) and s]
    if issues:
        return {"status": "unresolved", "issues": issues}
    y = paths.values
    shift = float(np.max(np.abs(y[1] - y[index])))
    err = float(check.error[1] + check.error[index])
    factual = float(np.max(np.abs(y[1] - y[0])))
    return {
        "status": "detected"
        if coordinate["resolvable"] and shift > err
        else "below_resolution",
        "steps": check.steps,
        "model_shift_sd": factual / sd,
        "holding_effect_sd": shift / sd,
        "margin_sd": err / sd,
    }


def simulate(t, fit, trial: dict, pairs: list[comparisons.Pair], states: dict) -> dict:
    mesh = t.data.mesh
    spec = system.fitted(t.brief, mesh, trial)
    start = fit.field.starts(fit.theta) if fit.field else None
    f = observation.Field.bind(spec, mesh, fit.r, start)
    actors = tuple(sorted(states))
    out = []
    for j, y in enumerate(t.brief.y):
        sd = t.data.info["sd"][t.brief.keys[y]]
        target = fit.predictions[:, j]
        for part in batched(enumerate(pairs), 16):
            changes = []
            for _, p in part:
                end = len(t.rows[p.i]["time"]) - 1
                for off, on in ((p.i, p.j), (p.j, p.i)):
                    changes.append(Hold(off=off, on=on, end=end))
            sch = clamp.Schedule.prepare(mesh, changes)
            checks = observation.simulate(f, sch, actors, y, target)
            for (idx, p), ab in zip(part, batched(checks, 2), strict=True):
                for index, a in enumerate(actors, 2):
                    v = states[a][idx]
                    d = [path_detail(c, index, sd, v) for c in ab]
                    out.append(
                        {
                            "i": p.i,
                            "j": p.j,
                            "driver": p.driver,
                            "participant": a,
                            "target": y,
                            "coordinate": v,
                            "i_to_j": d[0],
                            "j_to_i": d[1],
                        }
                    )
    return {"status": "evaluated", "matched": len(pairs), "exchanges": out}


def assess(t, trial: dict, fit) -> dict:
    """Conditional on the fitted equations. No external measurement used."""
    if not fit.r.profile.latent:
        return {"status": "no_hidden_coordinate"}
    pairs = comparisons.design(t.brief, t.rows)
    if not pairs:
        return {"status": "no_matched_commands"}
    try:
        states = differences(t, trial, pairs)
        return simulate(t, fit, trial, pairs, states)
    except (ArithmeticError, RuntimeError, ValueError) as exc:
        return {
            "status": "numerical_failure",
            "matched": len(pairs),
            "reason": type(exc).__name__,
        }
