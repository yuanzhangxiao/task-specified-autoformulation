"""One extra relaxation time. Rank graph locations economically before refitting."""

from __future__ import annotations

from functools import partial

import numpy as np
from scipy.optimize import least_squares

from scripts.orion_cycles import oscillator as base
from scripts.orion_feedback.data import Event

from . import dynamics, screen
from .protect import Guard, Review, simulation

STARTS = 2
BRANCHES = 4
CAP = 240


def optimize(events: list[Event], edge, point, free, cap, guard: Guard):
    """Box-constrained free rollout with event envelopes. Keep finite iterates."""
    sim = simulation(events, edge, 1)
    initial = np.asarray(point, float)
    best = np.inf
    best_point = None
    bad = 0
    size = len(sim.y) + len(events)
    memo = {}

    def residual(values):
        nonlocal best, best_point, bad
        p = initial.copy()
        p[free] = values
        try:
            y, j = sim.evaluate(p)
        except (ValueError, ArithmeticError):
            bad += 1
            memo["jac"] = np.zeros((size, len(free)))
            return np.full(size, 1.0e10)
        err = y - sim.y
        jac = j[:, free]
        penalty, dpen = guard.penalty(err, jac)
        memo["jac"] = np.vstack([sim.w[:, None] * jac, dpen])
        r = np.r_[sim.w * err, penalty]
        loss = float(r @ r)
        if loss < best:
            best = loss
            best_point = p
        return r

    fit = least_squares(
        residual,
        initial[free],
        jac=lambda _: memo["jac"],
        bounds=(dynamics.LOW[free], dynamics.HIGH[free]),
        x_scale="jac",
        max_nfev=cap,
        ftol=1.0e-8,
    )
    info = {
        "evaluations": int(fit.nfev),
        "limit": cap,
        "bad": bad,
        "edge": edge,
        "fitted": [dynamics.NAMES[i] for i in free],
        "initial": initial.tolist(),
    }
    if best_point is None:
        return {**info, "failure": "No finite iterate"}
    return {
        **info,
        "point": best_point.tolist(),
        "objective": best,
        "converged": bool(fit.success and np.array_equal(fit.x, best_point[free])),
        "status": fit.message,
        "optimality": float(fit.optimality),
        "active": [
            dynamics.NAMES[i] for i, a in zip(free, fit.active_mask, strict=True) if a
        ],
    }


def candidates(parent):
    """Take the incumbent and at most one different numerical initialization."""
    key = parent["routes"]["stable"]
    first = next(r for r in parent["history"] if r["slot"] == key)
    yield first
    used = {first["start"]}
    for row in sorted(
        (r for r in parent["history"] if "selection" in r and "rejection" not in r),
        key=lambda r: r["selection"]["risk"],
    ):
        if row["start"] in used:
            continue
        if len(used) >= STARTS:
            return
        used.add(row["start"])
        yield row


def choose(events, parent, decay, stage):
    """All screening and protection decisions are based on fitting events."""
    free = [i for i in range(len(base.NAMES)) if i != 1 or decay is None]
    original = parent["models"]["stable"]
    old = [original["parameters"][k] for k in base.NAMES]
    ref = np.concatenate([base.checked(e, old)[0][1:] for e in events])
    guard = Guard(events, ref)
    history = []
    screenings = []
    base_review = Review(events, None)
    incumbent = {
        "slot": "v4",
        "edge": None,
        "point": old,
        "risk": base_review.assess(old),
        "protection": guard.check(ref),
        "evaluations": 0,
        "audit": original["audit"],
    }
    history.append(incumbent)
    for i, row in enumerate(candidates(parent)):
        p = row["point"]
        key = f"screen-{i}"
        report = stage(key, partial(screen.rank, events, p, free, BRANCHES))
        screenings.append({"parent": row["slot"], "screen": key, **report})
        options = [(None, p, free, CAP * BRANCHES)]
        options += [
            (a["edge"], a["start"], [*free, 22, 23], CAP) for a in report["chosen"]
        ]
        for j, (edge, initial, indices, limit) in enumerate(options):
            label = f"solve-{i}-{j}"
            trial = stage(
                label, partial(optimize, events, edge, initial, indices, limit, guard)
            )
            record = {"slot": label, "parent": row["slot"], **trial}
            history.append(record)
            if "failure" in trial:
                continue
            try:
                review = Review(events, edge) if edge else base_review
                record["risk"] = review.assess(trial["point"])
                record["protection"] = guard.check(
                    review.sim.evaluate(trial["point"])[0]
                )
            except (ValueError, ArithmeticError) as exc:
                record["failure"] = str(exc)

    def accept(r):
        if "failure" in r:
            return False
        if "audit" not in r:
            try:
                review = Review(events, r["edge"]) if r["edge"] else base_review
                r["audit"] = review.certify(r["point"], guard)
            except (ValueError, ArithmeticError) as exc:
                r["failure"] = str(exc)
                return False
        return True

    def eligible(r, ref, margin):
        return (
            "failure" not in r
            and r["protection"]["passed"]
            and r["risk"]["risk"] < (1 - margin) * ref["risk"]["risk"]
            and r["risk"]["nmse"] < ref["risk"]["nmse"]
            and accept(r)
            and r["audit"]["protection"]["passed"]
            and r["audit"]["training_nmse"] < ref["audit"]["training_nmse"]
        )

    order = sorted(
        (r for r in history[1:] if "risk" in r), key=lambda r: r["risk"]["risk"]
    )
    same = next(
        (r for r in order if not r["edge"] and eligible(r, incumbent, 0.0)), incumbent
    )
    revised = next((r for r in order if r["edge"] and eligible(r, same, 0.05)), same)
    # Diagnostic only. Separate numerical qualification from protection vetoes.
    loose = next((r for r in order if r["edge"] and accept(r)), None)
    return {
        "screens": screenings,
        "history": history,
        "protected_pairs": guard.constraints,
        "protected_events": np.flatnonzero(guard.good).tolist(),
        "routes": {
            "parent": "v4",
            "continued": same["slot"],
            "automatic": revised["slot"],
            "edit_only": loose["slot"] if loose else None,
        },
        "evaluations": sum(r["evaluations"] for r in history),
    }
