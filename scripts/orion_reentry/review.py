"""A fixed training-only comparison of a one-coordinate edit to a fresh refit."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from scripts.orion_feedback.data import Event
from scripts.orion_stability.search import Judge

from . import clock

CAP = 320
POLICY = {
    "version": "transient-rate-1",
    "cap": CAP,
    "nmse_and_risk_factor": 0.95,
    "safe_event": 0.10,
    "relative_separation": 0.01,
    "absolute_separation": 0.001,
    "active_gain": 0.01,
    "svd_threshold": 1e-8,
    "hypotheses": "unresolved",
}
ARMS = ("original", "refit", "edit", "unchanged", "automatic")


def project(jac, nuisance):
    """Measure local extra output change after reoptimizing nuisance directions."""
    h = jac[:, -1]
    J = jac[:, nuisance]
    norms = np.linalg.norm(J, axis=0)
    valid = norms > 0.0
    u, s, _ = np.linalg.svd(J[:, valid] / norms[valid], full_matrices=False)
    basis = u[:, s > POLICY["svd_threshold"] * s[0]] if s.size else u
    z = h - basis @ (basis.T @ h)
    length = float(np.linalg.norm(h))
    remain = float(np.linalg.norm(z))
    fraction = remain / length if length else 0.0
    return {
        "free_parent": len(nuisance),
        "rank": basis.shape[1],
        "raw": length,
        "distinct": remain,
        "fraction": fraction,
        "separated": fraction >= POLICY["relative_separation"]
        and remain >= POLICY["absolute_separation"],
    }


def optimize(sim, start, free, limit=CAP):
    """Retain the lowest finite free-rollout iterate under one evaluation cap."""
    lower, upper = np.asarray(list(clock.bounds(sim.family).values())).T
    best = np.inf
    kept = None
    bad = 0
    jac = None

    def fun(values):
        nonlocal best, kept, bad, jac
        trial = start.copy()
        trial[free] = values
        try:
            y, j = sim.evaluate(trial)
        except (ValueError, ArithmeticError):
            bad += 1
            jac = np.zeros((len(sim.y), len(free)))
            return np.full_like(sim.y, 1e10)
        jac = sim.w[:, None] * j[:, free]
        r = sim.w * (y - sim.y)
        cost = float(r @ r)
        if cost < best:
            kept, best = trial, cost
        return r

    result = least_squares(
        fun,
        start[free],
        jac=lambda _: jac,
        bounds=(lower[free], upper[free]),
        x_scale="jac",
        max_nfev=limit,
        ftol=1e-8,
    )
    if kept is None:
        raise ValueError("No finite rollout")
    names = list(clock.bounds(sim.family))
    active = [
        names[i]
        for i in free
        if min(kept[i] - lower[i], upper[i] - kept[i]) <= 1e-6 * (upper[i] - lower[i])
    ]
    return {
        "evaluations": result.nfev,
        "bad": bad,
        "cap": limit,
        "converged": bool(result.success and np.array_equal(kept[free], result.x)),
        "stop": result.message,
        "optimizer_loss": best,
        "point": kept.tolist(),
        "active_bounds": active,
    }


class Compare(Judge):
    """Reuse the original paired command stress statistic on both graphs."""

    def __init__(self, data, family, decay):
        self.data = data
        self.family = family
        self.sim = clock.Rollout(data, family)
        self.width = len(self.sim.y)
        self.free = [
            i for i in range(len(clock.bounds(family)) - 1) if i != 1 or decay is None
        ]
        self.bounds = (
            min(float(e.y.min()) for e in data) - 0.5,
            max(float(e.y.max()) for e in data) + 0.5,
        )
        grid = np.linspace(
            0.0,
            float(np.median([e.t[-1] for e in data])),
            int(np.median([len(e.t) for e in data])),
        )
        starts = np.full_like(grid, np.median([e.y[0] for e in data]))
        variants = [Event(e.t, amp * e.u, e.y) for amp in (0.975, 1.025) for e in data]
        probes = [Event(grid, np.full_like(grid, s), starts) for s in (-1.0, 1.0)]
        self.probes = clock.Rollout(variants + probes, family)

    def certify(self, point):
        """Apply the established path removals and check state and output grids."""
        p = np.array(point)
        y, j = self.sim.evaluate(p)

        def effect(curve):
            return float(np.linalg.norm(self.sim.w * (curve - y)))

        def change(index, fraction):
            q = p.copy()
            q[index] *= fraction
            return effect(self.sim.evaluate(q)[0])

        def replay(cut):
            curves = []
            for e in self.data:
                other = e if cut else Event(e.t, e.u * 0, e.y)
                curves.append(
                    clock.replay(other, point, self.family, 2, cut=cut)[1:, -1]
                )
            return np.concatenate(curves)

        index = 2 if self.family == "v3" else 4
        effects = {
            "memory_to_loop": effect(replay(True)),
            "command": effect(replay(False)),
            "memory_rate": change(0, 0.0),
            "self_feedback": change(index, 0.95),
            "opposing_feedback": change(index + 1, 0.95),
            "generation": change(13, 0.95),
        }
        if min(effects.values()) <= 1e-5:
            raise ValueError("Unresolved required pathway")
        curves = [clock.checked(e, point, self.family) for e in self.data]
        high = np.concatenate([a[1:] for a, _ in curves])
        gap = float(np.max(np.abs(high - y)))
        if gap > 1e-3:
            raise ValueError("Fitting grid disagreement")
        losses = [
            float(np.mean((high[s] - self.sim.y[s]) ** 2)) for s in self.sim.blocks
        ]
        return {
            "nmse": float(np.mean(losses)),
            "events": losses,
            "activity": effects,
            "sensitivity": project(self.sim.w[:, None] * j, self.free),
            "gain_effect": change(-1, 0.0),
            "fit_grid_gap": gap,
            "mesh_gap": max(x[1] for x in curves),
        }

    def attempt(self, start, arm):
        """Report numerical rejections separately from a policy rejection."""
        opt = {"point": start.tolist(), "evaluations": 0}
        try:
            if arm != "original":
                free = self.free + ([len(start) - 1] if arm == "edit" else [])
                opt = optimize(self.sim, start, free)
            point = opt["point"]
            stress = self.assess(point)
            audit = self.certify(point)
            return {"optimizer": opt, "stress": stress, "audit": audit}
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            return {"optimizer": opt, "failure": str(exc)}


def select(trials):
    """Only admissible, separated and material improvements can change the graph."""
    original = trials["original"]
    refit = trials["refit"]
    edit = trials["edit"]
    if "failure" in original:
        raise ValueError("Original failed qualification")
    use = (
        "failure" not in refit
        and refit["audit"]["nmse"] <= original["audit"]["nmse"]
        and refit["stress"]["risk"] < original["stress"]["risk"]
    )
    simple = "refit" if use else "original"
    base = trials[simple]
    reasons = []
    regressed = []
    if "failure" in edit:
        reasons.append("edit_failed")
    else:
        for label in ("original", "edit"):
            if not trials[label]["audit"]["sensitivity"]["separated"]:
                reasons.append(label + "_weak_sensitivity")
        if edit["audit"]["gain_effect"] < POLICY["active_gain"]:
            reasons.append("inactive_edit")
        for section, key in (("audit", "nmse"), ("stress", "risk")):
            old, new = base[section][key], edit[section][key]
            if not new < old or new > POLICY["nmse_and_risk_factor"] * old:
                reasons.append(key + "_margin")
        for i, (old, new) in enumerate(
            zip(base["audit"]["events"], edit["audit"]["events"], strict=True)
        ):
            if old <= POLICY["safe_event"] and new > 1.25 * old + 0.01:
                regressed.append(i)
        if regressed:
            reasons.append("protected_event")
    slots = {k: k if "failure" not in trials[k] else None for k in trials}
    slots.update(unchanged=simple, automatic=simple if reasons else "edit")
    return {"slots": slots, "rejections": reasons, "regressed_indices": regressed}
