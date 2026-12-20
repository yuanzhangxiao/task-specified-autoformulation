"""Continue promising response models toward the intervention constraints."""

from __future__ import annotations

from math import sqrt

import numpy as np
from scipy.optimize import least_squares

from autoformalism.staged_topology import content_hash
from scripts.shape_response import anchors, cascade, criteria, menu, profile, revision

from .dominance import Violations


def ranks(trials: dict) -> list[str]:
    """Spend extra steps on up to four plausible alternatives, including near misses."""
    keep = {
        k: q for k, q in trials.items() if "metrics" in q and q["kind"] == "coupled"
    }
    if not keep:
        return []

    def order(k):
        r = keep[k]
        return (
            sum(r["metrics"]["misses"].values()),
            -r["metrics"]["resolved"],
            r["metrics"]["nmse"],
            k,
        )

    best = criteria.choose(keep)
    names = [best] if best else []
    for key in (
        order,
        lambda k: (keep[k]["metrics"]["nmse"], k),
        lambda k: (len(keep[k]["review"]["lost"]), order(k)),
    ):
        names.append(min(keep, key=key))

    # Ensure at least two distinct response structures if the pool allows.
    def graph_key(k):
        g = keep[k]["fit"]["graph"]
        return g["first"], g["depth"], g["slow"]

    seen = {graph_key(k) for k in names}
    names.extend(k for k in sorted(keep, key=order) if graph_key(k) not in seen)
    names.extend(sorted(keep, key=order))
    return list(dict.fromkeys(names))[:4]


class Objective:
    """One residual evaluation carries all tangents of the entire trajectory."""

    def __init__(self, trial, problem, rows, prior):
        self.g = trial["fit"]["graph"]
        self.start = cascade.vector(self.g, trial["fit"]["coefficients"])
        self.meta = cascade.parameters(self.g)
        self.pulse = np.any(problem.pools.m, axis=1)
        active = [r for b, r in zip(self.pulse, rows, strict=True) if b]
        self.step = cascade.Integrator(self.g, problem.d, active, tangent=True)
        idx = [self.g["first"], 1 - self.g["first"]]
        self.units = np.asarray(self.g["units"])
        self.ref = problem.rhs[self.pulse][:, 1:, idx] * np.sign(self.units)
        self.slope = problem.w[idx]
        self.anchors = anchors.Anchors(problem, active, idx)
        self.viol = Violations(rows, [problem.names[i] for i in idx], prior["changes"])
        self.neutral = problem.off[:, :, idx]
        self.scalar = sqrt(self.ref.size)
        self.saved = {}
        self.attempts = 0
        self.failures = 0

    def blocks(self, p):
        if self.saved and np.array_equal(p, self.saved["p"]):
            return self.saved["out"]
        self.attempts += 1
        raw = np.stack(self.step(p))
        pred = np.zeros((*self.neutral.shape, len(p) + 1))
        pred[self.pulse, 1:] = raw * self.units[:, None]
        pred[..., 0] += self.neutral
        raw[..., 0] -= self.ref
        diff = np.diff(raw, axis=1, prepend=np.zeros_like(raw[:, :1]))
        common = np.concatenate([raw, diff * self.slope[:, None]], axis=1).reshape(
            -1, len(p) + 1
        )
        points = self.anchors.block(raw)
        guard = self.viol.block(pred, weight=1.0, other=0.1)
        out = (common, points, guard)
        self.saved = {"p": p.copy(), "out": out}
        return out

    def step_fit(self, x, *, weight, landmark, budget=24):
        """A finite penalty guides the optimizer. It cannot confer acceptance."""
        span = np.array([q[1:] for q in self.meta]).T
        self.saved = {}
        evaluations = self.attempts
        failures = self.failures
        rows = sum(len(block) for block in self.blocks(x))

        def full(p):
            try:
                common, points, guard = self.blocks(p)
                return np.vstack(
                    [common, landmark * points, weight * self.scalar * guard]
                )
            except ArithmeticError:
                self.failures += 1
                return np.full((rows, len(p) + 1), 1e20)

        res = least_squares(
            lambda p: full(p)[:, 0],
            x,
            jac=lambda p: full(p)[:, 1:],
            bounds=span,
            max_nfev=budget,
            x_scale="jac",
            ftol=1e-8,
            xtol=1.0e-8,
        )
        return {
            "graph": self.g,
            "coefficients": dict(
                zip([k[0] for k in self.meta], res.x.tolist(), strict=True)
            ),
            "calls": self.attempts - evaluations,
            "failures": self.failures - failures,
            "anchored": bool(landmark),
            "weight": weight,
            "objective": float(res.cost),
            "converged": bool(res.success),
        }


def check(model, rows, state, control=None):
    """Independent higher resolution and direct prior decision checks."""
    if not menu.stability(model):
        return {"failure": "unstable or inactive transfer", "fit": model["fit"]}
    m, d = state["affine"], state["driver"]
    scales = state["scales"]
    try:
        low, high = (
            menu.response(m, d, model, state["events"], state["neutral"], factor=k)
            for k in (2, 4)
        )
    except ArithmeticError:
        return {"failure": "numerical", "fit": model["fit"]}
    gap = revision._difference(low, high, scales)
    if gap > 1e-4:
        return {"failure": "resolution", "fit": model["fit"], "grid_gap": gap}
    effects = {
        k: max(
            float(np.max(abs(np.subtract(x[k], y[k]))) / s)
            for x, y in zip(high, state["neutral"], strict=True)
        )
        for k, s in scales.items()
    }
    stage = criteria.stage(rows, high, scales, d, state["domains"])
    assertion = criteria.protected(rows, high, state["original"], scales, d)
    review = criteria.review(state["prior"], stage, assertion)
    if min(effects.values()) < 1.0e-5:
        review["reasons"].append("effect_unresolved")
    if control is not None:
        against = criteria.review(control, stage, {"max_change_sd": 0.0})
        review["against_previous"] = against
        if "previous_response" in against["reasons"]:
            review["reasons"].append("previous_response")
    return {
        **model,
        "metrics": criteria.report(stage),
        "review": review,
        "grid_gap": gap,
        "pulse_effect_sd": effects,
        "training_curves": content_hash(high),
    }


def refine(rows, state, trials, stage, *, pre="polish", control=None):
    """Use the same two attempts on each nominated fit. One starting point per graph."""
    jobs = ranks(trials)
    if not jobs:
        return {}
    problem = profile.Problem(
        state["affine"], rows, state["neutral"], state["driver"], state["scales"]
    )
    extras = {}
    for key in jobs:
        parent = trials[key]
        obj = Objective(
            parent, problem, rows, control if control is not None else state["prior"]
        )
        start = obj.start
        for i, weight in enumerate([1.0, 10.0]):
            label = f"{pre}-{key}-{i}"

            def solve(obj=obj, start=start, weight=weight, parent=parent, key=key):
                try:
                    fit = obj.step_fit(start, weight=weight, landmark=0.5)
                except ArithmeticError:
                    return {"failure": "numerical"}
                return check(
                    {
                        "kind": "coupled",
                        "fit": fit,
                        "complexity": parent["complexity"],
                        "from": key,
                    },
                    rows,
                    state,
                    control,
                )

            item = stage(label, solve)
            extras[label] = item
            if "fit" not in item:
                break
            start = cascade.vector(obj.g, item["fit"]["coefficients"])
    return extras
