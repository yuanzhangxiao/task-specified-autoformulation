"""Fit the same loop by several continuations. Score only the complete free ODE."""

from __future__ import annotations

from functools import partial

import numpy as np

from scripts.graph_release import locks
from scripts.orion_feedback.data import Event
from scripts.orion_feedback.optimize import _derivatives
from scripts.orion_stability.search import Judge as StressRule

from .oscillator import HIGH, LOW, NAMES, checked, equilibrium, loop, replay
from .shoot import Shooting, refine

# Generic and fast-follower starts. Include both initial transient directions.
PATHS = (
    ("direct", False, -1),
    ("direct", False, 1),
    ("direct", True, -1),
    ("direct", True, 1),
    ("synchronize", False, -1),
    ("synchronize", False, 1),
    ("synchronize", True, -1),
    ("synchronize", True, 1),
    ("progressive", True, -1),
    ("progressive", True, 1),
    ("source", True, -1),
    ("source", True, 1),
)
STRENGTH = (4.0, 1.8, 0.75, 0.3, 0.1, 0.0)
HORIZON = (0.25, 0.38, 0.50, 0.62, 0.77, 0.91, 1.0)
CAP = 70
POLISH = 310
FINAL = 320


def stages(route, locked):
    """Start with fixed secondary modulations. Finish on the full waveform."""
    free = [i for i in range(len(NAMES)) if i != 1 or not locked]
    base = [i for i in free if i not in (17, 19, 20)]
    if route == "direct":
        first = [(base, CAP * len(HORIZON), 0.0, 1.0, 0.0)]
    elif route == "synchronize":
        first = [(base, CAP, g, 1.0, 0.0) for g in STRENGTH]
        if len(HORIZON) > len(STRENGTH):
            first.append((base, (len(HORIZON) - len(STRENGTH)) * CAP, 0.0, 1.0, 0.0))
    elif route in ("source", "progressive"):
        first = [
            (base, CAP, 0.0, t, 0.75 * (1.0 - t) if route == "source" else 0.0)
            for t in HORIZON
        ]
    else:
        raise ValueError("Unknown cycle fitting path")
    return [*first, (free, POLISH, 0.0, 1.0, 0.0)]


def initial(fast, sign, decay):
    """Dimensionless starts independent of event and target labels."""
    p = np.array(
        [
            2.0,
            decay or 0.5,
            1.6,
            1.25,
            1.3,
            0.65,
            -0.45,
            sign * 0.9,
            -sign * 0.75,
            1.0,
            0.1,
            -0.1,
            0.35,
            1.7,
            1.1,
            0.0,
            0.0,
            0.0,
            0.3,
            0.0,
            0.0,
            -1.0,
        ]
    )
    if fast:
        p[2:7] = [1.0, 3.0, 1.6, 0.5, -0.75]
        p[9] = 2.0
    return p


def source_seed(data: list[Event], p: np.ndarray):
    """Locally invert a provisional output law from filtered slopes and curvature."""
    p = p.copy()
    sources, slopes = [], []
    for e in data:
        dy, ddy = _derivatives(e)
        sources.append(dy + p[1] * e.y)
        slopes.append(ddy[0] + p[1] * dy[0])
    lo, hi = np.quantile(np.concatenate(sources), [0.01, 0.99])
    p[12:14] = np.clip([0.5 * (hi + lo), 0.55 * (hi - lo)], LOW[12:14], HIGH[12:14])
    frac = np.clip((np.median([s[0] for s in sources]) - p[12]) / p[13], -0.7, 0.7)
    x = np.arctanh(frac) / p[14]
    dx = np.median(slopes) / (p[13] * p[14] * (1 - frac**2))
    beta, w, _, c, _ = loop(0.0, p)
    start = np.median([np.tanh(p[9] * e.u[0]) / p[9] for e in data])
    v = (
        c + beta * x + p[7] * start - np.arctanh(np.clip(x + dx / p[2], -0.9, 0.9))
    ) / w
    p[10:12] = np.clip([x, v], -0.9, 0.9)
    return p


def run_paths(sim, data, decay, step):
    """Checkpoint every fitting stage. Keep failed starts in the record."""
    selected, history = [], []
    for i, (route, fast, sign) in enumerate(PATHS):
        p = initial(fast, sign, decay)
        if route == "source":
            p = source_seed(data, p)
        for j, (free, cap, gain, duration, weight) in enumerate(
            stages(route, decay is not None)
        ):
            key = f"path-{i}-{j}"
            result = step(
                key, partial(refine, sim, p, free, cap, gain, duration, weight)
            )
            record = {"slot": key, "path": route, "start": i, "limit": cap, **result}
            history.append(record)
            if "failure" in result:
                break
            p = np.asarray(result["point"])
            if (
                not gain
                and duration == 1.0
                and not weight
                and result["rollout_loss"] is not None
            ):
                selected.append(record)
    return selected, history


def _stress(data):
    """Paired command rescalings and sustained extremes on the training scale."""
    t = np.linspace(
        0.0,
        float(np.median([e.t[-1] for e in data])),
        int(np.median([len(e.t) for e in data])),
    )
    y = np.full_like(t, np.median([e.y[0] for e in data]))
    probes = [Event(t, np.full_like(t, sign), y) for sign in [-1.0, 1.0]]
    variants = [Event(e.t, e.u * amp, e.y) for amp in (0.975, 1.025) for e in data]
    return Shooting(variants + probes, 2)


class Judge(StressRule):
    """Evaluate endpoint fit and schedule fragility without using future labels."""

    def __init__(self, data):
        self.data = data
        self.sim = Shooting(data, 2)
        self.probes = _stress(data)
        self.width = len(self.sim.y)
        self.bounds = (
            min(float(e.y.min()) for e in data) - 0.5,
            max(float(e.y.max()) for e in data) + 0.5,
        )

    def certify(self, point):
        p = np.array(point)
        y = self.sim.evaluate(p)[0]

        def effect(alt):
            return float(np.linalg.norm((y - alt) * self.sim.w))

        def remove(index, scale):
            q = p.copy()
            q[index] *= scale
            return effect(self.sim.evaluate(q)[0])

        cut = np.concatenate([replay(e, point, 2, cut=True)[1:] for e in self.data])
        probes = {
            "memory_to_loop": effect(cut),
            "excess_gain": remove(4, 0.95),
            "restoring": remove(5, 0.95),
            "memory": remove(0, 0.0),
            "generation": remove(13, 0.95),
        }
        idle = np.concatenate(
            [replay(Event(e.t, e.u * 0.0, e.y), point, 2)[1:] for e in self.data]
        )
        probes["command"] = effect(idle)
        if min(probes.values()) <= 1.0e-5:
            raise ValueError("No resolved training effect for a required pathway")
        curves = [checked(e, point) for e in self.data]
        high = np.concatenate([z[0][1:] for z in curves])
        gap = float(np.max(abs(high - y)))
        if gap > 1.0e-3:
            raise ValueError("Training trajectory differs on fine grid")
        # A target interval source outside the readout range disproves exact fit
        # under this decay and exact observations. It does not disprove the family.
        source = np.concatenate(
            [
                p[1] * (e.y[:-1] + np.diff(e.y) / (-np.expm1(-p[1] * np.diff(e.t))))
                for e in self.data
            ]
        )
        excess = np.maximum(np.abs(source - p[12]) - p[13], 0.0)
        return {
            "interval_source": {
                "max_excess": float(excess.max()),
                "fraction_outside": float(np.mean(excess > 1e-6)),
                "rms_source_residual": float(
                    np.linalg.norm(
                        self.sim.w * self.sim.source(high - self.sim.y, p[1])
                    )
                ),
            },
            "probe_rms_output_sd": probes,
            "training_grid_max_gap": gap,
            "fine_grid_max_gap": max(z[1] for z in curves),
            "training_nmse": float(np.sum((self.sim.w * (high - self.sim.y)) ** 2)),
            "equilibria": [
                {"input": u, **equilibrium(point, u)} for u in (-1.0, 0.0, 1.0)
            ],
        }


def choose(data, decay, step):
    """Replay on common grids. Include a training-loss control and a direct start."""
    sim = Shooting(data)
    candidates, history = run_paths(sim, data, decay, step)
    judge = Judge(data)
    free = [i for i in range(len(NAMES)) if i != 1 or decay is None]

    def assess(items):
        valid = []
        for row in items:
            try:
                row["selection"] = judge.assess(row["point"])
                valid.append(row)
            except (ValueError, ArithmeticError) as exc:
                row["rejection"] = str(exc)
        return valid

    valid = assess(candidates)

    def rank(key, items):
        return sorted(items, key=lambda r: r["selection"][key])

    # Polish the best endpoint by each objective, and the best direct-only fit.
    direct = [z for z in valid if z["path"] == "direct"]
    polished = []
    seen = set()
    for target, items in [("risk", valid), ("nmse", valid), ("nmse", direct)]:
        if not items:
            continue
        best = rank(target, items)[0]
        if best["slot"] in seen:
            continue
        seen.add(best["slot"])
        key = "polish-" + best["slot"]
        result = step(key, partial(refine, judge.sim, best["point"], free, FINAL))
        record = {
            "slot": key,
            "path": best["path"],
            "start": best["start"],
            "limit": FINAL,
            **result,
        }
        history.append(record)
        if result.get("rollout_loss") is not None:
            polished.append(record)
    valid.extend(assess(polished))
    audits = {}

    def qualify(items, key):
        for r in rank(key, items):
            if "rejection" in r:
                continue
            try:
                if r["slot"] not in audits:
                    audits[r["slot"]] = judge.certify(r["point"])
                return r["slot"]
            except (ValueError, ArithmeticError) as exc:
                r["rejection"] = str(exc)
        return None

    routes = {
        "stable": qualify(valid, "risk"),
        "loss_only": qualify(valid, "nmse"),
        "direct": qualify([r for r in valid if r["path"] == "direct"], "nmse"),
    }
    return locks.plain(
        {
            "history": history,
            "routes": routes,
            "audits": audits,
            "evaluations": sum(z["evaluations"] for z in history),
        }
    )
