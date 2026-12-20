"""Compare initializations by measured and perturbed free responses only."""

from __future__ import annotations

from functools import partial

import numpy as np

from scripts.graph_release import locks
from scripts.orion_feedback.data import Event

from .oscillator import NAMES, checked, equilibrium, replay
from .shoot import Shooting, refine

# Each direct or continuation path gets the same maximum number of evaluations.
PATHS = (
    ("direct", 1.5, -1.0),
    ("direct", 1.5, 1.0),
    ("synchronize", 1.5, -1.0),
    ("synchronize", 1.5, 1.0),
    ("progressive", 1.5, -1.0),
    ("progressive", 1.5, 1.0),
    ("progressive", 4.0, -1.0),
    ("progressive", 4.0, 1.0),
)
STRENGTH = (4.0, 1.65, 0.8, 0.45, 0.22, 0.10, 0.0)
HORIZON = (0.28, 0.38, 0.48, 0.62, 0.75, 0.88, 1.0)
CAP = 75
EXPAND = 180
POLISH = 250
FINAL = 320


def stages(route, locked):
    """Warm starts temporarily constrain the readout and innovation terms."""
    base = [i for i in range(19) if not locked or i != 1]
    if route == "direct":
        first = [(base, CAP * len(STRENGTH), 0.0, 1.0)]
    elif route == "synchronize":
        first = [(base, CAP, g, 1.0) for g in STRENGTH]
    elif route == "progressive":
        first = [(base, CAP, 0.0, h) for h in HORIZON]
    else:
        raise ValueError("Unknown search path")
    return [
        *first,
        ([*base, 19], EXPAND, 0.0, 1.0),
        ([*base, 19, 20, 21], POLISH, 0.0, 1.0),
    ]


def initial(rate, sign, decay):
    return np.array(
        [
            rate,
            decay or 0.5,
            1.4,
            1.25,
            0.7,
            -0.5,
            -0.75 * sign,
            sign,
            -1.0,
            1.0,
            0.1,
            0.4,
            0.35,
            1.7,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    )


def run_paths(sim, decay, step):
    """One independent run per start. Preserve all qualified free endpoints."""
    selected = []
    reports = []
    for i, (route, rate, sign) in enumerate(PATHS):
        p = initial(rate, sign, decay)
        for j, (free, cap, gain, duration) in enumerate(
            stages(route, decay is not None)
        ):
            key = f"path-{i}-{j}"
            result = step(key, partial(refine, sim, p, free, cap, gain, duration))
            record = {"slot": key, "path": route, "start": i, "limit": cap, **result}
            reports.append(record)
            if "failure" in result:
                break
            p = np.asarray(result["point"])
            if not gain and duration == 1.0 and result["rollout_loss"] is not None:
                selected.append(record)
    return selected, reports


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


class Judge:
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

    def assess(self, point):
        p = np.array(point)
        y = self.sim.evaluate(p)[0]
        # Perturb both sides and the center on the same grid.
        probe = self.probes.evaluate(p)[0]
        n = self.width
        sensitivity = 0.5 * sum(
            float(np.sum((self.sim.w * (probe[i : i + n] - y)) ** 2)) for i in (0, n)
        )
        plateau = probe[2 * n :]
        lo, hi = self.bounds
        extra = float(np.mean((plateau - np.clip(plateau, lo, hi)) ** 2))
        loss = float(np.sum((self.sim.w * (y - self.sim.y)) ** 2))
        return {
            "nmse": loss,
            "command_change": sensitivity,
            "plateau_penalty": extra,
            "plateau_range": [float(plateau.min()), float(plateau.max())],
            "risk": loss + sensitivity + extra,
        }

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
            "self_feedback": remove(2, 0.95),
            "opposing_coupling": remove(3, 0.95),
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
        return {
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
    candidates, history = run_paths(sim, decay, step)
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
