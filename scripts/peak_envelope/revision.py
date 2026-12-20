"""A coefficient-only repair driven by fitting observations and matched inputs."""

from __future__ import annotations

import numpy as np

from scripts.closed_response import audit, dynamics, estimate
from scripts.graph_choice import selection
from scripts.shape_response import criteria, landmarks

from . import descent, envelope

ARMS = ("levels", "matched", "peaks")
SCHEDULE = ((1, 36), (4, 12))


class Task:
    """Build independent loss blocks once, without using forecast requests."""

    def __init__(self, contract, rows, model):
        self.contract = contract
        self.rows = rows
        self.graph = model["graph"]
        self.point = dynamics.vector(self.graph, model["coefficients"])
        self.labels = self.graph["targets"]
        self.bounds = np.asarray([v[1:] for v in dynamics.names(self.graph)]).T
        self.scale = np.asarray(self.graph["units"], float)
        self.center = np.asarray(self.graph["center"], float)
        self.std = np.asarray([contract["scales"][k] for k in self.labels])
        self.inputs, obs, pairs = estimate.signals(contract, rows)
        self.y = np.asarray(
            [[v[k] for k in self.labels] for v in obs], float
        ).transpose(0, 2, 1)
        active = contract["driver"]["driver"]
        other = [q for q in pairs if q["informative"] and q["driver"] != active]
        self.matches = {}
        for signal, k in sorted({(p["driver"], p["target"]) for p in other}):
            relevant = [q for q in other if (q["driver"], q["target"]) == (signal, k)]
            self.matches[(signal, k)] = estimate.Matched(
                rows, self.labels, relevant, active
            )
        self.banks = [
            envelope.Bank(rows, k, s)
            for k, s in zip(self.labels, self.std, strict=True)
        ]
        self.simulators = {}

    def solver(self, factor):
        if factor not in self.simulators:
            self.simulators[factor] = dynamics.Solver(
                self.graph, self.inputs, tangent=True, factor=factor
            )
        return self.simulators[factor]

    def blocks(self, raw, arm):
        if arm not in ARMS:
            raise ValueError("Unknown descent objective")
        n = raw.shape[-1]
        state = np.zeros((*self.y.shape, n))
        state[:, 0, :, 0] = self.y[:, 0]
        state[:, 1:] = raw * self.scale[:, None]
        state[:, 1:, :, 0] += self.center
        err = state.copy()
        err[..., 0] -= self.y
        out = [(err[:, 1:, i, :] / s).reshape(-1, n) for i, s in enumerate(self.std)]
        if arm != "levels":
            out.extend(m.block(err) for m in self.matches.values())
        if arm == "peaks":
            out.extend(
                bank.block(state[:, :, i])
                for i, bank in enumerate(self.banks)
                if bank.items
            )
        if not all(np.isfinite(b).all() for b in out):
            raise ArithmeticError("Nonfinite response or derivative")
        return out

    def run(self, arm, start, factor, budget):
        system = self.solver(factor)
        return descent.solve(
            lambda p: self.blocks(np.stack(system(p)), arm), start, self.bounds, budget
        )

    def model(self, point):
        coeff = {
            name: float(x)
            for (name, *_), x in zip(dynamics.names(self.graph), point, strict=True)
        }
        return {"graph": self.graph, "coefficients": coeff}

    def report(self, point):
        """Verify the full free simulation after a proposal. No tangent scores."""
        model = self.model(point)
        controls = audit.check(self.contract, model)
        pred = dynamics.simulate(model, self.inputs, factor=4)
        before = self.contract
        stage = criteria.stage(
            self.rows, pred, before["scales"], before["driver"], before["domains"]
        )
        matrix = np.asarray([[r[k] for k in self.labels] for r in pred]).transpose(
            0, 2, 1
        )
        raw = (matrix[:, 1:] - self.center) / self.scale
        losses = [
            float(v[:, 0] @ v[:, 0]) for v in self.blocks(raw[..., None], "peaks")
        ]
        distances = {}
        for j, bank in enumerate(self.banks):
            if not bank.items:
                continue
            k = self.labels[j]
            obs = self.y[:, :, j]
            records = []
            for i, arc in bank.items:
                t = self.rows[i]["time"]
                m = landmarks.compare(t, obs[i], obs[i], self.std[j])
                tolerance = arc.clearance(t, m["window"], m["prominence"])
                value = matrix[i, :, j]
                delta = arc.distance(value)
                records.append(
                    {
                        "event": self.rows[i]["trajectory_id"],
                        "sample": arc.index,
                        "distance_sd": delta / self.std[j],
                        "sufficient": bool(delta < tolerance),
                        "clearance_sd": tolerance / self.std[j],
                        "error_at_turn": float(value[arc.index] - obs[i, arc.index]),
                    }
                )
            distances[k] = records
        return {"audit": controls, "stage": stage, "turns": distances, "losses": losses}


def evaluate(before, after, driver):
    """Accept only observed Pareto gains with no surrendered discrete successes."""
    check = selection.compare(before["stage"], after["stage"], driver)
    reasons = check["reasons"].copy()
    if not after["audit"]["eligible"]:
        reasons.append("failed_graph_audit")
    if check["lost"]:
        reasons.append("lost_contrast")
    by_event = [q["stage"]["pulses"]["features"] for q in (before, after)]
    lost = []
    a, b = by_event
    for event in sorted(a):
        for k, x in a[event].items():
            y = b[event][k]
            if not x["error"] and y["error"]:
                lost.append([event, k])
    if lost:
        reasons.append("lost_peak")
    x = np.asarray(before["losses"])
    y = np.asarray(after["losses"])
    if x.shape != y.shape or not np.isfinite(x + y).all():
        raise ValueError("Cannot compare different objective sets")
    ratios = (y - x) / np.maximum(x, 1.0e-18)
    if any(y > x * (1.0 + 1.0e-9) + 1.0e-14):
        reasons.append("worse_continuous_feature")
    return {
        "accept": not reasons,
        "reasons": reasons,
        "lost_peaks": lost,
        "lost_pairs": check["lost"],
        "relative_changes": ratios.tolist(),
    }


def choose(before, reports, driver):
    reviews = {k: evaluate(before, v, driver) for k, v in reports.items()}
    ok = [k for k, v in reviews.items() if v["accept"]]
    winner = min(
        ok,
        key=lambda k: (
            max(reviews[k]["relative_changes"]),
            reports[k]["stage"]["nmse"],
            k,
        ),
        default=None,
    )
    return {"winner": winner, "reviews": reviews}
