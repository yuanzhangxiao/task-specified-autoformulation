"""Bounded same-equation continuation on an explicit training complement."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from autoformalism.research import (
    candidate_fitting as fitting,
)
from autoformalism.research import (
    fit_protection,
    fit_recovery_search,
    intervention_guards,
)
from autoformalism.research import (
    integrated_forecast as forecast,
)
from autoformalism.research import (
    trajectory_function_fitting as solver,
)
from autoformalism.staged_topology import content_hash
from scripts.cross_response import runtime
from scripts.orion_crossfit_geometry import Geometry

PROTOCOL = "orion-crossfit-2"
SLOTS = ("joint", "selective", "increments", "absolute")


def _predictions(replay: dict, names: list[str]) -> np.ndarray:
    return np.concatenate(
        [np.array([r["predicted"][n] for n in names]) for r in replay["curves"]], axis=1
    )


def _engine(model: dict, rows: list[dict]):
    if model.get("status") != "selected" or model.get(
        "artifact_sha256"
    ) != content_hash({k: v for k, v in model.items() if k != "artifact_sha256"}):
        raise ValueError("Expected a sealed selected model")
    c, s, fit = model["contract"], model["spec"], model["fit"]
    forecast._verify(c, s, fit)
    if set(c["target_domains"]) != set(c["targets"]) or not set(
        c["target_domains"].values()
    ) <= {"unspecified", "nonnegative", "positive"}:
        raise ValueError("Unknown or missing target domain")
    factory = runtime.engine_class(model)
    engine = factory(c, s, rows, fitting.analyze_support(c, s, rows), 0)
    if model["layout"] != {
        k: sorted(v) for k, v in forecast.inputs(rows[0]).items() if k != "time"
    }:
        raise ValueError("Training roles do not match model layout")
    if not np.allclose(
        engine.scale, [fit["scales"][k] for k in engine.names], rtol=1e-12, atol=0
    ):
        raise ValueError("Scale mismatch with supplied training complement")
    if np.any((engine.vector(fit["parameters"]) != engine.start) & ~engine.free):
        raise ValueError("Changed frozen coordinates")
    steps = fit["rk4_substeps"]
    if engine.substeps != steps:
        engine.set_resolution(steps)
    return engine


def _domain(e, values) -> bool:
    """Enforce sampled constraints even for mixed signed/positive targets."""
    offsets = e.spec["evidence"].get("offsets", {})
    transfer = e.spec["evidence"].get("transfer")
    for (y, x), row in zip(values, e.rows, strict=True):
        if not np.isfinite(y).all() or not np.isfinite(x).all():
            return False
        for j, name in enumerate(e.names):
            kind = e.contract["target_domains"][name]
            if kind == "positive" and min(y[j]) <= 0:
                return False
            if kind == "nonnegative" and min(y[j]) < 0:
                return False
            if (
                name in offsets
                and np.min(y[j] - row.auxiliaries[offsets[name]]) < -1e-10
            ):
                return False
        if transfer and np.min(x[e.model.states.index(transfer[0])]) < -1e-10:
            return False
    return True


def _bounds(e, ref):
    lo = np.full(len(e.keys), -np.inf)
    hi = -lo
    if not e.contract.get("directions"):
        return lo, hi
    for k, g in intervention_guards.bounds(e, ref).items():
        j = e.keys.index(k)
        if g["sign"] > 0:
            lo[j] = g["minimum"]
        else:
            hi[j] = -g["minimum"]
    return lo, hi


def _step(h, q, lo, hi, radius):
    """Constrain the Gauss-Newton model, then verify on the nonlinear trajectory."""
    n = len(lo)
    lo = np.maximum(-radius, lo)
    hi = np.minimum(radius, hi)
    # The trust box is in scaled parameter coordinates. Whiten only the
    # inner solve, so very sensitive coefficients need not stall the others.
    a = h[1:, 1:]
    eig, v = np.linalg.eigh(a)
    damping = max(0.05, float(eig[-1]) * 1e-13)
    scale = np.maximum(eig, 0.0) + damping
    w = v / np.sqrt(scale)
    g = w.T @ h[0, 1:]
    # Keep a little room for curvature at any guard with positive slack.
    c = -q[:, 0, 0] - np.minimum(0.01, 0.1 * abs(q[:, 0, 0]))
    b = 2 * q[:, 0, 1:]
    m = q[:, 1:, 1:]
    factor = 1 / np.maximum(1.0, np.linalg.norm(b @ w, axis=1))

    def value(z):
        return 0.5 * z @ z + g @ z

    def feasible(z):
        u = w @ z
        return np.concatenate(((c - (b + m @ u) @ u) * factor, u - lo, hi - u))

    def jac(z):
        return np.vstack((-((b + 2 * (m @ (w @ z))) @ w) * factor[:, None], w, -w))

    outcome = minimize(
        value,
        np.zeros(n),
        jac=lambda z: z + g,
        method="SLSQP",
        constraints={"type": "ineq", "fun": feasible, "jac": jac},
        options={"maxiter": 60, "ftol": 1e-12},
    )
    if not np.isfinite(outcome.x).all():
        raise ArithmeticError("Nonfinite local step")
    return np.clip(w @ outcome.x, lo, hi), bool(outcome.success)


@dataclass
class Point:
    x: np.ndarray
    y: np.ndarray
    loss: float
    violation: float


class _Search:
    def __init__(self, e, ref, geom, slot, limit, info):
        self.e = e
        self.geom = geom
        self.limit = limit
        self.info = info
        self.slot = slot
        self.initial = e.vector(ref["fit"]["parameters"])
        self.lower, self.upper = _bounds(e, ref)
        self.units = np.maximum(np.abs(self.initial), np.maximum(0.1, e.units))
        self.history = []
        self.tangent = fit_recovery_search._tangent(e)

    def evaluate(self, x):
        self.info["evaluations"] += 1
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                values = self.e.model.run(self.e.records, x)
                if not _domain(self.e, values):
                    self.info["domain_rejections"] += 1
                    return None
                y = np.concatenate([r[0] for r in values], axis=1)
                h, q = self.geom.system(y)
                gap = max(
                    float(q[:, 0, 0].max()), 0.0 if self.geom.peak_ok(y) else 0.001
                )
                if self.history and gap > 1e-9:
                    self.info["guard_rejections"] += 1
                return Point(x, y, float(h[0, 0]), gap)
        except (ArithmeticError, RuntimeError):
            self.info["numerical_rejections"] += 1
            return None

    def restore(self, trial, active):
        """Correct nonlinear constraint drift before accepting a proposed step."""
        keys = np.flatnonzero(self.e.free)[active]
        units = self.units[keys]
        for _ in range(4):
            if self.info["evaluations"] >= self.limit or trial.violation > 0.25:
                return None
            self.info["jacobians"] += 1
            jac = self.tangent(trial.x)
            if not np.isfinite(jac).all():
                return None
            h, q = self.geom.system(trial.y, jac[:, :, active] * units)
            # Minimum displacement in the local response metric, with
            # damping in coefficient coordinates. The trial is never issued.
            h[0, 1:] = 0.0
            lo = (self.lower[keys] - trial.x[keys]) / units
            hi = (self.upper[keys] - trial.x[keys]) / units
            d, ok = _step(h, q, lo, hi, 0.5)
            self.info["local_solves"] += 1
            self.info["restorations"] += 1
            self.info["local_nonterminal"] += int(not ok)
            x = trial.x.copy()
            x[keys] += units * d
            y = self.evaluate(np.clip(x, self.lower, self.upper))
            if y is None or y.violation >= trial.violation:
                return None
            if y.violation <= 1e-9:
                return y
            trial = y
        return None

    def run(self):
        point = self.evaluate(self.initial)
        if point is None:
            return "infeasible starting point"
        self.history.append(point)
        self.info["initial_loss"] = point.loss
        e = self.e
        radius = 1.0
        columns = np.flatnonzero(e.free)
        selective = self.slot == 1
        while self.info["evaluations"] < self.limit:
            self.info["jacobians"] += 1
            jac = self.tangent(point.x)
            if not np.isfinite(jac).all():
                return "nonfinite tangent"
            active = np.arange(len(columns))
            if selective and len(self.history) <= 5:
                j = self.geom.focus_output.target
                silent = (np.delete(jac, j, axis=0) == 0).all(axis=(0, 1))
                subset = np.flatnonzero(silent & (jac[j] != 0).any(axis=0))
                if len(subset):
                    active = subset
                    self.info["selective_steps"] += 1
            keys = columns[active]
            units = self.units[keys]
            h, q = self.geom.system(point.y, jac[:, :, active] * units)
            lo = (self.lower[keys] - point.x[keys]) / units
            hi = (self.upper[keys] - point.x[keys]) / units
            accepted = False
            while self.info["evaluations"] < self.limit and radius >= 1e-7:
                step, ok = _step(h, q, lo, hi, radius)
                self.info["local_solves"] += 1
                self.info["local_nonterminal"] += int(not ok)
                for j in range(4):
                    if self.info["evaluations"] >= self.limit:
                        break
                    move = step * (0.5**j)
                    x = point.x.copy()
                    x[keys] += units * move
                    trial = self.evaluate(np.clip(x, self.lower, self.upper))
                    if trial and trial.violation > 1e-9:
                        trial = (
                            self.restore(trial, active)
                            if trial.loss < point.loss
                            else None
                        )
                    if trial and trial.loss < point.loss - 1e-12 * max(1.0, point.loss):
                        point = trial
                        self.history.append(point)
                        accepted = True
                        radius = min(2.0, radius * (1.5 if not j else 0.5))
                        break
                if accepted:
                    break
                radius *= 0.2
            if not accepted:
                if len(active) < len(columns) and self.info["evaluations"] < self.limit:
                    selective = False
                    radius = 1.0
                    continue
                return (
                    "point limit"
                    if self.info["evaluations"] >= self.limit
                    else "local plateau"
                )
        return "point limit"


def _candidate(model, engine, point, ref, geom, info, check):
    params = dict(zip(engine.keys, point.x.tolist(), strict=True))
    replay = engine.replay({"parameters": params})
    if not replay:
        return None, ["independent replay"]
    fit, curves = replay
    y = _predictions(curves, engine.names)
    h, q = geom.system(y)
    check.update(fine_loss=float(h[0, 0]), nmse=curves["nmse"])
    if check["fine_loss"] >= info["initial_fine_loss"]:
        return None, ["no improvement on finer replay"]
    if not geom.peak_ok(y) or q[:, 0, 0].max() > 1e-8:
        return None, ["response or event caps"]
    report = fitting._describe(engine, *replay)
    issues = fit_protection.violations(ref, report)
    issues.extend(intervention_guards.losses(engine, ref, report))
    if issues:
        return None, sorted(set(issues))
    candidate = deepcopy(model)
    candidate.pop("artifact_sha256")
    candidate.update(fit=fit, pin=info["pin"])
    candidate["artifact_sha256"] = content_hash(candidate)
    try:
        predictions = runtime.predict(
            candidate, [forecast.inputs(r) for r in engine.train]
        )
    except ValueError:
        return None, ["integrated forecast guard"]
    if predictions != [r["predicted"] for r in curves["curves"]]:
        raise ValueError("Training replay differs")
    return candidate, []


def solve(
    model: dict, rows: list[dict], *, slot: int = 0, max_evaluations: int = 60
) -> dict:
    """Run one bounded local fit. Parent eligibility and final choice stay external."""
    if type(slot) is not int or not 0 <= slot < len(SLOTS):
        raise ValueError("Invalid slot")
    if type(max_evaluations) is not int or max_evaluations < 1:
        raise ValueError("Expected a positive evaluation budget")
    solver._rows(rows, "train")
    e = _engine(model, rows)
    pin = content_hash(
        [PROTOCOL, model["artifact_sha256"], rows, slot, max_evaluations]
    )
    info = {
        "evaluations": 0,
        "jacobians": 0,
        "local_solves": 0,
        "local_nonterminal": 0,
        "restorations": 0,
        "guard_rejections": 0,
        "numerical_rejections": 0,
        "domain_rejections": 0,
        "selective_steps": 0,
        "checks": [],
        "policy": SLOTS[slot],
        "pin": pin,
    }

    def finish(status, reason, out=None):
        return {
            "status": status,
            "model": out,
            "slot": slot,
            "fits": int(info["evaluations"] > 0),
            "evaluations": info["evaluations"],
            "max_evaluations": max_evaluations,
            "reason": reason,
            "diagnostics": info,
        }

    if not e.free.any():
        return finish("ineligible", "no active parameters")
    anchor = e.replay({"parameters": model["fit"]["parameters"]})
    if not anchor:
        return finish("ineligible", "seed did not admit a training replay")
    reference = fitting._describe(e, *anchor)
    runtime.adjust(reference, anchor[1]["curves"], e.scales)
    y0 = _predictions(anchor[1], e.names)
    geom = Geometry(e, reference, y0, slot)
    if geom.focus_output is None:
        return finish("ineligible", "no fully matched informative response")
    info["matched_outputs"] = sum(bool(p.weight) for p in geom.pairs)
    info["protected_companions"] = sum(p.companion for p in geom.pairs)
    info["fixed"] = [k for k, free in zip(e.keys, e.free, strict=True) if not free]
    info["initial_nmse"] = reference["nmse"]
    try:
        info["initial_fine_loss"] = float(geom.system(y0)[0][0, 0])
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            search = _Search(e, reference, geom, slot, max_evaluations, info)
    except ValueError as exc:
        return finish("ineligible", str(exc))
    except (ArithmeticError, RuntimeError) as exc:
        return finish("unresolved", str(exc))
    try:
        info["stop"] = search.run()
    except (ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
        info["stop"] = str(exc)
    info["accepted_losses"] = [p.loss for p in search.history]
    # Reserve one check away from a possibly binding numerical boundary.
    n = len(search.history) - 1
    for i in sorted({n, n - 1, (n + 1) // 2}, reverse=True):
        if i < 1:
            break
        point = search.history[i]
        check = {"checkpoint": i, "loss": point.loss}
        try:
            out, issues = _candidate(model, e, point, reference, geom, info, check)
        except (ArithmeticError, RuntimeError) as exc:
            out, issues = None, [str(exc)]
        info["checks"].append(check | {"violations": issues})
        if out:
            return finish("fitted", "replayed training checkpoint", out)
    return finish("unresolved", "no improved replayable checkpoint")
