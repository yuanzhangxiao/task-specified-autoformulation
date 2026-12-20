"""One budget and scoring rule for continuing a graph or adding a coefficient."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from scripts.orion_continuation.change import verify
from scripts.orion_feedback.data import Event, prepare, start_evidence
from scripts.orion_selection import phase

from . import edits, flow

CAP = 180


def basis(rows: list[dict], parent: dict) -> tuple[list[Event], bool, np.ndarray]:
    """Bind orientation, scales, measured starts and decay pin to this fit."""
    verify(parent, "v4")
    source, target, scales, raw = prepare(rows)
    data, signs = phase._oriented(raw)
    contrast = start_evidence(data)
    if (
        source != parent["input"]
        or target != parent["target"]
        or signs != parent["orientation"]
        or scales != parent["scales"]
        or contrast != parent["structure"]["contrast"]
    ):
        raise ValueError("Graph and fitting data disagree")
    point = np.array([parent["parameters"][k] for k in edits.base.NAMES])
    if contrast["decay"] is not None and point[1] != contrast["decay"]:
        raise ValueError("Different matched decay")
    return data, contrast["decay"] is not None, point


def live(p: np.ndarray, locked: bool) -> np.ndarray:
    indices = np.arange(len(p))
    return indices[indices != 1] if locked else indices


def start(p: np.ndarray, locked: bool, visit: int) -> np.ndarray:
    """Deterministic box-scaled perturbations for the unchanged family."""
    rng = np.random.default_rng(26240 + visit)
    low, high = edits.bounds(())
    radius = 0.015 * (1 + visit % 3)
    trial = np.clip(p + (high - low) * radius * rng.normal(size=len(p)), low, high)
    if locked:
        trial[1] = p[1]
    return trial


def refine(
    grid: flow.Inputs,
    y: np.ndarray,
    terms: tuple[str, ...],
    point: np.ndarray,
    locked: bool,
    cap: int = CAP,
) -> dict:
    """Same unforced rollout, solver and maximum number of calls in every arm."""
    low, high = edits.bounds(terms)
    if (
        cap < 1
        or point.shape != low.shape
        or np.any((point < low) | (point > high))
        or not np.isfinite(point).all()
    ):
        raise ValueError("Invalid start or budget")
    indices = live(point, locked)
    sim = flow.Flow(grid, terms)
    best = np.inf
    kept = None
    jac = None
    bad = 0
    calls = 0

    def residual(values):
        nonlocal best, kept, jac, bad, calls
        calls += 1
        p = point.copy()
        p[indices] = values
        try:
            z = sim.evaluate(p)
        except (ArithmeticError, ValueError):
            bad += 1
            jac = np.zeros((len(y), len(indices)))
            return np.full(len(y), 1.0e10)
        err = grid.w * (z[:, 0] - y)
        jac = grid.w[:, None] * z[:, 1 + indices]
        loss = float(err @ err)
        if loss < best:
            best, kept = loss, p
        return err

    status = "failed"
    try:
        answer = least_squares(
            residual,
            point[indices],
            jac=lambda _: jac,
            bounds=(low[indices], high[indices]),
            x_scale="jac",
            max_nfev=cap,
            ftol=1.0e-9,
        )
        status = str(answer.message)
    except (ArithmeticError, np.linalg.LinAlgError) as error:
        status = type(error).__name__
    if calls > cap:
        raise ValueError("Exceeded assigned solve budget")
    return {
        "calls": calls,
        "bad": bad,
        "solver": status,
        "cap": cap,
        "start": point.tolist(),
        "loss": None if kept is None else best,
        "point": None if kept is None else kept.tolist(),
        "terms": list(terms),
    }


def _stress(data: list[Event]) -> list[Event]:
    """As in the parent, check 2.5% rescalings and two sustained extreme inputs."""
    t = np.linspace(
        0,
        float(np.median([e.t[-1] for e in data])),
        int(np.median([len(e.t) for e in data])),
    )
    y = np.array([float(np.median([e.y[0] for e in data]))])
    sustained = [Event(t, np.full_like(t, s), y) for s in (-1.0, 1.0)]
    return [Event(e.t, e.u * k, e.y) for k in (0.975, 1.025) for e in data] + sustained


class Panel:
    """Training data with restricted prediction designs for the final audit."""

    def __init__(self, data: list[Event]):
        self.grid = flow.Inputs(data)
        self.y = np.concatenate([e.y[1:] for e in data])
        self.fine = flow.Inputs(data, 2)
        self.finer = flow.Inputs(data, 4)
        self.idle = flow.Inputs([Event(e.t, np.zeros_like(e.t), e.y) for e in data], 2)
        self.stress = flow.Inputs(_stress(data), 2)

    def audit(self, terms: tuple[str, ...], p: np.ndarray) -> dict:
        """Require active pathways, grid agreement and finite states."""
        sim = flow.Flow(self.fine, terms, jac=False)
        values = sim.evaluate(p)
        y = values[:, -1]
        w = self.fine.w

        def shift(z):
            return float(np.linalg.norm(w * (z[:, -1] - y)))

        def perturb(i, amount):
            q = p.copy()
            q[i] *= amount
            return shift(sim.evaluate(q))

        probes = {
            "input": shift(flow.Flow(self.idle, terms, jac=False).evaluate(p)),
            "memory_to_loop": shift(
                flow.Flow(self.fine, terms, jac=False, cut=True).evaluate(p)
            ),
            "storage_rate": perturb(0, 0.0),
            "positive_feedback": perturb(4, 0.95),
            "opposition": perturb(5, 0.95),
            "production": perturb(13, 0.95),
        }
        high = flow.Flow(self.finer, terms, jac=False).evaluate(p)
        gap = float(np.max(abs(high[:, -1] - y)))
        state_bound = np.array([1 / p[9], 1.0, 1.0])
        edge = float(np.max(np.abs(high[:, :3]) - state_bound))
        stress = flow.Flow(self.stress, terms, jac=False).evaluate(p)[:, -1]
        n = len(y)
        sensitivity = 0.5 * sum(
            float(np.sum((w * (stress[i : i + n] - y)) ** 2)) for i in [0, n]
        )
        plate = stress[2 * n :]
        clip = np.clip(plate, self.y.min() - 0.5, self.y.max() + 0.5)
        excess = float(np.mean((plate - clip) ** 2))
        loss = float(np.sum((w * (high[:, -1] - self.y)) ** 2))
        checks = {
            "training_nmse": loss,
            "activity": probes,
            "grid_difference": gap,
            "stress_sensitivity": sensitivity,
            "stress_excess": excess,
            "stress_loss": loss + sensitivity + excess,
            "boundary_excess": edge,
        }
        if gap > 1e-3 or edge > 1e-6 or min(probes.values()) <= 1e-5:
            checks["failure"] = "integration, latent domain or pathway check"
        return checks

    def fit(self, terms, point, locked, cap=CAP) -> dict:
        trial = refine(self.grid, self.y, terms, point, locked, cap)
        if trial["point"] is None:
            return trial | {"audit": {"failure": "No finite evaluation"}}
        try:
            check = self.audit(terms, np.array(trial["point"]))
        except (ArithmeticError, ValueError) as err:
            check = {"failure": str(err)}
        return trial | {"audit": check}
