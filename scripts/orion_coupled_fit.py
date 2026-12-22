"""Budgeted joint refinement of a supplied differentiable training rollout.

The callback owns the equations and the coordinate transformation. A checkpoint
is a suggestion for independent replay, never an issued prediction or a claim
about identifiability. All guards compare with the immutable zero displacement.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from autoformalism.research.double_peak import pair
from autoformalism.research.fitting_features import _floor, _points

Evaluator = Callable[[np.ndarray | None], tuple[np.ndarray, np.ndarray]]
SLOTS = ("trajectory", "worst_and_landmarks")


@dataclass
class _Point:
    """Actual training scores and local quadratics in [1, change]."""

    z: np.ndarray
    loss: np.ndarray
    cells: np.ndarray
    misses: set
    retained: set

    @property
    def mean(self) -> float:
        return float(self.cells[:, :, 0, 0].mean())

    @property
    def worst(self) -> float:
        return float(self.cells[:, :, 0, 0].mean(axis=1).max())

    @property
    def cost(self) -> float:
        return float(self.loss[0, 0])

    def report(self) -> dict:
        return {
            "nmse": self.mean,
            "worst": self.worst,
            "objective": self.cost,
            "signed_misses": len(self.misses),
            "reversals_retained": len(self.retained),
        }


class _Panel:
    """Only observed training series, with an independent grid for each event."""

    def __init__(self, rows: list[dict], targets: list[str]):
        if (
            not rows
            or not targets
            or not all(isinstance(k, str) and k for k in targets)
            or len(set(targets)) != len(targets)
        ):
            raise ValueError("Need events and distinct measured targets")
        self.targets = targets
        self.slices = []
        self.times = []
        self.ids = []
        arrays = []
        start = 0
        for r in rows:
            key = r["trajectory_id"]
            t = np.asarray(r["time"], float)
            if (
                not isinstance(key, str)
                or not key
                or key in self.ids
                or r.get("split", "train") != "train"
                or key.startswith(("val_", "validation_", "test_"))
                or t.ndim != 1
                or len(t) < 2
                or not np.isfinite(t).all()
                or not np.all(np.diff(t) > 0)
                or set(r["targets"]) != set(targets)
            ):
                raise ValueError("Invalid training grid, event ID or target layout")
            obs = np.asarray([r["targets"][k] for k in targets], float).T
            if obs.shape != (len(t), len(targets)) or not np.isfinite(obs).all():
                raise ValueError("Invalid observations")
            arrays.append(obs)
            self.ids.append(key)
            self.times.append(t)
            self.slices.append(slice(start, start + len(t)))
            start += len(t)
        self.obs = np.vstack(arrays)
        with np.errstate(over="ignore", invalid="ignore"):
            self.sd = self.obs.std(axis=0)
        self.sd[self.obs.min(axis=0) == self.obs.max(axis=0)] = 0
        self.reversals = {}
        self.indices = set()
        self.weights = None
        self.bonus = 0.0

    def _features(self, pred: np.ndarray, first: bool) -> tuple[set, set]:
        """Detect the same excursions and retained peak pairs as fitting feedback."""
        scales = dict(zip(self.targets, self.sd, strict=True))
        seen, kept = {}, set()
        for i, s in enumerate(self.slices):
            view = {
                "time": self.times[i],
                "trajectory_id": self.ids[i],
                "observed": dict(zip(self.targets, self.obs[s].T, strict=True)),
                "predicted": dict(zip(self.targets, pred[s].T, strict=True)),
            }
            for p in _points(view, scales):
                j = self.targets.index(p["target"])
                seen[i, j, p["kind"], p["error"] > 0] = (s.start + p["index"], j)
            if first and s.stop - s.start >= 3:
                for j, sd in enumerate(self.sd):
                    y = self.obs[s, j]
                    floor = _floor(self.times[i], y, sd)
                    # The shared pair finder returns sample indices on any grid.
                    for sign in (1, -1):
                        if match := pair(sign * y, floor):
                            self.reversals[i, j, sign] = (match["minutes"], floor)
        for key, ((a, b, c), floor) in self.reversals.items():
            i, j, sign = key
            s = self.slices[i]
            v = sign * pred[s, j]
            if v[a] > v[b] < v[c] and pair(v, floor):
                kept.add(key)
                continue
            for index, at in enumerate((a, b, c)):
                pos = (s.start + at, j)
                err = pred[pos] - self.obs[pos]
                if abs(err) > floor:
                    seen[i, j, (sign, index), err > 0] = pos
        counts = Counter(k[1:] for k in seen)
        recurring = {k for k in seen if counts[k[1:]] >= 2}
        if first:
            self.indices = {seen[k] for k in recurring}
            missed = self.reversals.keys() - kept
            repeats = Counter(k[1:] for k in missed)
            for key in missed:
                i, j, sign = key
                if repeats[j, sign] >= 2:
                    self.indices.update(
                        (self.slices[i].start + a, j) for a in self.reversals[key][0]
                    )
        return recurring, kept

    def point(self, z, values, slot: int) -> _Point:
        """Cache only small residual/Jacobian Gram matrices. Exclude every t0."""
        if any(np.iscomplexobj(a) for a in values):
            raise ArithmeticError("Nonreal rollout or Jacobian")
        y, jac = (np.asarray(a, float) for a in values)
        if y.shape != self.obs.shape or jac.ndim != 3 or jac.shape[:2] != y.shape:
            raise ValueError("Expected aligned predictions and Jacobian")
        first = z is None
        if first:
            z = np.zeros(jac.shape[-1])
        if jac.shape[-1] != len(z):
            raise ValueError("Changed coordinate count")
        if not np.isfinite(y).all() or not np.isfinite(jac).all():
            raise ArithmeticError("Invalid rollout or Jacobian")
        misses, kept = self._features(y, first)
        a = (
            np.concatenate(((y - self.obs)[:, :, None], jac), axis=2)
            / self.sd[None, :, None]
        )
        blocks = []
        for s in self.slices:
            w = a[s][1:].transpose(1, 0, 2)
            blocks.append((w.transpose(0, 2, 1) @ w) / w.shape[1])
        cells = np.stack(blocks)
        if first:
            self.weights = np.full(cells.shape[:2], 1 / len(blocks) / len(self.targets))
            if slot:
                # Fixed worst-event emphasis, including all ties.
                event = cells[:, :, 0, 0].mean(axis=1)
                tail = event == event.max()
                self.weights[tail] += 0.25 / (tail.sum() * len(self.targets))
        loss = np.einsum("ij,ijkl->kl", self.weights, cells)
        if slot and self.indices:
            levels = np.stack([a[k] for k in sorted(self.indices)])
            features = (levels.T @ levels) / len(levels)
            if first:
                # One isolated or very large error cannot dominate the objective.
                avg = float(cells[:, :, 0, 0].mean())
                self.bonus = 0.5 * avg / max(avg, float(features[0, 0]), 1e-12)
            loss += self.bonus * features
        # A finite squared error in every cell can still overflow the aggregate
        # reduction. Check it here, before any score can enter the JSON receipt.
        if (
            not np.isfinite(cells).all()
            or not np.isfinite(loss).all()
            or not np.isfinite(cells[:, :, 0, 0].mean())
        ):
            raise ArithmeticError("Unusable local model")
        return _Point(z, loss, cells, misses, kept)


def _guards(point: _Point) -> np.ndarray:
    """One row per event/target and one per event across targets."""
    a = point.cells
    return np.concatenate((a.reshape(-1, *a.shape[2:]), a.mean(axis=1)))


def _limits(ref: _Point) -> np.ndarray:
    """Leave slack inside the external 10% and 2e-8 training tolerances."""
    cells = ref.cells[:, :, 0, 0]
    ceilings = np.minimum(1.08 * cells, cells.max(axis=0))
    events = np.minimum(1.08 * cells.mean(axis=1), ref.worst)
    return np.concatenate((ceilings.ravel(), events)) + min(1e-8, 1e-8 * ref.mean)


def _step(point: _Point, caps: np.ndarray, radius: float, damping: float) -> np.ndarray:
    """Constrain the linearized waveforms without another integration."""
    loss = point.loss / point.cost
    scale = 1 / np.sqrt(np.maximum(1.0, np.diag(loss)[1:]))
    a = loss[1:, 1:] * scale[:, None] * scale
    a.flat[:: len(scale) + 1] += damping
    g = loss[0, 1:] * scale
    q = _guards(point)
    b = q[:, 0, 1:] * scale
    h = q[:, 1:, 1:] * scale[:, None] * scale
    slack = caps - q[:, 0, 0]
    # The incumbent is feasible. Retain a little slack for nonlinear curvature.
    delta = 0.96 * slack
    divisor = np.maximum(caps, np.sqrt(caps * np.trace(h, axis1=1, axis2=2)))

    def feasible(x):
        return (delta - (2 * b + h @ x) @ x) / divisor

    def gradient(x):
        return -2 * (b + h @ x) / divisor[:, None]

    low = np.maximum(-radius, -1 - point.z) / scale
    high = np.minimum(radius, 1 - point.z) / scale
    answer = minimize(
        lambda x: (0.5 * x @ a @ x + g @ x, a @ x + g),
        np.zeros_like(scale),
        method="SLSQP",
        jac=True,
        bounds=list(zip(low, high, strict=True)),
        constraints={"type": "ineq", "fun": feasible, "jac": gradient},
        options={"maxiter": 50, "ftol": 1e-11},
    )
    # Only a proposal. A solver exit code cannot certify the actual ODE.
    return np.clip(answer.x * scale, low * scale, high * scale)


def _eligible(p: _Point, ref: _Point, caps: np.ndarray) -> bool:
    """Check the nonlinear predictions, including previously resolved shapes."""
    errors = p.cells[:, :, 0, 0]
    return bool(
        p.mean < ref.mean - max(1e-12, 1e-8 * ref.mean)
        and np.all(np.r_[errors.ravel(), errors.mean(axis=1)] <= caps)
        and p.misses <= ref.misses
        and p.retained >= ref.retained
    )


def solve(
    rows: list[dict],
    targets: list[str],
    evaluate: Evaluator,
    *,
    limit: int = 36,
    slot: int = 0,
) -> dict:
    """Suggest up to three measured, nonzero displacements from a frozen parent.

    Each attempted callback consumes one unit, starting with evaluate(None).
    Supply values and their derivatives in concatenated event order, including
    starts. Infeasible calls raise ArithmeticError. Malformed shapes are errors.
    Slot one reweights observed features and difficult events at the parent only.
    """
    if (
        type(limit) is not int
        or limit < 1
        or type(slot) is not int
        or slot not in (0, 1)
    ):
        raise ValueError("Need a positive call limit and slot 0 or 1")
    panel = _Panel(rows, targets)
    calls = 0
    rejected = Counter()
    info = {"policy": SLOTS[slot], "limit": limit}
    history, kept = [], []

    def finish(reason):
        return {
            "calls": calls,
            "checkpoints": [z.tolist() for z, _ in kept],
            "diagnostics": {
                **info,
                "stop": reason,
                "accepted_steps": len(history),
                "rejected": dict(rejected),
                "scores": [q for _, q in kept],
            },
        }

    def run(z):
        nonlocal calls
        if calls >= limit:
            raise RuntimeError("Exceeded rollout allowance")
        calls += 1
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                return panel.point(z, evaluate(None if z is None else z.copy()), slot)
        except ArithmeticError:
            rejected["arithmetic"] += 1
            return None

    if not np.all(np.isfinite(panel.sd) & (panel.sd > 0)):
        return finish("undefined_normalization")
    ref = run(None)
    if ref is None:
        return finish("invalid_origin")
    info.update(
        reference=ref.report(), variables=len(ref.z), landmark_levels=len(panel.indices)
    )
    if not len(ref.z) or ref.mean <= 1e-12:
        return finish("no_direction_required" if len(ref.z) else "no_variables")
    caps = _limits(ref)
    point = ref
    radius, damping = (1.0, 0.001) if slot == 0 else (0.35, 0.01)
    # Save room for smaller changes. Independent external checks may be tighter
    # than any safeguard expressible using just time and target values.
    allowance = limit - 2 if limit >= 6 else limit
    reason = "budget"
    while calls < allowance:
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                step = _step(point, caps, radius, damping)
        except (ArithmeticError, np.linalg.LinAlgError):
            reason = "unresolved_quadratic"
            break
        if not np.isfinite(step).all():
            reason = "unresolved_quadratic"
            break
        accepted = False
        for _ in range(8):
            z = np.clip(point.z + step, -1.0, 1.0)
            change = np.r_[1.0, z - point.z]
            expected = point.cost - float(change @ point.loss @ change)
            if expected <= max(1e-15, 1e-10 * point.cost) or calls >= allowance:
                break
            trial = run(z)
            if trial is not None:
                gain = point.cost - trial.cost
                if not _eligible(trial, ref, caps):
                    rejected["protection_or_no_gain"] += 1
                elif gain > 1e-4 * expected:
                    if gain > 0.75 * expected:
                        radius = min(1.0, radius * 1.6)
                        damping = max(1e-7, damping * 0.35)
                    elif gain < 0.25 * expected:
                        radius *= 0.5
                        damping *= 4
                    accepted = True
                    point = trial
                    history.append((point.z, point.report()))
                    break
                else:
                    rejected["objective"] += 1
            step *= 0.5
        if not accepted or point.mean <= 1e-12:
            if calls < allowance:
                reason = "small_residual" if point.mean <= 1e-12 else "no_verified_step"
            break

    if history:
        kept.append(history[-1])
        for fraction in (0.5, 0.125):
            if calls >= limit:
                break
            z = fraction * point.z
            if not np.any(z) or any(np.array_equal(z, v) for v, _ in kept):
                continue
            trial = run(z)
            if trial is not None:
                if _eligible(trial, ref, caps) and trial.cost < ref.cost:
                    kept.append((trial.z, trial.report()))
                else:
                    rejected["contraction"] += 1
        # In a nonlinear model the segment to the origin can leave the
        # admissible set. Fall back to other verified optimizer iterates.
        for z, report in reversed(history[:-1]):
            if len(kept) == 3:
                break
            if all(np.max(abs(z - v)) > 1e-3 * np.max(abs(z)) for v, _ in kept):
                kept.append((z, report))
        kept.sort(key=lambda item: item[1]["objective"])
    return finish(reason)
