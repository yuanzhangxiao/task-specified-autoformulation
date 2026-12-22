"""Refine a nominated training-event contrast with a bounded rollout budget.

The origin is the caller's immutable checkpoint. This slot suggests measured
displacements only. The caller owns graph, domain and refined replay admission.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from autoformalism.research.common_input_revision import schedule_pairs
from autoformalism.research.fitting_features import _floor
from autoformalism.research.input_contrast_revision import POLICY
from scripts.orion_coupled_fit import Evaluator, _Panel, _Point

WAVE = POLICY["max_relative_rmse"]
EXTREME = POLICY["max_relative_peak_error"]


@dataclass(frozen=True)
class _Pair:
    """Aligned suffix slices with an observed, signed peak on that suffix."""

    on: slice
    off: slice
    target: int
    peak: int
    observed: float
    rms: float


def _pairs(panel: _Panel, rows: list[dict], focus: dict) -> list[_Pair]:
    """Bind the focus to observations. Never trust a supplied predicted curve."""
    on = panel.ids.index(focus["on"])
    off = panel.ids.index(focus["off"])
    target = panel.targets.index(focus["target"])
    start = focus["start"]
    t = panel.times[on]
    if (
        on == off
        or not np.array_equal(t, panel.times[off])
        or type(start) is not int
        or not 0 < start < len(t)
        or not focus.get("informative", True)
    ):
        raise ValueError("Invalid training contrast")

    # With complete schedules protect every matched comparison. For a minimal
    # time/target callback the only documented comparison is the supplied one.
    links = [(on, off, start)]
    if any(r.get("inputs") for r in rows):
        public = [
            {
                "trajectory_id": r["trajectory_id"],
                "time": r["time"],
                "targets": r["targets"],
                "inputs": r["inputs"],
                "auxiliaries": r.get("auxiliaries", {}),
                "covariates": r.get("covariates", {}),
            }
            for r in rows
        ]
        found = False
        for driver in sorted(public[0]["inputs"]):
            for p in schedule_pairs(public, driver):
                link = (panel.ids.index(p["on"]), panel.ids.index(p["off"]), p["start"])
                if link == links[0] and driver == focus["driver"]:
                    found = True
                else:
                    links.append(link)
        if not found:
            raise ValueError("Focus does not match a training schedule pair")

    pairs = []
    for i, k, begin in links:
        a, b = (panel.slices[v] for v in (i, k))
        s = slice(a.start + begin, a.stop)
        u = slice(b.start + begin, b.stop)
        truth = panel.obs[s] - panel.obs[u]
        for j in range(len(panel.targets)):
            principal = (i, k, j) == (on, off, target)
            col = truth[:, j]
            rms = float(np.sqrt(np.mean(col**2)))
            if rms <= POLICY["signal_floor_sd"] * panel.sd[j]:
                if principal:
                    raise ValueError("Focus lacks a measurable training signal")
                continue
            peak = int(abs(col).argmax())
            pair = _Pair(s, u, j, peak, float(col[peak]), rms)
            if principal:
                if (
                    t[begin + peak] != focus["peak_time"]
                    or not math.isclose(pair.observed, focus["observed"], rel_tol=1e-12)
                    or not math.isclose(rms, focus.get("rms", rms), rel_tol=1e-12)
                ):
                    raise ValueError("Stale observed contrast")
                pairs.insert(0, pair)
            else:
                pairs.append(pair)
    return pairs


def _levels(panel: _Panel) -> list[tuple[int, int, float]]:
    """Observed, resolved-size extrema and the existing absolute error ceilings."""
    result = []
    for s, t in zip(panel.slices, panel.times, strict=True):
        for j, sd in enumerate(panel.sd):
            y = panel.obs[s, j]
            floor = _floor(t, y, sd)
            for i in (int(y.argmax()), int(y.argmin())):
                size = abs(y[i] - y[0])
                if size > floor:
                    result.append((s.start + i, j, max(floor, 0.2 * size)))
    return result


@dataclass
class _Trial:
    """Local response quadratics and measured relative errors in column zero."""

    point: _Point
    wave: np.ndarray
    peak: np.ndarray
    levels: np.ndarray

    @property
    def risk(self) -> float:
        return float(self.wave[0, 0, 0] / WAVE**2 + (self.peak[0, 0] / EXTREME) ** 2)

    def report(self) -> dict:
        return self.point.report() | {
            "response_loss": self.risk,
            "relative_rmse": math.sqrt(self.wave[0, 0, 0]),
            "relative_peak_error": float(abs(self.peak[0, 0])),
        }


def _trial(panel, pairs, levels, z, values) -> _Trial:
    """Build quadratic errors for local increments d in [1, d] coordinates."""
    point = panel.point(z, values, slot=0)
    y, jac = (np.asarray(v, float) for v in values)
    a = np.concatenate((y[:, :, None], jac), axis=2)
    wave, peak = [], []
    for p in pairs:
        d = a[p.on, p.target] - a[p.off, p.target]
        d[:, 0] -= panel.obs[p.on, p.target] - panel.obs[p.off, p.target]
        peak.append(d[p.peak] / p.observed)
        w = d / p.rms
        wave.append(w.T @ w / len(w))
    a[:, :, 0] -= panel.obs
    lev = np.asarray([a[i, j] / cap for i, j, cap in levels]).reshape(
        -1, len(point.z) + 1
    )
    result = _Trial(point, np.stack(wave), np.stack(peak), lev)
    if not all(np.isfinite(v).all() for v in (result.wave, result.peak, lev)):
        raise ArithmeticError("Invalid normalized response")
    return result


def _square(a: np.ndarray) -> np.ndarray:
    return a[:, :, None] * a[:, None, :]


def _bounds(ref: _Trial) -> np.ndarray:
    """Freeze local guard limits at the original forecast, allowing small slack."""
    cells = ref.point.cells[:, :, 0, 0]
    wave = np.sqrt(ref.wave[:, 0, 0])
    peak = abs(ref.peak[:, 0])
    # Protect both parts of every adequate response. Preserve the passing
    # component even if the other component of the focus is still inaccurate.
    safe = (wave <= WAVE) & (peak <= EXTREME)
    safe[0] = True
    wave_limit = np.where(safe, np.minimum(WAVE, wave + 0.025) ** 2, np.inf)
    peak_cap = np.where(safe, np.minimum(EXTREME, peak + 0.009), np.inf)
    # A failing component of the focus must not deteriorate. Keep the
    # original squared error directly to avoid sqrt/square round-off.
    peak_cap[0] = max(peak[0], peak_cap[0])
    wave_limit[0] = max(ref.wave[0, 0, 0], wave_limit[0])
    # The signed residual (predicted - observed)/observed exceeds -1
    # exactly when both signed changes have the same nonzero direction.
    sign_cap = np.where(
        ref.peak[:, 0] > -1, 1 - np.minimum(0.01, 0.5 * (1 + ref.peak[:, 0])), np.inf
    )
    return np.r_[
        1.08 * cells.ravel() + 1e-8,
        1.005 * ref.point.mean + 1e-10,
        wave_limit,
        peak_cap**2,
        sign_cap,
        np.where(abs(ref.levels[:, 0]) <= 1, 1.0, np.inf),
    ]


def _matrices(t: _Trial) -> np.ndarray:
    """Cell, mean, waveform, peak, signed direction and absolute extremum guards."""
    n = len(t.point.z) + 1
    sign = np.zeros_like(t.wave)
    sign[:, 0, :] = sign[:, :, 0] = -0.5 * t.peak
    sign[:, 0, 0] *= 2
    return np.concatenate(
        (
            t.point.cells.reshape(-1, n, n),
            t.point.cells.mean(axis=(0, 1))[None],
            t.wave,
            _square(t.peak),
            sign,
            _square(t.levels),
        )
    )


def _step(t: _Trial, caps: np.ndarray, radius: float) -> np.ndarray:
    """Solve the local constrained least-squares problem without new rollouts."""
    loss = t.point.loss / t.point.cost
    scale = 1 / np.sqrt(np.maximum(1.0, np.diag(loss)[1:]))
    g = loss[0, 1:] * scale
    h = loss[1:, 1:] * scale[:, None] * scale
    h.flat[:: len(g) + 1] += 1e-5
    active = np.isfinite(caps)
    q = _matrices(t)[active]
    cap = caps[active]
    b = q[:, 0, 1:] * scale
    a = q[:, 1:, 1:] * scale[:, None] * scale
    slack = 0.98 * np.maximum(cap - q[:, 0, 0], 0)
    norm = np.maximum(cap, np.sqrt(cap * np.trace(a, axis1=1, axis2=2)))
    low = np.maximum(-radius, -1 - t.point.z) / scale
    high = np.minimum(radius, 1 - t.point.z) / scale
    opt = minimize(
        lambda x: (0.5 * x @ h @ x + g @ x, h @ x + g),
        np.zeros_like(g),
        jac=True,
        bounds=list(zip(low, high, strict=True)),
        constraints={
            "type": "ineq",
            "fun": lambda x: (slack - (2 * b + a @ x) @ x) / norm,
            "jac": lambda x: -2 * (b + a @ x) / norm[:, None],
        },
        method="SLSQP",
        options={"maxiter": 60, "ftol": 1e-11},
    )
    return scale * np.clip(opt.x, low, high)


def solve(
    rows: list[dict],
    targets: list[str],
    evaluate: Evaluator,
    *,
    focus: dict,
    limit: int = 36,
) -> dict:
    """Return up to three verified response-improving training checkpoints.

    The first callback receives None. Further evaluations use displacements in
    [-1, 1], including for coordinates whose initial coefficient is zero.
    Invalid numerical attempts consume budget. Shape and schema errors propagate.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("Need a positive evaluation budget")
    panel = _Panel(rows, targets)
    calls = 0
    rejected = Counter()
    info = {"policy": "paired_response", "limit": limit}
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
                "scores": [s for _, s in kept],
            },
        }

    if not np.all(np.isfinite(panel.sd) & (panel.sd > 0)):
        return finish("undefined_normalization")
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            pairs = _pairs(panel, rows, focus)
            levels = _levels(panel)
    except ArithmeticError:
        return finish("invalid_observed_contrast")
    weight = 0.0

    def run(z):
        nonlocal calls, weight
        if calls >= limit:
            raise RuntimeError("Exceeded rollout allowance")
        calls += 1
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                values = evaluate(None if z is None else z.copy())
                trial = _trial(panel, pairs, levels, z, values)
                p = trial.point
                if z is None:
                    weight = 0.02 * trial.risk / max(1e-12, p.mean)
                p.loss = (
                    trial.wave[0] / WAVE**2
                    + _square(trial.peak[:1])[0] / EXTREME**2
                    + weight * p.loss
                )
                if not np.isfinite(p.loss).all() or not np.isfinite(trial.risk):
                    raise ArithmeticError("Nonfinite objective")
                return trial
        except ArithmeticError:
            rejected["arithmetic"] += 1
            return None

    ref = run(None)
    if ref is None:
        return finish("invalid_origin")
    info.update(
        reference=ref.report(),
        variables=len(ref.point.z),
        landmark_levels=len(levels),
        responses=len(pairs),
    )
    if not len(ref.point.z) or ref.risk <= 1e-12:
        return finish(
            "no_variables" if not len(ref.point.z) else "no_direction_required"
        )
    caps = _bounds(ref)

    def eligible(t):
        return bool(
            t.risk < ref.risk - max(1e-12, 1e-9 * ref.risk)
            and t.point.cost < ref.point.cost
            and t.point.misses <= ref.point.misses
            and t.point.retained >= ref.point.retained
            and np.all(_matrices(t)[:, 0, 0] <= caps)
            and np.all(t.peak[ref.peak[:, 0] > -1, 0] > -1)
        )

    current = ref
    radius = 1.0
    reason = "budget"
    while calls < limit:
        # Reserve two contraction checks only once a real improvement exists.
        budget = limit - 2 if limit >= 6 and history else limit
        if calls >= budget:
            break
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                step = _step(current, caps, radius)
        except (ArithmeticError, np.linalg.LinAlgError):
            reason = "unresolved_quadratic"
            break
        if not np.isfinite(step).all():
            reason = "unresolved_quadratic"
            break
        p = current.point
        accepted = False
        for _ in range(10):
            z = np.clip(p.z + step, -1, 1)
            change = np.r_[1, z - p.z]
            with np.errstate(over="ignore", invalid="ignore"):
                expected = p.cost - float(change @ p.loss @ change)
            if (
                calls >= budget
                or not np.any(z)
                or not np.isfinite(expected)
                or expected <= max(1e-14, 1e-10 * p.cost)
            ):
                break
            trial = run(z)
            if trial is not None:
                gain = p.cost - trial.point.cost
                if not eligible(trial):
                    rejected["protection_or_no_gain"] += 1
                elif trial.risk < current.risk and gain > 1e-4 * expected:
                    history.append((trial.point.z, trial.report()))
                    current = trial
                    radius = (
                        min(1.0, radius * 1.5) if gain > 0.7 * expected else radius / 2
                    )
                    accepted = True
                    break
                else:
                    rejected["objective"] += 1
            step *= 0.5
        if not accepted or current.risk <= 1e-12:
            if calls < budget:
                reason = "small_residual" if accepted else "no_verified_step"
            break

    if history:
        kept.append(history[-1])
        for fraction in (0.5, 0.125):
            if calls >= limit:
                break
            z = current.point.z * fraction
            if not np.any(z):
                continue
            trial = run(z)
            if trial is not None:
                if eligible(trial):
                    kept.append((z, trial.report()))
                else:
                    rejected["contraction"] += 1
        for z, report in reversed(history[:-1]):
            if len(kept) == 3:
                break
            if all(np.max(abs(z - v)) > 1e-3 * np.max(abs(z)) for v, _ in kept):
                kept.append((z, report))
        kept.sort(key=lambda x: x[1]["response_loss"])
    return finish(reason)
