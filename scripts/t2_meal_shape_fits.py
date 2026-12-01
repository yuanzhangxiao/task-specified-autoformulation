"""Fit a causal meal pulse response to levels, changes and extrema on fit events."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from scripts import t2_meal_history_fits as history

FAMILIES = ("pulse_history", "protected_pulse_history", "protected_pulse_recovery")
BUDGET = 480
# These times and orders apply across all events. No feature is an event clock.
PULSE_TAU = 7.0
ORDERS = (2, 4, 6, 9, 12, 16, 23)
RIDGE = 0.0003
WEIGHT_BOUND = 2.0
PROMINENCE = 10.0


def pulse_features(
    meal: np.ndarray, infusion: np.ndarray, dt: float, *, recovery: bool = False
) -> np.ndarray:
    """Filter the meal, its intensity and its interaction with prior exposure."""
    if (
        meal.ndim != 2
        or min(meal.shape) < 1
        or infusion.shape != meal.shape
        or not np.isfinite([meal, infusion]).all()
        or np.minimum(meal, infusion).min() < 0
        or not np.isfinite(dt)
        or dt <= 0
    ):
        raise ValueError("Require finite, nonnegative input rates and a positive step")
    lag = history.sequence.base.ode._lag
    zero = np.zeros(meal.shape[0])
    exposure = lag(lag(meal, zero, 40.0, dt), zero, 40.0, dt)
    # The same meal can have a different mixture of fast and slow responses
    # after a prior pulse. Infusion can also alter the within-meal response.
    drives = (
        (meal, ORDERS),
        (meal * (meal / (meal + 4.0)), ORDERS),
        (meal * (exposure / (0.2 + exposure)), ORDERS),
        (infusion * (exposure / (0.2 + exposure)), (1, 3, 6)),
    )
    states = []
    for drive, orders in drives:
        for j in range(1, max(orders) + 1):
            drive = lag(drive, zero, PULSE_TAU, dt)
            if j in orders:
                states.append(drive)
    if recovery:
        # A common slow component can retain a meal effect during the final hour.
        for drive, _ in drives[:3]:
            for j in range(1, 4):
                drive = lag(drive, zero, 90.0, dt)
                if j in (1, 3):
                    states.append(drive)
    return np.stack(states, axis=-1)


D_INDEX = [j for j in range(3 * len(ORDERS)) if j % len(ORDERS) in (1, 4, 6)]


@dataclass
class _System:
    base: history._System
    insulin_parent: np.ndarray
    features: np.ndarray
    disposal_indices: list[int]

    @classmethod
    def build(
        cls, endpoint: dict, rows: list[dict], *, recovery: bool = False
    ) -> _System:
        parent = history._system(endpoint, rows, "linear_memory")
        f = parent.forcing
        insulin = history.sequence.base.ode._lag(
            np.maximum(parent.drive, 0), f.i0, parent.insulin_tau, f.dt
        )
        features = pulse_features(f.meal, f.infusion, f.dt, recovery=recovery)
        extra = (
            list(range(features.shape[-1] - 5, features.shape[-1], 2))
            if recovery
            else []
        )
        return cls(parent, insulin, features, D_INDEX + extra)

    def curves(self, x: np.ndarray, scales: np.ndarray, *, jac: bool = False):
        """Positive modulation of the insulin solution, then causal delayed disposal."""
        base, f = self.base, self.base.forcing
        n = len(scales)
        ins_features = self.features / scales
        disp_features = ins_features[..., self.disposal_indices]
        bounded = np.tanh(ins_features @ x[:n])
        insulin = self.insulin_parent * np.exp(bounded)
        mean, sd = base.insulin_normalizer
        lag = history.sequence.base.ode._lag
        action = lag((insulin - mean) / sd, (f.i0 - mean) / sd, base.action_tau, f.dt)
        disposal = base.d_base + base.disposal_scale * (
            base.d_action * action + disp_features @ x[n:]
        )
        every = slice(None, None, f.substeps)
        y = {
            "Gp": base.gp[:, every],
            "I": insulin[:, every],
            "U": (f.uii + np.maximum(disposal, 0))[:, every],
        }
        if not jac:
            return y
        ji = (insulin * (1 - bounded**2))[..., None] * ins_features
        e, t, n = ji.shape
        stacked = ji.transpose(0, 2, 1).reshape(-1, t)
        da = lag(stacked / sd, np.zeros(e * n), base.action_tau, f.dt)
        da = da.reshape(e, n, t).transpose(0, 2, 1)
        ju = base.disposal_scale * np.concatenate(
            [base.d_action * da, disp_features], axis=-1
        )
        ju *= (disposal > 0)[..., None]
        return (
            y,
            np.pad(ji[:, every], ((0, 0), (0, 0), (0, len(self.disposal_indices)))),
            ju[:, every],
        )


@dataclass
class _ShapeLoss:
    lag: int
    bracket: int
    anchors: tuple[np.ndarray, np.ndarray]
    amplitude: float
    late_indices: tuple[np.ndarray, int] | None

    @classmethod
    def from_fit(
        cls, rows: list[dict], y: np.ndarray, *, recovery: bool = False
    ) -> _ShapeLoss:
        """Collect fit-only peak, valley and endpoint indices after a meal."""
        d = float(np.diff(rows[0]["time"])[0])
        meal_key = history.sequence.base.MEAL
        pairs = []
        late_events = []
        late_steps = max(1, round(60 / d))
        for e, row in enumerate(rows):
            active = np.flatnonzero(np.asarray(row["inputs"][meal_key]) > 0)
            if len(active):
                start = max(0, active[0] - 1)
                if recovery and start + late_steps < y.shape[1]:
                    late_events.append(e)
                sample = y[e, start:]
                peaks = find_peaks(sample, prominence=PROMINENCE)[0]
                troughs = find_peaks(-sample, prominence=PROMINENCE)[0]
                indices = np.unique(
                    np.r_[peaks + start, troughs + start, y.shape[1] - 1]
                )
                pairs.extend((e, j) for j in indices)
        indices = np.array(pairs, dtype=int).reshape(-1, 2).T
        return cls(
            min(y.shape[1] - 1, max(1, round(10 / d))),
            min(y.shape[1] - 1, max(1, round(12 / d))),
            (indices[0], indices[1]),
            np.sqrt(y.size / max(1, len(pairs))),
            (np.array(late_events, dtype=int), late_steps) if late_events else None,
        )

    def values(self, a: np.ndarray) -> np.ndarray:
        """Stack level errors, ten-minute changes and local extremum contrasts."""
        e, j = self.anchors
        left = np.maximum(0, j - self.bracket)
        right = np.minimum(a.shape[1] - 1, j + self.bracket)
        shape = (-1, *a.shape[2:])
        anchored = self.amplitude * a[e, j]
        late = []
        if self.late_indices:
            events, steps = self.late_indices
            scale = np.sqrt(a.shape[0] * a.shape[1] / len(events))
            late = [
                scale * a[events, -1],
                scale * (a[events, -1] - a[events, -1 - steps]),
            ]
        return np.concatenate(
            [
                a[:, 1:].reshape(shape),
                (2 * (a[:, self.lag :] - a[:, : -self.lag])).reshape(shape),
                0.65 * anchored,
                anchored - self.amplitude * a[e, left],
                anchored - self.amplitude * a[e, right],
                *late,
            ],
            axis=0,
        )


def fit(
    sequence_endpoint: dict, rows: list[dict], family: str, *, budget: int = BUDGET
) -> dict:
    """Fit shared coefficients, retaining a feasible iterate in the protected arm."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown pulse family {family}")
    if type(budget) is not int or budget <= 0:
        raise ValueError("Require a positive integer evaluation budget")
    ids = [r["trajectory_id"] for r in rows]
    if (
        not ids
        or len(set(ids)) != len(ids)
        or not all(s.startswith("train_") for s in ids)
    ):
        raise ValueError("Require distinct public training events")
    recovery = family == "protected_pulse_recovery"
    warm = None
    if recovery and budget > 1:
        warm = fit(
            sequence_endpoint, rows, "protected_pulse_history", budget=budget // 2
        )
    warm_used = warm["nfev"] if warm else 0
    system = _System.build(sequence_endpoint, rows, recovery=recovery)
    scales = np.maximum(0.02, system.features.std(axis=(0, 1)))
    width = len(scales) + len(system.disposal_indices)
    y = {k: np.stack([r["targets"][k] for r in rows]) for k in ("I", "U")}
    if not all(np.isfinite(v).all() for v in y.values()):
        raise ValueError("Require finite training targets")
    shape = _ShapeLoss.from_fit(rows, y["I"], recovery=recovery)
    sd = sequence_endpoint["parent"]["scales"]
    nobs = y["I"][:, 1:].size
    ridge = np.sqrt(RIDGE * nobs)
    start = np.zeros(width)
    reference = None
    if warm:
        n = len(warm["feature_scales"])
        coef = warm["coefficients"]
        start[:n] = coef[:n]
        start[len(scales) : len(scales) + len(D_INDEX)] = coef[n:]
        reference = np.array(
            [warm["parent_fit_rmse_normalized"][k] for k in ("I", "U")]
        )
    protected = family != "pulse_history"
    best_x, best_loss = start.copy(), np.inf
    last = None
    cache = None

    def evaluate(x):
        nonlocal reference, last, cache, best_x, best_loss
        if last is None or not np.array_equal(x, last):
            p, ji, ju = system.curves(x, scales, jac=True)
            i = (p["I"] - y["I"]) / sd["I"]
            u = (p["U"][:, 1:] - y["U"][:, 1:]) / sd["U"]
            ji, ju = ji / sd["I"], ju[:, 1:] / sd["U"]
            rmse = np.sqrt([np.mean(i[:, 1:] ** 2), np.mean(u**2)])
            if reference is None:
                reference = rmse.copy()  # least_squares always starts at the parent.
            r = [shape.values(i), u.ravel(), ridge * x]
            j = [shape.values(ji), ju.reshape(-1, width), ridge * np.eye(width)]
            if protected:
                # Preserve the best feasible iterate, even if a later step trades
                # one target for the others. The zero edit is exactly feasible.
                factor = 8 * np.sqrt(nobs)
                excess = np.maximum(rmse - reference, 0)
                g = [
                    (r0[..., None] * g0).mean(axis=(0, 1)) / max(s, 1e-12)
                    for s, r0, g0 in zip(
                        rmse, [i[:, 1:], u], [ji[:, 1:], ju], strict=True
                    )
                ]
                r.append(factor * excess)
                j.append(factor * (excess > 0)[:, None] * np.stack(g))
            residual = np.concatenate(r)
            loss = residual @ residual
            if loss < best_loss and (
                not protected or np.all(rmse <= reference + 1e-12)
            ):
                best_x, best_loss = x.copy(), loss
            cache = residual, np.vstack(j)
            last = x.copy()
        return cache

    result = least_squares(
        lambda x: evaluate(x)[0],
        start,
        jac=lambda x: evaluate(x)[1],
        bounds=(-WEIGHT_BOUND, WEIGHT_BOUND),
        max_nfev=budget - warm_used,
        ftol=1e-7,
        xtol=1e-7,
        gtol=1e-7,
    )
    return {
        "family": family,
        "source": sequence_endpoint,
        "fit_ids": ids,
        "feature_scales": scales.tolist(),
        "coefficients": best_x.tolist(),
        "fit_objective": float(best_loss),
        "fit_status": int(result.status),
        "qualified": bool(np.isfinite(best_loss)),
        "nfev": int(result.nfev) + warm_used,
        "warm_nfev": warm_used,
        "recovery_nfev": int(result.nfev) if recovery else 0,
        "budget": budget,
        "fit_extrema_and_endpoint_anchors": len(shape.anchors[0]),
        "parent_fit_rmse_normalized": dict(
            zip(("I", "U"), reference.tolist(), strict=True)
        ),
        "exact_parent_returned": bool(not np.any(best_x)),
    }


def predict(endpoint: dict, row: dict) -> dict[str, np.ndarray]:
    """Forecast with supplied forcings and observed target initial values only."""
    if endpoint["family"] not in FAMILIES:
        raise ValueError("Unknown pulse family")
    model = _System.build(
        endpoint["source"],
        [row],
        recovery=endpoint["family"] == "protected_pulse_recovery",
    )
    scales, coef = (np.asarray(endpoint[k]) for k in ("feature_scales", "coefficients"))
    n = model.features.shape[-1]
    if (
        scales.shape != (n,)
        or coef.shape != (n + len(model.disposal_indices),)
        or not np.isfinite(coef).all()
        or not np.isfinite(scales).all()
        or np.any(scales <= 0)
        or np.any(np.abs(coef) > WEIGHT_BOUND)
    ):
        raise ValueError("Invalid pulse coefficients or feature scales")
    pred = model.curves(coef, scales)
    if any(not np.isfinite(v).all() or v.min() < -1e-8 for v in pred.values()):
        raise ValueError("Unqualified meal forecast")
    return {k: v[0] for k, v in pred.items()}
