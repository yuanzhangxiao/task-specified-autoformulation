"""Extend the maximal scalar affine equation with one input square or product.

For centered supplied signals x=u-mean_F(u), the equation is
y' = b + a*y + l*x + g*x' + k*x[j]*x[q]. All coefficients are shared,
unconstrained real numbers. The shift g*x' is equivalently the observation
y=z+g*x with an explicit ODE for z. Inputs are piecewise linear. The product
is evaluated continuously within each interval and is therefore quadratic.
Only named exogenous signals and the measured initial target enter forecasts.
"""

from itertools import combinations_with_replacement

import numpy as np
from scipy.optimize import least_squares
from scipy.special import hyp1f1

from autoformalism.research.public_latent_equations import _advance
from autoformalism.research.public_signal_equations import _events, _signals, _time


def families(names: list[str]) -> list[tuple[str, str]]:
    """Enumerate every unordered pair, including a square for each signal."""
    if any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(
        names
    ):
        raise ValueError("expected distinct nonempty signal names")
    return list(combinations_with_replacement(sorted(names), 2))


def _intervals(t, x, pair):
    """Polynomial coefficients for the product at fractional interval time s."""
    h = np.diff(t)
    left, delta = x[:-1], np.diff(x, axis=0)
    j, q = pair
    p0 = left[:, j] * left[:, q]
    p1 = left[:, j] * delta[:, q] + left[:, q] * delta[:, j]
    p2 = delta[:, j] * delta[:, q]
    return h, left, delta, p0, p1, p2


def _trajectory(intervals, initial, coef):
    """Integrate affine feedback against an at-most-quadratic interval forcing."""
    h, left, delta, p0, p1, p2 = intervals
    n = left.shape[1]
    intercept, feedback, gain = coef[0], coef[1], coef[-1]
    levels, shifts = coef[2 : 2 + n], coef[2 + n : -1]
    with np.errstate(over="raise", invalid="raise"):
        # Three normalized exponential moments integrate 1, s and s**2 on [0,1].
        uniform = np.all(h == h[0])
        z = feedback * (h[:1] if uniform else h)
        moments = [hyp1f1(1, k + 2, z) / (k + 1) for k in range(3)]
        m0, m1, m2 = moments
        step = m0 * (delta @ shifts) + h * (
            m0 * (intercept + feedback * initial + left @ levels + gain * p0)
            + m1 * (delta @ levels + gain * p1)
            + m2 * gain * p2
        )
        pred = initial + _advance(np.exp(z), step)
    if not np.isfinite(pred).all():
        raise FloatingPointError("nonfinite product forecast")
    return pred


def fit(
    rows: list[dict], target: str, drivers: tuple[str, str], max_nfev: int = 30
) -> dict:
    """Fit on training events with the scalar library's variance-normalized loss.

    One interval least-squares start, followed by at most max_nfev nonlinear
    least-squares evaluations for this complete support. Finite-difference and
    initialization calls are additional, as in the scalar library. A zero budget
    reports only the start. Weak-design rank is reported since training events
    need not identify all gains. Raises when the retained model cannot roll out.
    """
    if not rows or not target or max_nfev < 0:
        raise ValueError("training data, named target and nonnegative budget required")
    names = sorted(rows[0]["supplied"])
    if tuple(sorted(drivers)) not in families(names):
        raise ValueError("expected two named supplied drivers")
    drivers = tuple(sorted(drivers))
    pair = tuple(names.index(name) for name in drivers)
    events = _events(rows, target, names)
    centers = np.mean(np.concatenate([e.signals for e in events]), axis=0)
    observed = np.concatenate([e.target for e in events])
    floor = max(1e-12, 1e-6 * np.std(observed))
    matrices, responses, data = [], [], []
    for e in events:
        iv = _intervals(e.time, e.signals - centers, pair)
        h, left, delta, p0, p1, p2 = iv
        matrix = np.column_stack(
            (
                h,
                h * (e.target[:-1] + e.target[1:]) / 2,
                h[:, None] * (left + delta / 2),
                delta,
                h * (p0 + p1 / 2 + p2 / 3),
            )
        )
        matrices.append(matrix)
        responses.append(np.diff(e.target))
        weight = 1 / (max(np.std(e.target), floor) * np.sqrt(len(e.time)))
        data.append((iv, e.target, weight))
    design = np.vstack(matrices)
    norms = np.linalg.norm(design, axis=0)
    norms[norms == 0] = 1
    start, _, rank, _ = np.linalg.lstsq(
        design / norms, np.concatenate(responses), rcond=1e-12
    )
    coef = start / norms

    def residual(candidate):
        try:
            return np.concatenate(
                [
                    (_trajectory(iv, target_y[0], candidate) - target_y) * weight
                    for iv, target_y, weight in data
                ]
            )
        except FloatingPointError:
            return np.full(len(observed), 1e40)

    errors = residual(coef)
    if np.max(np.abs(errors)) >= 1e40:
        # The integrated weak fit may select an explosive feedback. A constant
        # forecast supplies a finite deterministic start under the same budget.
        coef = np.zeros_like(coef)
        errors = residual(coef)
    nfev = 0
    if max_nfev:
        result = least_squares(residual, coef, x_scale="jac", max_nfev=max_nfev)
        nfev = int(result.nfev)
        if np.linalg.norm(result.fun) < np.linalg.norm(errors):
            coef, errors = result.x, result.fun
    for iv, target_y, _ in data:
        _trajectory(iv, target_y[0], coef)
    loss = float(errors @ errors / len(data))
    if not np.isfinite(loss):
        raise FloatingPointError("nonfinite product training score")
    return {
        "id": "product(" + ",".join(drivers) + ")",
        "names": names,
        "drivers": list(drivers),
        "target": target,
        "input_centers": centers.tolist(),
        "coefficients": coef.tolist(),
        "n_parameters": len(coef),
        "weak_design_rank": int(rank),
        "optimizer_nfev": nfev,
        "train_nmse": loss,
    }


def forecast(model: dict, time, initial: float, supplied: dict) -> np.ndarray:
    """Raise on changed inventory, invalid data or a nonfinite forecast."""
    names = model["names"]
    if (
        set(names) != set(supplied)
        or model["target"] in supplied
        or not np.isfinite(initial)
    ):
        raise ValueError("expected fitted input inventory and a finite initial target")
    t = _time(time)
    x = _signals(supplied, names, t) - np.asarray(model["input_centers"])
    pair = tuple(names.index(n) for n in model["drivers"])
    return _trajectory(_intervals(t, x, pair), initial, model["coefficients"])
