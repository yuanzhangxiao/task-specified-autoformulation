"""Refit a scalar support, optionally adding one exogenous term or hidden memory.

The inherited scalar coefficients remain free. A product contributes
g*(u-center_u)*(v-center_v) to the derivative. A lag contributes z, with
z' = g*(u-center_u) - decay*z and a shared z(0). Centers are the fitting-sample
means. On sparse supports the centering convention is part of the family.
Input knots define continuous piecewise-linear forcing. Forecasts use only
the initial target reading and supplied signals.
"""

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research import nonlinear_input_family as product
from autoformalism.research import public_latent_equations as lag
from autoformalism.research import public_signal_equations as scalar


def _structure(model: dict, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compile only the explicitly listed scalar terms, preserving tied contrasts."""
    target = model["target"]
    terms, coef = [], []
    for item in model["terms"]:
        kind, channels = item["kind"], tuple(item["channels"])
        if kind == "increment":
            valid = len(channels) == 1 and channels[0] in names
        elif kind in {"level", "contrast"}:
            valid = len(channels) == (1 if kind == "level" else 2) and set(
                channels
            ) <= {
                target,
                *names,
            }
        else:
            valid = kind == "constant" and not channels
        if not valid:
            raise ValueError("invalid parent scalar term or undeclared source")
        terms.append(scalar.Term(kind, channels))
        coef.append(item["coefficient"])
    coefficients = np.asarray(coef, dtype=float)
    if target in names or not np.isfinite(coefficients).all():
        raise ValueError("expected a finite fitted scalar parent and exogenous inputs")
    return scalar._compile(terms, target, names), coefficients


def _driver_indices(kind: str, drivers: tuple[str, ...], names: list[str]) -> list[int]:
    """A scalar refit uses no new drivers, a lag one, and a product two."""
    if (
        len(drivers) != {"scalar": 0, "lag": 1, "product": 2}.get(kind)
        or not set(drivers) <= set(names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(
            "expected scalar, product or lag with declared supplied drivers"
        )
    return [names.index(s) for s in drivers]


def _rollout(t, x, initial, scalar_coef, drivers, centers, extra):
    """Superpose the exact extra forcing on the exact parent rollout."""
    base = scalar._rollout(t, x, initial, scalar_coef)
    if not drivers:
        return base
    if len(drivers) == 2:
        gain = extra[0]
        if gain == 0:
            return base
        iv = product._intervals(t, x[:, drivers] - centers, (0, 1))
        # The product response has zero initial, intercept, levels and shifts.
        added = product._trajectory(iv, 0.0, [0.0, scalar_coef[1], 0, 0, 0, 0, gain])
    else:
        gain, initial_z, decay = extra
        if gain == 0 and initial_z == 0:
            return base
        columns = lag._design(t, x[:, drivers] - centers, [0], [-scalar_coef[1], decay])
        added = columns[:, -2:] @ [gain, initial_z]
    result = base + added
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite local extension forecast")
    return result


def fit(
    parent: dict,
    rows: list[dict],
    *,
    kind: str,
    drivers: tuple[str, ...],
    max_nfev: int = 30,
) -> dict:
    """Fit a local extension, retaining the parent warm start if it scores better.

    The objective is equal-event MSE divided by pooled fitting target variance.
    A single least-squares run has at most max_nfev SciPy evaluations, excluding
    finite differences. A zero budget returns the parent embedded in the child.
    """
    if not rows or type(max_nfev) is not int or max_nfev < 0:
        raise ValueError("expected training events and a nonnegative evaluation budget")
    names = sorted(rows[0]["supplied"])
    drivers = tuple(sorted(drivers))
    indices = _driver_indices(kind, drivers, names)
    matrix, baseline = _structure(parent, names)
    events = scalar._events(rows, parent["target"], names)
    centers = np.mean(np.concatenate([e.signals[:, indices] for e in events]), axis=0)
    scale = float(np.std(np.concatenate([e.target for e in events])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("equal-event NMSE requires positive finite target variance")
    weights = [1 / (scale * np.sqrt(len(e.time))) for e in events]
    if kind == "lag":
        span = max(e.time[-1] - e.time[0] for e in events)
        dt = np.median(np.concatenate([np.diff(e.time) for e in events]))
        bounds = np.log([0.05 / span, 10 / dt])
        start = np.r_[baseline, 0.0, 0.0, np.mean(bounds)]
    elif kind == "product":
        start = np.r_[baseline, 0.0]
    else:
        start = baseline.copy()
    lo, hi = np.full_like(start, -np.inf), np.full_like(start, np.inf)
    if kind == "lag":
        lo[-1], hi[-1] = bounds
    size = sum(len(e.time) for e in events)

    def parameters(candidate):
        tail = candidate[len(baseline) :].copy()
        if kind == "lag":
            tail[-1] = np.exp(tail[-1])
        return matrix @ candidate[: len(baseline)], tail

    def residual(candidate):
        coef, extra = parameters(candidate)
        try:
            with np.errstate(over="raise", invalid="raise"):
                return np.concatenate(
                    [
                        w
                        * (
                            _rollout(
                                e.time,
                                e.signals,
                                e.target[0],
                                coef,
                                indices,
                                centers,
                                extra,
                            )
                            - e.target
                        )
                        for e, w in zip(events, weights, strict=True)
                    ]
                )
        except FloatingPointError:
            return np.full(size, 1e50)

    base_residual = residual(start)
    if np.all(base_residual == 1e50):
        raise ValueError("parent warm start failed to forecast the fitting events")
    base_loss = float(base_residual @ base_residual / len(events))
    if not np.isfinite(base_loss):
        raise ValueError("parent has a nonfinite fitting score")
    best, loss, calls = start, base_loss, 0
    optimizer_status = "start_only" if len(start) else "no_parameters"
    if max_nfev and len(start):
        try:
            result = least_squares(
                residual, start, bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev
            )
        except (ArithmeticError, np.linalg.LinAlgError, ValueError) as exc:
            # The embedded parent already yielded a verified feasible endpoint.
            optimizer_status = "numerical_failure: " + type(exc).__name__
            calls = None
        else:
            trial = float(result.fun @ result.fun / len(events))
            calls = int(result.nfev)
            optimizer_status = "retained_start"
            if trial < loss and not np.all(result.fun == 1e50):
                best, loss = result.x, trial
                optimizer_status = "improved"
    _, extra = parameters(best)
    model = {
        "kind": kind,
        "target": parent["target"],
        "names": names,
        "terms": [
            item | {"coefficient": float(c)}
            for item, c in zip(parent["terms"], best[: len(baseline)], strict=True)
        ],
        "drivers": list(drivers),
        "input_centers": centers.tolist(),
        "n_parameters": len(best),
        "optimizer_nfev": calls,
        "optimizer_status": optimizer_status,
        "parent_train_nmse": base_loss,
        "train_nmse": loss,
    }
    if len(extra):
        model["gain"] = float(extra[0])
    if kind == "lag":
        name = "lag_" + drivers[0]
        while name in {parent["target"], *names}:
            name += "_"
        model.update(
            latent_state=name, latent_initial=float(extra[1]), decay=float(extra[2])
        )
    return model


def forecast(model: dict, time, initial: float, supplied: dict) -> np.ndarray:
    """Generate the target using its measured initial and declared control schedules."""
    names = model["names"]
    if set(supplied) != set(names) or not np.isfinite(initial):
        raise ValueError(
            "expected the fitted input inventory and finite target initial"
        )
    indices = _driver_indices(model["kind"], model["drivers"], names)
    matrix, coef = _structure(model, names)
    t = scalar._time(time)
    x = scalar._signals(supplied, names, t)
    centers = np.asarray(model["input_centers"], dtype=float)
    extra = [model["gain"]] if indices else []
    if model["kind"] == "lag":
        if model["decay"] <= 0:
            raise ValueError("latent decay must be positive")
        extra.extend([model["latent_initial"], model["decay"]])
    if centers.shape != (len(indices),) or not np.isfinite([*extra, *centers]).all():
        raise ValueError("invalid local extension parameters")
    return _rollout(t, x, initial, matrix @ coef, indices, centers, extra)
