"""Matched block searches on fixed, already admitted training graphs."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from autoformalism.research import fit_protection, intervention_guards
from autoformalism.research.feature_refit import _square
from autoformalism.research.feedback_limits import Limits
from scripts import continue_guarded_response as release
from scripts import load_coupled_fit, refit_feedback

EPS = fit_protection.ROUND_OFF
BUDGET = 100
# Consistent with ProtectedSearch.evaluate. Terminal acceptance additionally
# requires a fresh, unscaled replay of the original protection limits.
SEARCH_SLACK = 1e-8
SOLVER_FTOL = 1e-9
GOALS = ("window", "levels", "level_budget")


def protect(goal: str, key: str, evidence: dict) -> bool:
    """Allow only unrelated event levels to use the prior event allowance."""
    return (
        goal != "level_budget"
        or not key.startswith("level/")
        or any(
            key.startswith(f"level/{item['pair'][side]}/")
            for item in evidence["pairs"]
            for side in ("on", "off")
        )
    )


def anchors(
    engine, evidence: dict, original: list, current: list
) -> tuple[Limits, Limits]:
    """Freeze the original sample window even if the candidate's largest miss moved."""
    old = Limits(engine, evidence, original)
    before = old.compare(current)["window_rmse"]
    if before == 0:
        # A perfect comparator has no relative error scale. Keep its zero
        # losses and measure the guard on the original window scale instead.
        current_limits = Limits(engine, evidence, original)
        current_limits.base = {
            k: v[0]
            for k, v in current_limits.losses(current_limits.errors(current)).items()
        }
        return old, current_limits
    sel = evidence["selection"] | {"rmse": before}
    return old, Limits(engine, evidence | {"selection": sel}, current)


def _mean_levels(errors, regions):
    """Return residuals whose mean square gives equal weight to events and outputs."""
    count = sum(s.stop - s.start - 1 for s in regions)
    return np.concatenate(
        [
            errors[:, s.start + 1 : s.stop].reshape(-1, errors.shape[-1])
            * np.sqrt(count / (len(regions) * (s.stop - s.start - 1)))
            for s in regions
        ]
    )


def projection(tangent: np.ndarray) -> dict:
    """Optimistic residual energy removable in the unrestricted linearization."""
    residual = tangent[:, 0]
    jac = tangent[:, 1:]
    norms = np.linalg.norm(jac, axis=0)
    active = norms > 0
    basis, values, _ = np.linalg.svd(
        jac[:, active] / norms[active], full_matrices=False
    )
    rank = 0 if not len(values) else int(np.count_nonzero(values > values[0] * 1e-8))
    size = np.linalg.norm(residual)
    fraction = np.linalg.norm(basis[:, :rank].T @ residual) / size if size else 0.0
    return {
        "rank": rank,
        "relative_cutoff": 1e-8,
        "fraction": min(1.0, float(fraction**2)),
    }


def _phase_cap(reserved: float, loss: float) -> float:
    """Use the ordinary reserve or half the available headroom, whichever fits."""
    limit = reserved / (1 - intervention_guards.RESERVE)
    return min(limit, max(reserved, (loss + limit) / 2))


class BlockSearch(release._Preserve):
    """Move only free coordinates selected by the graph."""

    def __init__(self, packet, original, evidence, keys, goal, budget=BUDGET):
        e = refit_feedback.engine_for(packet)
        # Match the independently scored endpoint instead of making an exact
        # incumbent appear infeasible due to a search/replay grid discrepancy.
        e.set_resolution(2 * e.substeps)
        super().__init__(
            e, packet["restricted"], [], budget, "effects", packet["original"]
        )
        if (
            not keys
            or len(keys) != len(set(keys))
            or not set(keys) <= set(self.names)
            or goal not in GOALS
            or type(budget) is not int
            or budget < 2
        ):
            raise ValueError("Invalid coupled search request")
        idx = [self.names.index(k) for k in keys]
        locked = e.vector(packet["fit"]["parameters"])
        shift = self.encode(locked)
        self.lo = (self.lo - shift)[idx]
        self.hi = (self.hi - shift)[idx]
        self.origin = locked
        self.active = self.active[idx]
        self.names = list(keys)
        prev = self.units[idx]
        self.units = np.maximum(0.1, abs(locked[self.active]))
        # Preserve sign bounds in physical coordinates when changing units.
        self.lo *= prev / self.units
        self.hi *= prev / self.units
        if "expanded_route" in packet:
            bounds = load_coupled_fit.coordinate_bounds(
                e, packet["expanded_route"], original["fit"]["parameters"]
            )
            for j, k in enumerate(keys):
                if k in bounds:
                    lo, hi = bounds[k]
                    v = locked[self.active[j]]
                    self.lo[j] = max(self.lo[j], (lo - v) / self.units[j])
                    self.hi[j] = min(self.hi[j], (hi - v) / self.units[j])
        if np.any(self.lo > 1e-12) or np.any(self.hi < -1e-12):
            raise ValueError("Invalid starting coefficient bounds")
        self.goal = goal
        old, now = anchors(e, evidence, original["curves"], packet["curves"])
        self.now = now
        self.reference = now.errors(packet["curves"])
        # An admitted fit can already have used most of its phase allowance.
        # A fixed interior margin then rejects the known feasible starting point.
        self.blocks = [
            (
                j,
                a,
                b,
                region,
                _phase_cap(
                    cap,
                    _square((self.reference[j, a] - self.reference[j, b])[region])[0],
                ),
            )
            for j, a, b, region, cap in self.blocks
        ]
        self.regions = [
            v for k, v in now.events.items() if k != evidence["selection"]["on"]
        ]
        self.fn = self._objective
        self.caps /= 1 - intervention_guards.RESERVE
        self.caps = np.minimum(
            self.caps,
            np.minimum(
                fit_protection.search_caps(e, original["report"]),
                fit_protection.search_caps(e, packet["report"]),
            ),
        )
        self.protected = {}
        for k, prior in old.base.items():
            # Retain the original allowance even if the expanded fit consumed
            # part of it. Reserve part of any remaining headroom for replay.
            if not protect(goal, k, evidence):
                continue
            value = now.base[k]
            self.protected[k] = value + 0.5 * max(0.0, min(EPS, prior + EPS - value))
        self.primary = []
        for item in evidence["pairs"]:
            p = item["pair"]
            a, b = now._slices(p, p["start"])
            j = e.names.index(p["target"])
            signal = (e.obs[j, a] - e.obs[j, b]) / e.scale[j]
            peak = int(np.argmax(abs(signal)))
            error = (
                self.reference[j, a.start + peak, 0]
                - self.reference[j, b.start + peak, 0]
            )
            cap = (
                min(
                    signal[peak] ** 2 * p["phase_errors"]["peak"]["rmse"] ** 2, error**2
                )
                + min(signal[peak] ** 2, 1) * EPS / 2
            )
            self.primary.append((j, a.start + peak, b.start + peak, cap))
        self.window_unit = (now.unit / old.unit) ** 2
        self.window_cap = min(1.0, _square(old.objective(self.reference))[0]) + EPS / (
            2 * old.unit**2
        )
        if not self.regions or any(len(r.time) < 2 for r in e.rows):
            raise ValueError("Missing level comparison")

    def _objective(self, errors):
        if self.goal != "window":
            return _mean_levels(errors, self.regions)
        return self.now.objective(errors)

    def additional_guards(self, errors):
        guards = list(super().additional_guards(errors))
        for k, v in self.now.losses(errors).items():
            if k not in self.protected:
                continue
            slack = -v
            slack[0] += self.protected[k]
            guards.append(slack / max(self.protected[k], EPS))
        for j, i, k, cap in self.primary:
            slack = -_square((errors[j, i] - errors[j, k])[None, :])
            slack[0] += cap
            guards.append(slack / max(cap, 1e-12))
        window = -_square(self.now.objective(errors)) * self.window_unit
        window[0] += self.window_cap
        guards.append(window)
        return tuple(guards)

    def paired_guards(self, outputs):
        # Use half of the previous numerical reserve. The previous solution
        # may be at its search boundary, slightly on either side on replay.
        rows = super().paired_guards(outputs)
        for row in rows:
            row[0] += intervention_guards.RESERVE / 2
        return rows


def optimize(search: BlockSearch, start: int) -> dict:
    """Scale local displacements by their predicted effects on the outputs."""
    if type(start) is not int or start not in (0, 1):
        raise ValueError("Expected two starts")
    origin = np.zeros(len(search.names))
    errors, _, base = search.evaluate(origin, True)
    if np.max(abs(errors[..., 0] - search.reference[..., 0])) > 1e-10:
        raise ValueError("Mismatched training endpoint")
    sensitivity = np.sqrt(np.mean(errors[..., 1:] ** 2, axis=(0, 1)))
    units = np.maximum(1.0, sensitivity / 0.01)
    # Precondition each constraint row, without altering the feasible set.
    rows = np.maximum(1e-6, np.linalg.norm(base[:, 1:] / units, axis=1))
    rows[0] = max(np.linalg.norm(base[0, 1:] / units), 1e-10)
    lo = np.maximum(-units, search.lo * units)
    hi = np.minimum(units, search.hi * units)
    direction = np.array(
        [1 if search.e.keys.index(k) % 2 else -1 for k in search.names]
    )
    x0 = np.clip(start * 0.1 * direction, lo, hi)
    cache = {"x": origin, "matrix": base}
    best = None
    status = "budget"
    ok = False
    terminal = None
    failures = 0

    def evaluate(x, grad=False):
        nonlocal best, failures
        if not np.array_equal(x, cache["x"]) or (
            grad and cache["matrix"].shape[1] == 1
        ):
            try:
                raw = search.evaluate(x / units, grad)[2]
                if not np.isfinite(raw).all():
                    raise ArithmeticError("Invalid constraints")
            except ArithmeticError:
                failures += 1
                if grad:
                    raise
                raw = np.full((len(base), 1), -1e8)
                raw[0] = 1e8
            cache.update(x=x.copy(), matrix=raw)
        mat = cache["matrix"]
        if (
            np.all((lo <= x) & (x <= hi))
            and min(mat[1:, 0]) >= -SEARCH_SLACK
            and (best is None or mat[0, 0] < best[0])
        ):
            best = float(mat[0, 0]), x.copy()
        return mat / rows[:, None]

    def physical(x):
        return dict(zip(search.e.keys, search.decode(x / units).tolist(), strict=True))

    evaluate(origin)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = minimize(
                lambda x: evaluate(x)[0, 0],
                x0,
                method="SLSQP",
                jac=lambda x: evaluate(x, True)[0, 1:] / units,
                bounds=list(zip(lo, hi, strict=True)),
                constraints={
                    "type": "ineq",
                    "fun": lambda x: evaluate(x)[1:, 0],
                    "jac": lambda x: evaluate(x, True)[1:, 1:] / units,
                },
                options={"ftol": SOLVER_FTOL, "maxiter": search.limit},
            )
            end = evaluate(result.x)[:, 0] * rows
            terminal = physical(result.x)
            status = str(result.message)
            ok = bool(
                result.success
                and np.all((lo <= result.x) & (result.x <= hi))
                and min(end[1:]) >= -SEARCH_SLACK
            )
            if ok and (best is None or end[0] <= best[0] + 1e-10):
                best = float(end[0]), result.x.copy()
    except (TimeoutError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        status = "budget" if isinstance(exc, TimeoutError) else "numerical_failure"
    params = physical(best[1]) if best else None
    return {
        "start": start,
        "local_projection": {
            "objective": projection(search._objective(errors)),
            "unexposed": {
                name: projection(_mean_levels(errors[j : j + 1], search.regions))
                for j, name in enumerate(search.e.names)
            },
        },
        "initial": physical(x0),
        "keys": search.names,
        "budget": search.limit,
        "calls": search.calls,
        "jacobians": search.jacobians,
        "failures": failures,
        "stop": status,
        "success": ok,
        "terminal_matches": ok and params == terminal,
        "parameters": params,
        "terminal": terminal,
        "objective": best[0] if best else None,
        "before": float(base[0, 0]),
        "base_slack": float(np.min(base[1:, 0])),
        "unit_box_active": bool(best and max(abs(best[1] / units)) >= 1 - 1e-7),
    }
