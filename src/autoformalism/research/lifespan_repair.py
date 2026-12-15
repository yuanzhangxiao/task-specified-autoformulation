"""Bounded changes to a terminal rate, with protected age-group comparisons."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import least_squares, minimize

from autoformalism.research import grouped_rate_revision as gr
from autoformalism.research import public_age_ode as ode
from autoformalism.research.grouped_incidence import Bands


@dataclass(frozen=True)
class Edit:
    """Power zero keeps the parent's multiplier independent of age."""

    power: int
    transient: bool
    background: bool

    @property
    def label(self) -> str:
        return (
            f"power{self.power}-decay{int(self.transient)}-base{int(self.background)}"
        )

    def apply(self, spec: dict) -> dict:
        """Keep all states and parameters. Integrate the changed instantaneous rate."""
        child = deepcopy(spec)
        f = child["formula"]
        if self.power not in (0, 1, 2, 4, 8) or set(f["parameters"]) - set("abcd"):
            raise ValueError("Unsupported edit or nonpublic parent")
        expr = "gain * (" + f["equations"]["rate"] + ")"
        if self.power:
            expr += f" * exp(-atten * t ** {self.power})"
        if self.background:
            expr += " + floor_gain"
        if self.transient:
            expr += " + pulse_gain * exp(-decay * t)"
        used = set(ode.PARSER.parse(expr, location="rate").symbols)
        for name in ("gain", "atten", "floor_gain", "pulse_gain", "decay"):
            if name in used:
                f["parameters"][name] = 1.0
        return gr._put_rate(child, expr)


def menu(background: bool) -> list[Edit]:
    """Always enumerate the unchanged equation first."""
    return [
        Edit(power, transient, floor)
        for power, transient, floor in product(
            (0, 1, 2, 4, 8), (False, True), (False, True)
        )
        if (floor if background else (not floor or transient))
    ]


def pool(r: np.ndarray) -> np.ndarray:
    """The 85+ row contributes just once under all age-weight assumptions."""
    if len(r) not in (18, 19, 20):
        raise ValueError("Expected 17 closed groups followed by 1 to 3 subintervals")
    return np.concatenate([r[:17], r[17:].mean(axis=0, keepdims=True)])


def replay(spec: dict, params: dict, stop: int) -> dict:
    """Recompute on finer grids. Divide the first integral at age one."""
    values = ode.forecast(spec, {"params": params, "scale": 1.0}, stop)
    finer = ode.Curve(spec, stop, 40)
    [(obs, states)] = finer.engine.run(
        [finer.record], np.array([params[n] for n in finer.names])
    )
    grid = np.diff(obs[0, ::40]) * 20
    if (
        np.min(states) < -1e-9
        or np.min(obs[1]) < -1e-9
        or not np.allclose(grid, values["curve"], rtol=1e-4, atol=1e-4)
    ):
        raise ArithmeticError("Fine replay failed")
    split = np.diff(obs[0, [0, 8, 40]]) / [0.01, 0.04]
    if min(split) <= 0:
        raise ArithmeticError("Invalid split rates")
    return {"predicted": pool(grid).tolist(), "split": split.tolist()}


def features(data: Bands, rates: np.ndarray) -> dict:
    """Assess directions and relative errors on all observed pairs of neighbors."""
    if data.start or len(data.cases) != 18 or min(data.cases) <= 0:
        raise ValueError("Need all positive pooled groups")
    rates = np.asarray(rates)
    if rates.shape != (18,) or not np.isfinite(rates).all() or min(rates) <= 0:
        raise ValueError("Expected 18 positive rates")
    delta = np.diff(data.observed)
    change = np.diff(rates)
    score = ode.score(data, {"curve": rates})
    err = np.abs(score["signed_pct"])
    return score | {
        "maximum": float(err.max()),
        "adult": float(err[5:17].mean()),
        "young": float(err[:5].mean()),
        "wrong_sign": np.where((delta != 0) & (delta * change <= 0))[0].tolist(),
        "weak_decline": np.where((delta < 0) & (change > delta / 2))[0].tolist(),
    }


def violations(score: dict, parent: dict) -> list[str]:
    """All constraints are checked again outside the optimizer."""
    failed = []
    for field in ("wrong_sign", "weak_decline"):
        if score[field]:
            failed.append(field)
    if np.any(np.abs(score["signed_pct"]) > limits(parent) + 1e-6):
        failed.append("group")
    if score["adult"] > max(2.0, 1.10 * parent["adult"]) + 1e-6:
        failed.append("adult")
    if score["deviance"] > 1.10 * parent["deviance"] + 1e-5:
        failed.append("deviance")
    return failed


def limits(parent: dict) -> np.ndarray:
    err = np.abs(parent["signed_pct"])
    return np.where(err == err.max(), err, np.maximum(5.0, 1.1 * err))


class Risk:
    """Use log parameters and differentiate the same integrated group means."""

    def __init__(self, spec: dict, data: Bands, stop: int, parent: dict):
        import casadi as ca

        self.data = data
        self.parent = parent
        curve = ode.Curve(spec, stop, 10)
        self.names = curve.names
        flow, args = curve.record
        logp = ca.MX.sym("logp", len(self.names))
        obs, states = flow(ca.exp(logp), *args)
        integral = obs[0, ::10].T
        averages = (integral[1:] - integral[:-1]) * 20
        self.predict = ca.Function(
            "values",
            [logp],
            [
                averages,
                ca.jacobian(averages, logp),
                ca.mmin(obs[1, :]),
                ca.mmin(states),
            ],
        )
        self.last = None

    def evaluate(self, z: np.ndarray) -> tuple:
        if self.last is not None and np.array_equal(self.last, z):
            return self.cache
        r, j, low, state = self.predict(z)
        y = pool(np.asarray(r).ravel())
        jac = pool(np.asarray(j))
        if (
            min(float(low), float(state)) < -1e-9
            or not np.isfinite(y).all()
            or not np.isfinite(jac).all()
            or min(y) <= 0
            or max(y) > 1e16
        ):
            raise ArithmeticError("Invalid grouped rate")
        target = self.data.observed
        ratio = y / target
        residual = ratio - 1
        slope = jac / target[:, None]
        counts = self.data.cases
        err = self.data.residuals(y)
        # d sqrt(deviance) / d(relative error) has a removable limit at zero.
        factor = np.sqrt(counts.astype(float))
        valid = (np.abs(residual) > 1e-6) & (err != 0)
        # Avoid cancellation in 1 + residual for nearly empty groups.
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            factor[valid] = (
                counts[valid] * residual[valid] / (ratio[valid] * err[valid])
            )
            derivative = slope * factor[:, None]
        delta = np.diff(target)
        margin = np.sign(delta) * np.diff(y) / target[:-1] + np.minimum(delta, 0) / (
            2 * target[:-1]
        )
        dmargin = np.diff(jac, axis=0) * (np.sign(delta) / target[:-1])[:, None]
        adult = slice(5, 17)
        slack = np.r_[
            limits(self.parent) / 100 - np.abs(residual),
            margin[delta != 0],
            max(0.02, 0.011 * self.parent["adult"]) - np.abs(residual[adult]).mean(),
        ]
        dslack = np.vstack(
            [
                -np.sign(residual)[:, None] * slope,
                dmargin[delta != 0],
                (-np.sign(residual[adult])[:, None] * slope[adult]).mean(axis=0),
            ]
        )
        self.last = z.copy()
        self.cache = (err, derivative, slack, dslack)
        return self.cache

    def objective(self, z):
        err, deriv, _, _ = self.evaluate(z)
        return (err @ err) / 1000, 2 * (err @ deriv) / 1000

    def fit(self, start: dict, guard: bool) -> tuple[dict, bool]:
        """Solve either the count fit or a bounded optimization with group caps."""
        x = np.log([start[n] for n in self.names])
        bounds = np.log(
            [(1e-10, 1e12) if n.endswith("gain") else (0.001, 50.0) for n in self.names]
        )
        if guard:
            opt = minimize(
                self.objective,
                x,
                jac=True,
                method="SLSQP",
                bounds=bounds,
                constraints={
                    "type": "ineq",
                    "fun": lambda z: self.evaluate(z)[2] - 1e-6,
                    "jac": lambda z: self.evaluate(z)[3],
                },
                options={"maxiter": 300, "ftol": 1e-10},
            )
        else:
            opt = least_squares(
                lambda z: self.evaluate(z)[0],
                x,
                jac=lambda z: self.evaluate(z)[1],
                bounds=bounds.T,
                max_nfev=300,
            )
        return dict(zip(self.names, np.exp(opt.x).tolist(), strict=True)), bool(
            opt.success
        )


def starts(parent: dict, edit: Edit, obs: np.ndarray) -> list[dict]:
    """Warm starts at three response scales, using only development rates."""
    rows = []
    for attenuation, rate in [(0.3, 30.0), (0.05, 10.0), (1.0, 48.0)]:
        init = parent.copy()
        if edit.power:
            init["atten"] = attenuation
        if edit.background:
            init.setdefault("floor_gain", 0.5 * min(obs))
        if edit.transient:
            init.update(decay=rate, pulse_gain=obs[0])
        if init not in rows:
            rows.append(init)
    return rows


def search(
    spec: dict, parent_params: dict, data: Bands, stop: int, baseline: dict, edit: Edit
) -> dict:
    """Keep only verified solutions and distinguish structural from fit failures."""
    child = edit.apply(spec)
    model = Risk(child, data, stop, baseline)
    attempts = []
    best = {}
    for init in starts(parent_params, edit, data.observed):
        x = init
        for mode in ("count", "protected"):
            try:
                params, success = model.fit(x, mode == "protected")
                if not success:
                    raise ArithmeticError("Optimizer did not converge")
                pred = replay(child, params, stop)
                scores = features(data, pred["predicted"])
                fails = violations(scores, baseline)
                attempts.append(
                    {"mode": mode, "deviance": scores["deviance"], "fails": fails}
                )
                if mode == "count":
                    x = params
                if mode == "protected" and fails:
                    continue
                candidate = scores | pred | {"params": params, "fails": fails}
                if mode not in best or scores["deviance"] < best[mode]["deviance"]:
                    best[mode] = candidate
            except gr.REJECT as exc:
                attempts.append({"mode": mode, "error": str(exc)[:200]})
    return {
        "spec": child,
        "cost": len(model.names) - len(parent_params),
        "attempts": attempts,
        **best,
    }


def choose(records: dict, baseline: dict) -> str | None:
    """Favor a sufficient parameter-only fix, then simpler admissible changes."""
    if not violations(baseline, baseline) and baseline["maximum"] <= 10:
        return "parent"
    valid = {}
    for k, record in records.items():
        for mode in ("count", "protected"):
            row = record.get(mode)
            if row and not row["fails"]:
                label = f"{k}/{mode}"
                if record["cost"] == 0 and row["maximum"] <= 10:
                    return label
                valid[label] = (record["cost"], row["deviance"])
    if not valid:
        return None
    limit = 1.05 * min(s[1] for s in valid.values())
    return min(
        (k for k, v in valid.items() if v[1] <= limit), key=lambda k: (valid[k], k)
    )
