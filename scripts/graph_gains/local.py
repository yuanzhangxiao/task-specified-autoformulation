"""Use informative matched differences on fitting events for local graph revision."""

from __future__ import annotations

from statistics import fmean

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research.integrated_forecast import inputs
from scripts.closed_response import dynamics
from scripts.cross_response import measure
from scripts.graph_speed import diagnostics
from scripts.graph_speed.solver import Solver
from scripts.shape_response import criteria

from . import constraints
from .flow import InputGraph

BUDGET = 60


def same_background(a: dict, b: dict, driver: str) -> bool:
    """Require exact matched forcing and preparation except the named input."""

    def split(r):
        e = inputs(r)
        u = e["inputs"]
        return e | {"inputs": {k: v for k, v in u.items() if k != driver}}, u[driver]

    first, x = split(a)
    second, y = split(b)
    return first == second and x[0] == y[0] and x != y


def contrasts(rows: list[dict], stage: dict, model: dict) -> dict:
    """Index by public channel key, with no event or coordinate preferences."""
    g = model["graph"]
    linked = {
        s["name"] for s, port in zip(g["external"], g["ports"], strict=True) if port
    }
    data = {r["trajectory_id"]: r for r in rows}
    result = {}
    for change in stage["changes"]:
        key = measure.key(change)
        driver, i, j, _ = key
        if (
            driver in linked
            and change["informative"]
            and same_background(data[i], data[j], driver)
        ):
            result.setdefault(driver, []).append(key)
    return {d: sorted(keys) for d, keys in sorted(result.items())}


def responses(stage: dict, keys: list) -> dict:
    by_key = {measure.key(v): v for v in stage["changes"]}
    details = []
    for k in keys:
        item = by_key[tuple(k)]
        details.append(
            {
                "key": list(k),
                "relative_rmse": item["relative_rmse"],
                "extreme_error": item["shape"]["peak_error"],
                "time": item["shape"]["actual_time"],
                "observed": item["observed"],
                "predicted": item["predicted"],
                "resolved": item["resolved"],
                "predicted_time": item["shape"]["fitted_time"],
            }
        )
    return {
        "contrasts": details,
        "loss": fmean(
            d["relative_rmse"] ** 2 + d["extreme_error"] ** 2 for d in details
        ),
    }


class Difference:
    """Exact first derivatives of one residual per knot plus one per extremum."""

    def __init__(
        self, g: InputGraph, rows: list[dict], stage: dict, keys: list, *, protect=False
    ):
        calls = {measure.key(q): q for q in stage["changes"]}
        data = {r["trajectory_id"]: r for r in rows}
        ids = sorted({j for _, u, v, _ in keys for j in (u, v)})
        self.levels = []
        if protect:
            ref = g.g["external"][g.index]
            for i, r in sorted(data.items()):
                if not invariant(r, ref):
                    if i not in ids:
                        ids.append(i)
                    truth = np.stack([r["targets"][k][1:] for k in g.labels], axis=1)
                    self.levels.append((ids.index(i), (truth - g.center) / g.scale))
            if not self.levels:
                raise ValueError("No varied input")
        designs = [inputs(data[i]) for i in ids]
        self.step = Solver(g, designs, [], factor=4)
        self.blocks = []
        widths = []
        for key in keys:
            name, i, j, t = key
            k = g.labels.index(t)
            a, b = data[i], data[j]
            start = calls[tuple(key)]["start"]
            if (
                not same_background(a, b, name)
                or start < 1
                or g.g["external"][g.index]["name"] != name
            ):
                raise ValueError("Invalid matched contrast")
            dt = np.asarray(a["time"]) / g.g["driver"]["duration"]
            delta = abs(np.subtract(a["inputs"][name], b["inputs"][name]))
            y = np.subtract(a["targets"][t], b["targets"][t])[start:]
            if not y.size or not np.max(abs(y)) > 0 or not max(delta) > 0:
                raise ValueError("No informative difference")
            widths.append(np.trapezoid(delta, dt) / max(delta))
            self.blocks.append(
                (
                    ids.index(i),
                    ids.index(j),
                    start - 1,
                    k,
                    g.scale[k],
                    y,
                    int(np.argmax(abs(y))),
                )
            )
        self.initial = g.position.copy()
        if g.lag:
            self.initial[-1] = np.clip(
                -np.log(np.median(widths)), g.bounds[0][-1], g.bounds[1][-1]
            )
        self.last = None
        self.calls = 0

    def residuals(self, curves):
        for i, j, start, k, scale, obs, peak in self.blocks:
            delta = (curves[i][start:, k] - curves[j][start:, k]) * scale
            delta[:, 0] -= obs
            yield delta / np.linalg.norm(obs)
            yield delta[[peak]] / abs(obs[peak])

    def matrix(self, point):
        if self.last is None or not np.array_equal(point, self.last[0]):
            parts = list(self.residuals(self.step(point)))
            self.last = (point.copy(), np.vstack(parts) / np.sqrt(len(self.blocks)))
            self.calls += 1
        return self.last[1]

    def solve(self):
        if self.levels:
            return constraints.solve(self, BUDGET)
        g = self.step.g
        fit = least_squares(
            lambda x: self.matrix(x)[:, 0].copy(),
            self.initial,
            jac=lambda x: self.matrix(x)[:, 1:].copy(),
            bounds=g.bounds,
            max_nfev=BUDGET,
            x_scale="jac",
        )
        return fit.x, {
            "evaluations": self.calls,
            "objective": float(fit.fun @ fit.fun),
            "status": int(fit.status),
            "initial": self.initial.tolist(),
        }


def compare(prior: dict, trial: dict, keys: list, passed: bool) -> dict:
    """Only choose revisions that meet every previous individual success."""
    baseline = responses(prior, keys)
    revised = responses(trial, keys)
    guard = diagnostics.compare(prior, trial, passed)
    reasons = list(guard["reasons"])
    setbacks = []
    for a, b in zip(baseline["contrasts"], revised["contrasts"], strict=True):
        for k in ("relative_rmse", "extreme_error"):
            if b[k] > a[k] + 1e-9:
                setbacks.append([k, *a["key"]])
    if setbacks:
        reasons.append("contrast_worse")
    if revised["loss"] >= baseline["loss"]:
        reasons.append("objective")
    return {
        "earlier": baseline,
        "revised": revised,
        "guard": guard,
        "setbacks": setbacks,
        "accepted": not reasons,
        "reasons": reasons,
    }


def invariant(design: dict, signal: dict) -> bool:
    """All knots at the reference imply a zero forcing for the entire event."""
    values = design["inputs"][signal["name"]]
    return len(values) > 0 and all(v == signal["origin"] for v in values)


def preserve(graph: InputGraph, designs: list[dict], curves: list[dict]) -> list[dict]:
    """Avoid numerical drift between two realizations of the same flow."""
    signal = graph.g["external"][graph.index]
    same = [i for i, d in enumerate(designs) if invariant(d, signal)]
    if same:
        reference = dynamics.simulate(graph.model, [designs[i] for i in same])
        for i, c in zip(same, reference, strict=True):
            curves[i] = c
    return curves


def evaluate(graph: InputGraph, point, rows: list[dict], contract: dict):
    check = graph.check(contract, point)
    curves, mesh = diagnostics.refine(
        graph, [inputs(r) for r in rows], point, [], contract["scales"]
    )
    curves = preserve(graph, [inputs(r) for r in rows], curves)
    stage = criteria.stage(
        rows, curves, contract["scales"], contract["driver"], contract["domains"]
    )
    return stage, {"graph": check, "mesh": mesh, "metrics": criteria.report(stage)}


def attempt(original, rows, contract, prior, driver, keys, lag, protect=False):
    graph = InputGraph(original, driver, lag)
    try:
        objective = Difference(graph, rows, prior, keys, protect=protect)
        point, optimizer = objective.solve()
        trial, report = evaluate(graph, point, rows, contract)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"failure": str(exc)}
    review = compare(prior, trial, keys, report["graph"]["passed"])
    # Comparing two integrations of the original system can give a spurious
    # improvement at machine precision, even when estimation did not move.
    if np.array_equal(point, objective.initial):
        review["reasons"].append("unchanged")
        review["accepted"] = False
    return {
        "driver": driver,
        "lag": lag,
        "point": point.tolist(),
        "model": graph.description(point),
        "solver": optimizer,
        "evidence": report,
        "review": review,
    }


def choose(attempts: dict) -> str | None:
    accepted = [
        (
            t["review"]["revised"]["loss"] / t["review"]["earlier"]["loss"],
            t["lag"],
            label,
        )
        for label, t in attempts.items()
        if t.get("review", {}).get("accepted")
    ]
    return min(accepted)[-1] if accepted else None
