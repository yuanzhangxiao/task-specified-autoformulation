"""Compare training objectives with a common staged model and two rollout grids."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research import trajectory_function_fitting as rollout

COMMON = ("pooled", "bounded", "extrema", "combined")
POINT_SHARE = 0.20
MAX_WEIGHT = 4.0


def multipliers(
    rows: list, names: list[str], scales: np.ndarray, policy: str
) -> np.ndarray:
    """Compute residual weights for event scaling and observed extremum times."""
    if policy not in (*COMMON, "insulin_minimum", "varying_only"):
        raise ValueError("Unknown objective")
    if policy == "insulin_minimum" and "I" not in names:
        raise ValueError("Missing insulin")
    n = sum(len(r.time) for r in rows) / len(rows)
    local = np.array([[np.std(r.targets[k]) for k in names] for r in rows])
    event = np.ones_like(local)
    if policy in ("bounded", "combined", "varying_only"):
        varying = local >= np.maximum(1e-12, scales * 1e-6)
        np.divide(scales, local, where=varying, out=event)
        if policy != "varying_only":
            event = np.clip(event**2, 1 / MAX_WEIGHT, MAX_WEIGHT)
            event = np.sqrt(event / event.mean(axis=0))
    blocks = []
    for row, weight in zip(rows, event, strict=True):
        length = len(row.time)
        block = np.full((len(names), length), n / length)
        for i, name in enumerate(names):
            y = np.asarray(row.targets[name])[1:]
            if policy == "insulin_minimum" and name == "I":
                indices = [np.argmin(y)]
            elif policy in ("combined", "extrema"):
                indices = [np.argmin(y), np.argmax(y)]
            else:
                continue
            if np.ptp(y) < max(1e-12, scales[i] * 1e-6):
                continue
            block[i] *= 1 - POINT_SHARE
            for j in indices:
                block[i, j + 1] += n * POINT_SHARE / len(indices)
        blocks.append(np.sqrt(block) * weight[:, None])
    return np.concatenate(blocks, axis=1)


def replay(spec: dict, rows: list, parameters: dict, scales: dict) -> dict:
    """Check both grids, sampled target bounds and the supplied basin balance."""
    names = sorted(scales)
    model = spec["graph"]
    formula = spec["formula"]
    report = rollout._check_grid(
        model,
        formula,
        rows,
        parameters,
        names,
        np.array([scales[k] for k in names]),
        curves=True,
    )
    if report["status"] != "scored":
        return report
    if any(report["negative_samples"].values()):
        report["status"] = "negative_target"
    if "balance" in spec:
        flow = rollout._Rollout(model, formula, names, 4)
        values = flow.run(
            [flow.record(r) for r in rows], [parameters[k] for k in flow.parameters]
        )
        minimum = float(min(x[flow.states.index("h_up")].min() for _, x in values))
        report["upstream_minimum"] = minimum
        if (
            min(parameters.values()) <= 0
            or minimum < -1e-10
            or report["maximum_storage_gain_above_inflow_m3"] > 1e-8
        ):
            report["status"] = "basin_domain"
    return report


def _search(flow, records, observed, scale, weights, start, x_scale, limits):
    """Save the best feasible point at each call cap on a single optimization path."""
    calls = failures = negatives = 0
    best = None
    saved = {}
    loss = np.inf

    def residual(p):
        nonlocal calls, failures, negatives, loss, best
        if calls == limits[-1]:
            raise TimeoutError
        calls += 1
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                y = np.concatenate([a for a, _ in flow.run(records, p)], axis=1)
                r = ((y - observed) / scale[:, None]) * weights
                value = float(np.mean(r**2))
                if np.min(y) < -1e-10:
                    negatives += 1
                elif value < loss:
                    best = dict(zip(flow.parameters, p.tolist(), strict=True))
                    loss = value
        except ArithmeticError:
            failures += 1
            r = np.full(observed.shape, 1e10)
        if calls in limits:
            saved[calls] = snapshot("budget")
        return r.ravel()

    def snapshot(reason):
        return {
            "calls": calls,
            "stop": reason,
            "invalid": failures,
            "negative": negatives,
            "parameters": best,
            "objective": None if best is None else loss,
        }

    try:
        result = least_squares(residual, start, x_scale=x_scale)
        reason = result.message
    except TimeoutError:
        reason = "budget"
    except (ArithmeticError, np.linalg.LinAlgError) as error:
        reason = f"numerical failure: {error}"
    return {str(cap): saved[cap] if calls > cap else snapshot(reason) for cap in limits}


def fit(
    spec: dict, train: list[dict], objective: str, *, seed: int, limits: tuple[int, ...]
) -> dict:
    """Refit all coefficients. Use the same starts and stop each at the same caps."""
    if not limits or limits[0] <= 0 or tuple(sorted(set(limits))) != limits:
        raise ValueError("Require strictly increasing positive evaluation caps")
    rows = rollout._rows(train, "train")
    names = sorted(rows[0].targets)
    formula = spec["formula"]
    flow = rollout._Rollout(spec["graph"], formula, names, 2)
    records = [flow.record(r) for r in rows]
    observed = rollout._targets(rows, names)
    magnitude = np.maximum(np.max(abs(observed), axis=1), 1e-8)
    scale = np.maximum((observed / magnitude[:, None]).std(axis=1) * magnitude, 1e-8)
    weights = multipliers(rows, names, scale, objective)
    scales = dict(zip(names, scale.tolist(), strict=True))
    guess = np.array([formula["parameters"][k] for k in flow.parameters], dtype=float)
    x_scale = np.maximum(abs(guess), 0.01)
    offset = np.random.default_rng(seed).normal(size=len(guess)) * 0.25 * x_scale
    starts = [
        _search(flow, records, observed, scale, weights, x, x_scale, limits)
        for x in (guess, guess + offset)
    ]
    selected = {}
    eligible = []
    for cap in map(str, limits):
        for i, history in enumerate(starts):
            point = history[cap]
            p = point["parameters"]
            if p is None:
                continue
            check = replay(spec, rows, p, scales)
            point["replay"] = check["status"]
            if check["status"] != "scored":
                continue
            y = np.concatenate(
                [np.array([c["predicted"][n] for n in names]) for c in check["curves"]],
                axis=1,
            )
            loss = float(np.mean((((y - observed) / scale[:, None]) * weights) ** 2))
            point["fine_objective"] = loss
            point["train_nmse"] = check["pooled_nmse"]
            point["grid_gap"] = check["maximum_scaled_grid_difference"]
            eligible.append((loss, int(cap), i))
        # A later coarse-grid improvement can lose on fine replay.
        selected[cap] = None
        if eligible:
            _, retained_cap, start = min(eligible)
            selected[cap] = {"start": start, "cap": str(retained_cap)}
    return {"starts": starts, "selected": selected, "scales": scales}
