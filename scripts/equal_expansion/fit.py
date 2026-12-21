"""Training-only fitting for affine scalar parents and additive input terms."""

from __future__ import annotations

from itertools import combinations
from math import isclose

import numpy as np

from autoformalism.research import trajectory_function_fitting as solver
from scripts.curve_families import subset_trial, subsets

from . import menus

MARGIN = 1e-10


def rollout(spec: dict, rows: list[dict], scale: float) -> tuple[float, np.ndarray]:
    """Supply initial observations and inputs only. Score all later observations."""
    (target,) = spec["graph"]["variable_types"]
    model = solver._Rollout(spec["graph"], spec["formula"], [target], 8)
    data = solver._rows(rows, "train")
    masked = [
        row.model_copy(
            update={"targets": {target: (row.targets[target][0],) * len(row.time)}}
        )
        for row in data
    ]
    runs = model.run(
        [model.record(r) for r in masked],
        [spec["formula"]["parameters"][k] for k in model.parameters],
    )
    forecasts = np.array([z[0][0] for z in runs])
    errors = [
        np.mean(((curve[1:] - row.targets[target][1:]) / scale) ** 2)
        for curve, row in zip(forecasts, data, strict=True)
    ]
    value = float(np.mean(errors))
    if not np.isfinite(value):
        raise ArithmeticError("Nonfinite direct rollout")
    return value, forecasts


def winner(losses: dict, allowed: tuple) -> tuple:
    """Find the shortest subset inside the pre-existing 1e-12 loss tolerance."""
    keys = [key for k in range(subsets.LIMIT + 1) for key in combinations(allowed, k)]
    threshold = min(losses[k] for k in keys) + subsets.TIE
    return next(k for k in keys if losses[k] <= threshold)


def choose(training: list[float]) -> int:
    """Choose the first near-minimum. No forecasts or truth are inputs."""
    if not training or not np.isfinite(training).all() or min(training) < 0:
        raise ValueError("Expected finite nonnegative training losses")
    return next(i for i, v in enumerate(training) if v <= min(training) + MARGIN)


def solve(
    box: dict,
    decay: float,
    wide: list[dict],
    extra: list[dict],
    *,
    pooled: bool = True,
) -> dict:
    """Score every permitted subset, reusing all common subsets exactly once.

    The contract is an affine rate with fixed decay and free intercept and
    input gains in declared input order. The direct integration cross-check
    fails on a mismatched design. Nothing identifies the specific experiment.
    """
    case = box["case"]
    target = case["target"]
    names = tuple(case["contract"]["external_inputs"])
    mandatory = list(case["spec"]["formula"]["parameters"])
    fixed = len(mandatory)
    n = len(wide)
    count, leftover = divmod(len(extra), menus.WIDTH)
    terms = wide + extra
    texts = tuple(t["expression"] for t in terms)
    if (
        fixed != 1 + len(names)
        or set(names) != set(box["slots"])
        or leftover
        or count not in menus.BUDGETS
        or len(set(texts)) != len(texts)
    ):
        raise ValueError("Inconsistent graph or search budget")
    a, b = subsets.design(case["rows"], target, names, texts, decay, box["scale"])
    base = tuple(range(n))
    ids = {
        str(i): base + tuple(range(n + i * menus.WIDTH, n + (i + 1) * menus.WIDTH))
        for i in range(count)
    }
    if pooled:
        ids["pooled"] = tuple(range(n + 2 * menus.WIDTH))
    scores = subsets.losses(a, b, fixed, ids)
    expected = menus.charge(n, count)
    if pooled:
        expected += menus.cost(n + 2 * menus.WIDTH) - menus.charge(n, 2)
    if len(scores) != expected:
        raise ValueError("Charged and actual subset counts differ")
    cache = {}

    def best(indices):
        key = winner(scores, indices)
        if key not in cache:
            beta = subsets.coefficients(a, b, fixed, key, scores[key])
            spec = subset_trial._model(case, mandatory, [texts[i] for i in key], beta)
            check, _ = rollout(spec, case["rows"], box["scale"])
            if not isclose(check, scores[key], abs_tol=subsets.TIE, rel_tol=1e-8):
                raise ArithmeticError("Direct training fit disagrees with subset score")
            cache[key] = {
                "training": check,
                "terms": [terms[i] for i in key],
                "model": spec,
            }
        return cache[key]

    trials = [best(ids[str(i)]) for i in range(count)]
    pure = [
        best(tuple(j for j in ids[str(i)] if terms[j]["source"] != "reserve"))
        for i in range(2)
    ]
    result = {
        "common": best(base),
        "blocks": trials,
        "without_reserve": pure,
        "selection": {
            str(m): choose([r["training"] for r in trials[:m]])
            for m in menus.BUDGETS
            if m <= count
        },
        "pure_choice": choose([r["training"] for r in pure]),
        "primary_supports": menus.charge(n, 2),
        "total_supports": len(scores),
        "offered": extra,
    }
    if pooled:
        result["pooled"] = best(ids["pooled"])
        result["pooled_supports"] = menus.cost(n + 2 * menus.WIDTH)
    return result


def selected(record: dict, budget: int = 2) -> dict:
    return record["blocks"][record["selection"][str(budget)]]


def compare(records: dict) -> dict:
    """Extract recommendations including the descriptive, higher-budget choice."""
    if set(records) != set(menus.METHODS):
        raise ValueError("Missing policy")
    common = [v["common"]["training"] for v in records.values()]
    if np.ptp(common) > MARGIN:
        raise ValueError("Inconsistent common fit")
    d = records["deterministic"]
    out = {"wide": d["common"]}
    for name in menus.METHODS:
        trial = records[name]
        out[name] = selected(trial)
        out[name + "_pure"] = trial["without_reserve"][trial["pure_choice"]]
        out[name + "_pooled"] = trial["pooled"]
    options = [out["20b"], out["deterministic"]]
    out["two_full"] = options[choose([o["training"] for o in options])]
    for budget in menus.BUDGETS[1:]:
        if str(budget) in d["selection"]:
            out[f"deterministic_{budget}"] = selected(d, budget)
    return out
