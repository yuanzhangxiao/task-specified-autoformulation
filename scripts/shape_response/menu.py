"""Generate a small documented menu before fitting any revision."""

from __future__ import annotations

import numpy as np

from . import cascade, coupling, profile, transfer, waves


def _seed(problem, rows):
    """Use observed rates, levels and recovery timescales instead of prescribed lags."""
    t = (problem.t - problem.t[0]) / problem.d["duration"]
    lags = []
    for row, delta in zip(rows, problem.rhs, strict=True):
        event = problem.d["events"].get(row["trajectory_id"])
        if event is None:
            continue
        i = event["onset"]
        for y in delta[i:].T:
            peak = int(np.argmax(abs(y)))
            if peak < 2 or abs(y[peak]) < 0.05:
                continue
            up = int(np.argmax(np.abs(np.diff(y[: peak + 1])))) + 1
            tail = np.flatnonzero(abs(y[peak:]) < 0.5 * abs(y[peak]))
            late = peak + int(tail[0]) if len(tail) else len(y) - 1
            lags.append((t[i + up] - t[i], t[i + peak] - t[i], t[i + late] - t[i]))
    a, b, c = np.median(lags, axis=0) if lags else [1.0 / 8, 1.0 / 4, 1.0 / 2]
    return [
        [1.0 / a, 4.0, 0.0],
        [1.0 / b, 4.0, 0.25],
        [1.0 / c, 2.0, 0.25],
        [2.0 / (a + b), 4.0, 0.25],
    ]


def plans(m, rows, problem):
    """Profile two independent pulse expansions and both orders of a pair."""
    seed = _seed(problem, rows)
    menu = {f"parallel-{i}": {"start": seed[:i], "kind": "parallel"} for i in (2, 4)}
    if len(m["targets"]) != 2:
        return {"screen": [], "trials": menu}
    table = coupling.nominations(m, rows, problem)

    def add(tag, row, mode=False, extra=0.0, mid=False, speed=None):
        menu[tag] = {
            "kind": "coupled",
            "candidate": row,
            "options": {
                "adapt": mode,
                "intermediate": mid,
                "speed": speed,
                "extra": extra,
            },
        }

    # A matched fit with product terms removed, plus the opposite direction.
    for i in range(2):
        for structure in ("linear", "interactions"):
            nomination = next(
                q
                for q in table
                if q["graph"]["first"] == i
                and q["graph"]["interact"] == (structure == "interactions")
            )
            add(f"order-{i}-{structure}", nomination)
    # Spend the remaining budget on the two best conditional fits with
    # distinct numbers of serial storage steps. Keep every comparison.
    seen = set()
    for q in table:
        g = q["graph"]
        pair = (g["depth"], g["slow"])
        if not g["interact"] or pair in seen:
            continue
        seen.add(pair)
        rank = len(seen)
        tag = f"rank-{rank}-"
        add(tag + "simple", q, False, 1.0)
        add(tag + "rates", q, True)
        add(tag + "route", q, "routing")
        add(tag + "feedback", q, "feedback")
        add(tag + "turns", q, "feedback", 1.0)
        extended = g["slow"] > 1
        if extended:
            add(tag + "split", q, "feedback", 1.0, True)
        for sp in ("stored", "level"):
            add(tag + sp + "-level", q, "feedback", 0.0, extended, sp)
            add(tag + sp + "-turns", q, "feedback", 1.0, extended, sp)
        if rank == 2:
            break
    return {"screen": table, "trials": menu}


def fit(job, problem, rows):
    if job["kind"] == "parallel":
        n = len(job["start"])
        family = profile.Family(n, True, True)
        model = problem.fit(family, job["start"], budget=60)
        return {
            "kind": "parallel",
            "fit": model,
            "complexity": [1 + 2 * n, len(model["coefficients"]) + 3 * n],
        }
    model = cascade.fit(job["candidate"], problem, rows, budget=60, **job["options"])
    g = model["graph"]
    return {
        "kind": "coupled",
        "fit": model,
        "complexity": [cascade.count(g), len(model["coefficients"])],
    }


def stability(model):
    if model["kind"] == "parallel":
        return True
    fitted = model["fit"]
    p = fitted["coefficients"]
    a = np.array(fitted["graph"]["matrix"])
    a[1, 1] = -p["response_rate"]
    return (
        np.linalg.eigvals(a).real.max() < -1.0e-9
        and p["early"] + p["late"] > 1.0e-5
        and p["level"] + p["rise"] > 1.0e-5
    )


def response(m, driver, model, requests, neutral, *, factor=4):
    fit = model["fit"]
    if model["kind"] == "coupled":
        g = fit["graph"]
        p = cascade.vector(g, fit["coefficients"])
        return cascade.predict(
            g, p, driver, requests, neutral, m["targets"], factor=factor
        )
    if model["kind"] != "parallel":
        raise ValueError("Unknown transfer model")
    result = []
    for e, base in zip(requests, neutral, strict=True):
        t, v = waves.refine(np.asarray(e["time"]), waves.stimuli(driver, [e]), factor)
        pools = waves.Exposure((t - t[0]) / driver["duration"], v)
        phi = pools.matrix(fit["terms"], fit["gain"])[0]
        weights = np.array(fit["coefficients"]).reshape(len(m["targets"]), -1)
        r = (phi @ weights.T) * np.array([fit["scales"][k] for k in m["targets"]])
        delta = transfer.propagate(m, t, r)[::factor]
        result.append(
            {k: (base[k] + delta[:, j]).tolist() for j, k in enumerate(m["targets"])}
        )
    return result
