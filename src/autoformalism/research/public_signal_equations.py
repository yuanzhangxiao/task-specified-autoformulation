"""Discover sparse scalar equations from named signals, their units and fit events.

Every supplied signal is eligible for a level term and, in the extended grammar,
a coordinate shift. A shift by g*x expresses y=z+g*x, with an explicit ODE for
z. It can be fitted using increments without differentiating observations.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import lfilter


@dataclass(frozen=True)
class Term:
    kind: str
    channels: tuple[str, ...]


@dataclass
class Event:
    time: np.ndarray
    signals: np.ndarray
    target: np.ndarray


def _series(value, shape):
    arr = np.asarray(value, dtype=float)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError("expected a finite series on the observation grid")
    return arr


def _time(value):
    t = np.asarray(value, dtype=float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("time must be finite and strictly increasing")
    return t


def _signals(supplied, names, t):
    if not names:
        return np.empty((len(t), 0))
    return np.column_stack([_series(supplied[n], t.shape) for n in names])


def _events(rows, target, names):
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)) or not all(s.startswith("train_") for s in ids):
        raise ValueError("expected unique train_ event identifiers")
    events = []
    for row in sorted(rows, key=lambda r: r["id"]):
        if set(row["supplied"]) != set(names) or target in row["supplied"]:
            raise ValueError("the supplied inventory must be fixed and exclude target")
        t = _time(row["time"])
        y = _series(row["targets"][target], t.shape)
        x = _signals(row["supplied"], names, t)
        events.append(Event(t, x, y))
    return events


def _grammar(target, names, units, allow_increments):
    channels = sorted([target, *names])
    terms = [Term("constant", ())]
    terms.extend(Term("level", (n,)) for n in channels)
    for a, b in combinations(channels, 2):
        if units[a] and units[a] == units[b]:
            terms.append(Term("contrast", (a, b)))
    if allow_increments:
        terms.extend(Term("increment", (n,)) for n in names)
    return terms


def _design(events, target, names, terms):
    blocks, changes = [], []
    for event in events:
        h = np.diff(event.time)
        values = dict(zip(names, event.signals.T, strict=True))
        values[target] = event.target
        columns = []
        for term in terms:
            if term.kind == "constant":
                col = h
            elif term.kind == "increment":
                col = np.diff(values[term.channels[0]])
            else:
                signal = values[term.channels[0]]
                if term.kind == "contrast":
                    signal = signal - values[term.channels[1]]
                col = h * ((signal[:-1] + signal[1:]) / 2)
            columns.append(col)
        blocks.append(np.column_stack(columns))
        changes.append(np.diff(event.target))
    return np.vstack(blocks), np.concatenate(changes)


def _alias_key(terms):
    """Incidence vectors span the same space for every tree of one component."""
    components = []
    for term in terms:
        if term.kind in {"level", "contrast"}:
            # The distinguished empty name is the common origin for level terms.
            group = set(term.channels) | ({""} if term.kind == "level" else set())
            keep = []
            for previous in components:
                if group & previous:
                    group.update(previous)
                else:
                    keep.append(previous)
            components = [*keep, group]
    return (
        tuple(sorted(tuple(sorted(g)) for g in components)),
        tuple(t for t in terms if t.kind in {"constant", "increment"}),
    )


def _shortlist(
    design, response, terms, max_terms, finalists, *, required_sources=frozenset()
):
    """Rank independent supports containing each required source in a rate term."""
    norms = np.linalg.norm(design, axis=0)
    keep = set(np.flatnonzero(norms > 0))
    scales = np.where(norms > 0, norms, 1.0)
    normalized = design / scales
    gram = normalized.T @ normalized
    rhs = normalized.T @ response
    counts = Counter()
    unique = {}
    # Compare residual directly for shortlisted fits below. Here the subtracted
    # projection norm is sufficient for inexpensive ordering by least squares.
    for size in range(1, min(max_terms, len(terms)) + 1):
        for indices in combinations(range(len(terms)), size):
            counts["enumerated"] += 1
            if not all(i in keep for i in indices):
                counts["rank_deficient"] += 1
                continue
            sub = [terms[i] for i in indices]
            if required_sources and not required_sources.issubset(
                s for t in sub if t.kind in {"level", "contrast"} for s in t.channels
            ):
                counts["missing_required_source"] += 1
                continue
            key = _alias_key(sub)
            dimension = sum(len(group) - 1 for group in key[0]) + len(key[1])
            if dimension < size:
                counts["rank_deficient"] += 1
                continue
            preference = (sum(t.kind == "level" for t in sub), indices)
            if key in unique:
                previous = unique[key]
                previous["equivalent_supports"] += 1
                if preference < previous["preference"]:
                    previous.update(indices=indices, preference=preference)
                continue
            matrix = gram[np.ix_(indices, indices)]
            eig = np.linalg.eigvalsh(matrix)
            if eig[0] <= 1e-12 * eig[-1]:
                counts["rank_deficient"] += 1
                continue
            projection_rhs = rhs[list(indices)]
            projected = np.linalg.solve(matrix, projection_rhs)
            unique[key] = {
                "projection": float(projected @ projection_rhs),
                "indices": indices,
                "equivalent_supports": 1,
                "preference": preference,
            }
    ranked = sorted(unique.values(), key=lambda r: -r["projection"])
    # Additional shortlist space reduces sensitivity to normal-equation
    # roundoff before a direct rectangular least-squares refit.
    shortlist = []
    for record in ranked[: max(3 * finalists, 24)]:
        ix = list(record["indices"])
        a = normalized[:, ix]
        coef, _, _, singular = np.linalg.lstsq(a, response, rcond=1e-12)
        residual = response - a @ coef
        shortlist.append(
            {
                "terms": [terms[i] for i in ix],
                "coefficients": coef / scales[ix],
                "equivalent_supports": record["equivalent_supports"],
                "weak_rmse": float(np.sqrt(np.mean(residual**2))),
                "normalized_condition": float(singular[0] / singular[-1]),
            }
        )
    shortlist.sort(key=lambda r: (r["weak_rmse"], len(r["terms"])))
    counts["unique_full_rank_spaces"] = len(unique)
    counts["equivalent_full_rank_supports"] = sum(
        r["equivalent_supports"] - 1 for r in unique.values()
    )
    return shortlist[:finalists], counts


def _compile(terms, target, names):
    # Rows represent intercept, target level, supplied levels, supplied increments.
    n = len(names)
    matrix = np.zeros((2 + 2 * n, len(terms)))
    levels = {v: i + 2 for i, v in enumerate(names)}
    levels[target] = 1
    for j, term in enumerate(terms):
        if term.kind == "constant":
            matrix[0, j] = 1
        elif term.kind == "increment":
            matrix[levels[term.channels[0]] + n, j] = 1
        else:
            matrix[levels[term.channels[0]], j] = 1
            if term.kind == "contrast":
                matrix[levels[term.channels[1]], j] = -1
    return matrix


def _rollout(t, x, initial, coefs):
    """Exact piecewise-linear forcing for z=y-g*x with measured y(0)."""
    n = x.shape[1]
    intercept, feedback = coefs[:2]
    level, shift = coefs[2 : n + 2], coefs[n + 2 :]
    displacement = (x - x[0]) @ shift
    forcing = intercept + feedback * (initial + displacement) + x @ level
    dt = np.diff(t)
    arg = dt * feedback
    with np.errstate(over="raise", invalid="raise"):
        small = abs(arg) < 1e-4
        p1 = np.empty_like(arg)
        p2 = np.empty_like(arg)
        a = arg[small]
        p1[small] = 1 + a / 2 + a**2 / 6 + a**3 / 24
        p2[small] = 0.5 + a / 6 + a**2 / 24 + a**3 / 120
        a = arg[~small]
        p1[~small] = np.expm1(a) / a
        p2[~small] = (p1[~small] - 1) / a
        forcing_step = dt * (p1 * forcing[:-1] + p2 * np.diff(forcing))
        if np.max(abs(dt - dt[0])) <= 1e-12 * dt[0]:
            state = lfilter([1.0], [1.0, -np.exp(arg[0])], forcing_step)
        else:
            state = np.empty_like(dt)
            previous = 0.0
            for i, (decay, fx) in enumerate(
                zip(np.exp(arg), forcing_step, strict=True)
            ):
                previous = state[i] = decay * previous + fx
        result = initial + displacement + np.r_[0.0, state]
    if not np.isfinite(result).all():
        raise FloatingPointError("nonfinite rollout")
    return result


def forecast(model, time, initial, supplied):
    """Predict from the first measured value and the public supplied signals."""
    if not np.isfinite(initial) or model["target"] in supplied:
        raise ValueError("forecast expects a finite initial and exogenous signals")
    t = _time(time)
    names = sorted(supplied)
    x = _signals(supplied, names, t)
    terms = [Term(r["kind"], tuple(r["channels"])) for r in model["terms"]]
    matrix = _compile(terms, model["target"], names)
    coefficients = [r["coefficient"] for r in model["terms"]]
    return _rollout(t, x, initial, matrix @ coefficients)


def _fit(record, target, names, events, max_nfev):
    terms = record["terms"]
    matrix = _compile(terms, target, names)
    scales = np.array([np.std(e.target) for e in events])
    pooled = np.std(np.concatenate([e.target for e in events]))
    floor = max(pooled * 1e-6, 1e-12)
    weights = [
        1 / (max(s, floor) * np.sqrt(len(e.time)))
        for s, e in zip(scales, events, strict=True)
    ]
    length = sum(len(e.time) for e in events)

    def residual(coef):
        canonical = matrix @ coef
        try:
            return np.concatenate(
                [
                    (_rollout(e.time, e.signals, e.target[0], canonical) - e.target) * w
                    for e, w in zip(events, weights, strict=True)
                ]
            ).clip(-1e40, 1e40)
        except FloatingPointError:
            return np.full(length, 1e40)

    start = record["coefficients"]
    start_errors = residual(start)
    score = float(start_errors @ start_errors / len(events))
    fitted = start
    calls = 0
    if max_nfev > 0:
        result = least_squares(residual, start, x_scale="jac", max_nfev=max_nfev)
        calls = int(result.nfev)
        fit_score = float(result.fun @ result.fun / len(events))
        if fit_score < score:
            score, fitted = fit_score, result.x
    fitted_terms = [
        {"kind": t.kind, "channels": list(t.channels), "coefficient": float(c)}
        for t, c in zip(terms, fitted, strict=True)
    ]
    return {
        "id": "+".join(t.kind + "(" + ",".join(t.channels) + ")" for t in terms),
        "target": target,
        "terms": fitted_terms,
        "weak_rmse": record["weak_rmse"],
        "weak_normalized_condition": record["normalized_condition"],
        "equivalent_supports": record["equivalent_supports"],
        "train_nmse": score,
        "optimizer_nfev": calls,
    }


def search(
    rows, target, units, *, allow_increments, max_terms=4, finalists=6, max_nfev=30
):
    """Generate and fit a finite grammar on training events, with no saved model."""
    if not rows or max_terms < 1 or finalists < 1 or max_nfev < 0:
        raise ValueError("invalid training data or budget")
    names = sorted(rows[0]["supplied"])
    if not target or "" in names or target in names:
        raise ValueError("expected distinct named supplied channels and target")
    events = _events(rows, target, names)
    terms = _grammar(target, names, units, allow_increments)
    design, response = _design(events, target, names, terms)
    shortlist, counts = _shortlist(design, response, terms, max_terms, finalists)
    models = [_fit(r, target, names, events, max_nfev) for r in shortlist]
    models.sort(key=lambda m: (m["train_nmse"], len(m["terms"]), m["id"]))
    return {
        "models": models,
        "diagnostics": {
            **dict(counts),
            "terms_available": len(terms),
            "intervals": len(response),
            "finalists_refitted": len(models),
            "max_nfev_per_finalist": max_nfev,
        },
    }


def refit(model, rows, *, max_nfev=30):
    """Re-estimate a fixed support on training events with the same solver."""
    if not rows or max_nfev < 0:
        raise ValueError("invalid training data or budget")
    target = model["target"]
    names = sorted(rows[0]["supplied"])
    events = _events(rows, target, names)
    terms = [Term(t["kind"], tuple(t["channels"])) for t in model["terms"]]
    design, response = _design(events, target, names, terms)
    scale = np.linalg.norm(design, axis=0)
    scale[scale == 0] = 1
    values, _, rank, singular = np.linalg.lstsq(design / scale, response, rcond=1e-12)
    if rank < len(terms):
        raise ValueError("fixed support is rank deficient on these training events")
    values /= scale
    record = {
        "terms": terms,
        "coefficients": values,
        "equivalent_supports": model["equivalent_supports"],
        "weak_rmse": float(np.sqrt(np.mean((design @ values - response) ** 2))),
        "normalized_condition": float(singular[0] / singular[-1]),
    }
    return _fit(record, target, names, events, max_nfev)
