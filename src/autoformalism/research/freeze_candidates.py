"""Bounded public affine ODE construction, joint rollout fitting and memory revision.

Training target histories enter interval regression. A forecast takes only their
initial vector and integrates every modeled state with the same shared parameters.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from functools import lru_cache

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

from autoformalism.research import public_signal_equations as scalar


def _inventory(rows):
    if not rows:
        raise ValueError("Expected nonempty training events")
    names = sorted(rows[0]["supplied"])
    targets = sorted(rows[0]["targets"])
    ids = [r["id"] for r in rows]
    if (
        not targets
        or set(names) & set(targets)
        or len(set(ids)) != len(ids)
        or any(not k.startswith("train_") for k in ids)
    ):
        raise ValueError("Expected distinct public channels and unique training events")
    for row in rows:
        if sorted(row["supplied"]) != names or sorted(row["targets"]) != targets:
            raise ValueError("Public event channel inventory differs")
        time = scalar._time(row["time"])
        for v in (row["targets"] | row["supplied"]).values():
            scalar._series(v, time.shape)
    return targets, names


def _term(item):
    return scalar.Term(item["kind"], tuple(item["channels"]))


def _item(term):
    return {"kind": term.kind, "channels": list(term.channels)}


def _id(model):
    identity = {
        "equations": {
            t: [_item(_term(p)) for p in eq] for t, eq in model["terms"].items()
        },
        "memory": model["memory"],
    }
    blob = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "eq-" + hashlib.sha256(blob.encode()).hexdigest()[:18]


def _training_design(rows, target, terms, memory=None):
    """Construct weak interval observations; target derivatives are never estimated."""
    blocks, changes = [], []
    for row in rows:
        t = np.asarray(row["time"])
        h = np.diff(t)
        values = row["supplied"] | row["targets"]
        if memory:
            x = np.asarray(values[memory["driver"]], dtype=float) - memory["center"]
            rate = 1 / memory["tau"]
            z = scalar._rollout(t, x[:, None], 0.0, np.array([0.0, -rate, rate, 0.0]))
            values = values | {memory["name"]: z}
        cols = []
        for term in terms:
            if term.kind == "constant":
                col = h
            elif term.kind == "increment":
                col = np.diff(values[term.channels[0]])
            elif term.kind in {"square", "product"}:
                a = np.asarray(row["supplied"][term.channels[0]], dtype=float)
                b = np.asarray(row["supplied"][term.channels[-1]], dtype=float)
                # Exact integral of the product of two piecewise-linear inputs.
                col = h * (
                    (a[:-1] * b[:-1] + a[1:] * b[1:]) / 2 - np.diff(a) * np.diff(b) / 6
                )
            else:
                v = np.asarray(values[term.channels[0]], dtype=float)
                if term.kind == "contrast":
                    v = v - values[term.channels[1]]
                col = h * (v[1:] + v[:-1]) / 2
            cols.append(col)
        blocks.append(np.column_stack(cols))
        changes.append(np.diff(values[target]))
    return np.vstack(blocks), np.concatenate(changes)


def nominate(rows, units, *, max_terms=4, finalists=2, allow_increments=False):
    """Return the k best joint supports in the fixed interval-regression library."""
    targets, names = _inventory(rows)
    if max_terms < 1 or finalists < 1:
        raise ValueError("Expected a positive construction budget")
    options = [(0.0, {})]
    for target in targets:
        channels = sorted(set(names + targets) - {target})
        terms = scalar._grammar(target, channels, units, allow_increments=False)
        if allow_increments:
            terms += [scalar.Term("increment", (u,)) for u in names]
        design, delta = _training_design(rows, target, terms)
        shortlist, _ = scalar._shortlist(design, delta, terms, max_terms, finalists)
        scale = max(float(np.sqrt(np.mean(delta**2))), 1e-12)
        extended = [
            (
                loss + (entry["weak_rmse"] / scale) ** 2,
                eq | {target: [_item(term) for term in entry["terms"]]},
            )
            for loss, eq in options
            for entry in shortlist
        ]
        options = sorted(extended, key=lambda pair: pair[0])[:finalists]
    result = []
    for score, equations in options:
        candidate = {
            "targets": targets,
            "supplied": names,
            "terms": equations,
            "memory": None,
            "interval_score": score,
            "fitted": False,
        }
        result.append(candidate | {"id": _id(candidate)})
    return result


def _least_squares(design, response):
    norms = np.linalg.norm(design, axis=0)
    if np.any(norms == 0):
        raise ValueError("Zero fitting column")
    coef, _, rank, _ = np.linalg.lstsq(design / norms, response, rcond=1e-12)
    if rank < design.shape[1]:
        raise ValueError("Rank-deficient fitting support")
    return coef / norms


def nominate_memory(
    parent, rows, units, *, target=None, required_link=None, max_terms=4, finalists=2
):
    """Rank delayed drivers by interval fit and optionally reserve one required link."""
    targets, names = _inventory(rows)
    if parent["targets"] != targets or parent["supplied"] != names or parent["memory"]:
        raise ValueError("Memory revision expects a matching, memory-free model")
    if any(n not in units for n in targets + names) or max_terms < 1 or finalists < 1:
        raise ValueError("Invalid public units or revision budget")
    if target is None:
        scores = {y: [] for y in targets}
        scales = _scales(rows, targets)
        for row in rows:
            predictions = forecast(parent, row["time"], _initial(row), row["supplied"])
            for j, y in enumerate(targets):
                scores[y].append(
                    np.mean(((predictions[y] - row["targets"][y]) / scales[j]) ** 2)
                )
        target = max(targets, key=lambda y: np.mean(scores[y]))
    if target not in targets:
        raise ValueError("Unknown receiver of memory revision")
    links = [(s, target) for s in sorted(names + targets)]
    if required_link is not None:
        source, receiver = required_link
        if source not in names + targets or receiver not in targets:
            raise ValueError("Requested delayed dependency has an unknown endpoint")
        required_link = (source, receiver)
        if required_link not in links:
            links.append(required_link)
    state = "z"
    while state in names + targets:
        state += "_"
    tau = float(np.median([r["time"][-1] - r["time"][0] for r in rows])) / 10
    choices = []
    for driver, receiver in links:
        center = float(
            np.median([(r["supplied"] | r["targets"])[driver][0] for r in rows])
        )
        memory = {
            "name": state,
            "driver": driver,
            "receiver": receiver,
            "tau": tau,
            "center": center,
        }
        terms = [_term(p) for p in parent["terms"][receiver]] + [
            scalar.Term("level", (state,))
        ]
        design, delta = _training_design(rows, receiver, terms, memory)
        try:
            coef = _least_squares(design, delta)
        except ValueError:
            continue
        loss = float(
            np.mean((design @ coef - delta) ** 2) / max(np.mean(delta**2), 1e-24)
        )
        eq = {y: [_item(_term(p)) for p in parent["terms"][y]] for y in targets}
        eq[receiver].append(_item(terms[-1]))
        cand = {
            "targets": targets,
            "supplied": names,
            "terms": eq,
            "memory": memory,
            "interval_score": loss,
            "fitted": False,
        }
        choices.append(((driver, receiver) != required_link, loss, driver, cand))
    choices.sort(key=lambda item: item[:3])
    return [c | {"id": _id(c)} for _, _, _, c in choices[:finalists]]


def _initial(row):
    return {k: v[0] for k, v in row["targets"].items()}


def _scales(rows, targets):
    return np.array(
        [
            max(np.std(np.concatenate([r["targets"][y] for r in rows])), 1e-8)
            for y in targets
        ]
    )


def _matrices(model, coefs):
    """Realize x=y-Hu and the optional filtered source as a standard affine ODE."""
    ys, us, memory = model["targets"], model["supplied"], model["memory"]
    states = ys + ([memory["name"]] if memory else [])
    n, m = len(states), len(us)
    a, b, shift = np.zeros((n, n)), np.zeros((n, 1 + m)), np.zeros((n, m))
    products = []
    i = 0
    for j, y in enumerate(ys):
        for term in model["terms"][y]:
            k, args = term["kind"], term["channels"]
            c = coefs[i]
            i += 1
            if k == "constant":
                b[j, 0] += c
            elif k in {"square", "product"}:
                products.append((j, us.index(args[0]), us.index(args[-1]), c))
            elif k == "increment":
                shift[j, us.index(args[0])] += c
            else:
                for s, v in zip(args, [c, -c][: len(args)], strict=True):
                    if s in states:
                        a[j, states.index(s)] += v
                    else:
                        b[j, 1 + us.index(s)] += v
    if memory:
        driver, rate = memory["driver"], 1 / memory["tau"]
        a[-1, -1] = -rate
        b[-1, 0] = -memory["center"] * rate
        if driver in ys:
            a[-1, ys.index(driver)] = rate
        else:
            b[-1, 1 + us.index(driver)] = rate
    b[:, 1:] += a @ shift
    return (a, b, shift, products) if products else (a, b, shift)


@lru_cache(maxsize=256)
def _transition(n, values, duration):
    """Exact propagation for linearly interpolated forcing, including repeated poles."""
    block = np.zeros((3 * n, 3 * n))
    block[:n, :n] = np.asarray(values).reshape(n, n)
    block[:n, n : 2 * n] = np.eye(n)
    block[n : 2 * n, 2 * n :] = np.eye(n)
    transition = expm(block * duration)[:n]
    if not np.isfinite(transition).all():
        raise FloatingPointError("Unbounded matrix exponential")
    return (
        transition[:, :n],
        transition[:, n : 2 * n],
        transition[:, 2 * n :] / duration,
    )


@lru_cache(maxsize=256)
def _quadratic_response(n, values, duration):
    """Exact contribution of r(r-1) across an interval, where r runs from 0 to 1."""
    block = np.zeros((4 * n, 4 * n))
    block[:n, :n] = np.asarray(values).reshape(n, n)
    for i in range(3):
        block[i * n : (i + 1) * n, (i + 1) * n : (i + 2) * n] = np.eye(n)
    trans = expm(block * duration)[:n]
    return 2 * trans[:, 3 * n :] / duration**2 - trans[:, 2 * n : 3 * n] / duration


def _simulate(matrices, t, u, initial):
    a, b, shift = matrices[:3]
    h = np.diff(t)
    if np.allclose(h, h[0], rtol=1e-12, atol=0):
        dts, ix = [float(np.mean(h))], np.zeros(len(h), dtype=int)
    else:
        dts, ix = np.unique(h, return_inverse=True)
    n = a.shape[0]
    transitions = [_transition(n, tuple(a.ravel()), float(dt)) for dt in dts]
    f = b[:, 0] + u @ b[:, 1:].T
    curvature = None
    if len(matrices) == 4:
        curvature = np.zeros((len(h), n))
        for j, left, right, gain in matrices[3]:
            f[:, j] += gain * u[:, left] * u[:, right]
            curvature[:, j] += gain * np.diff(u[:, left]) * np.diff(u[:, right])
        corrections = [
            _quadratic_response(n, tuple(a.ravel()), float(dt)) for dt in dts
        ]
    x0 = np.pad(initial, (0, n - len(initial))) - shift @ u[0]
    if len(dts) == 1:
        trans, level, slope = transitions[0]
        # Parallel prefix of affine transitions. Each doubling composes adjacent
        # blocks of the same duration while retaining all observation times.
        tail = f[:-1] @ level.T + np.diff(f, axis=0) @ slope.T
        if curvature is not None:
            tail += curvature @ corrections[0].T
        tail[0] += trans @ x0
        stride = 1
        while stride < len(tail):
            tail[stride:] += tail[:-stride] @ trans.T
            stride *= 2
            if stride < len(tail):
                trans = trans @ trans
    else:
        tail = np.empty((len(h), n))
        last = x0
        for j, i in enumerate(ix):
            trans, level, slope = transitions[i]
            last = trans @ last + level @ f[j] + slope @ (f[j + 1] - f[j])
            if curvature is not None:
                last += corrections[i] @ curvature[j]
            tail[j] = last
    y = (np.vstack((x0, tail)) + u @ shift.T)[:, : len(initial)]
    y[0] = initial
    if not np.isfinite(y).all():
        raise FloatingPointError("Nonfinite rollout")
    return y


def _coefs(model):
    return np.asarray(
        [p["coefficient"] for t in model["targets"] for p in model["terms"][t]]
    )


def forecast(model, time, initial, supplied):
    """Forecast jointly from the observed initial vector and public forcings alone."""
    if (
        not model["fitted"]
        or set(initial) != set(model["targets"])
        or sorted(supplied) != model["supplied"]
    ):
        raise ValueError(
            "Expected fitted model and its exact observed channel inventory"
        )
    y0 = np.asarray([initial[t] for t in model["targets"]], dtype=float)
    if y0.ndim != 1 or not np.isfinite(y0).all():
        raise ValueError("A finite scalar initial observation is required per target")
    time = scalar._time(time)
    signals = scalar._signals(supplied, model["supplied"], time)
    with np.errstate(over="raise", invalid="raise"):
        y = _simulate(_matrices(model, _coefs(model)), time, signals, y0)
    return dict(zip(model["targets"], y.T, strict=True))


def fit_candidate(candidate, rows, *, max_nfev=30):
    """Fit a fixed structure by whole-event, jointly predicted target rollouts."""
    ys, us = _inventory(rows)
    if candidate["targets"] != ys or candidate["supplied"] != us or max_nfev < 0:
        raise ValueError("Training inventory or fitting budget differs")
    model = deepcopy(candidate)
    has_product = any(
        p["kind"] in {"square", "product"} for eq in model["terms"].values() for p in eq
    )
    if len(ys) == 1 and not model["memory"] and not has_product:
        (target,) = ys
        result = scalar.refit(
            {
                "target": target,
                "terms": model["terms"][target],
                "equivalent_supports": 1,
            },
            rows,
            max_nfev=max_nfev,
        )
        model["terms"][target] = result["terms"]
        return model | {"fitted": True, "optimizer_nfev": result["optimizer_nfev"]}
    time_rows = [
        (
            np.asarray(r["time"]),
            scalar._signals(r["supplied"], us, np.asarray(r["time"])),
            np.column_stack([r["targets"][s] for s in ys]),
        )
        for r in rows
    ]
    scales = _scales(rows, ys)
    start = np.concatenate(
        [
            _least_squares(
                *_training_design(
                    rows, y, [_term(p) for p in model["terms"][y]], model["memory"]
                )
            )
            for y in ys
        ]
    )
    total = sum(y.size for _, _, y in time_rows)

    def residual(x):
        mats = _matrices(model, x)
        try:
            with np.errstate(over="raise", invalid="raise"):
                error = [
                    (
                        (_simulate(mats, t, u, y[0]) - y) / (np.sqrt(len(y)) * scales)
                    ).ravel()
                    for t, u, y in time_rows
                ]
                return np.clip(np.concatenate(error), -1e30, 1e30)
        except (FloatingPointError, ArithmeticError, ValueError):
            return np.full(total, 1e30)

    coefs, calls = start, 0
    if max_nfev > 0:
        r = least_squares(residual, start, max_nfev=max_nfev, x_scale="jac")
        calls = int(r.nfev)
        initial = residual(start)
        if r.fun @ r.fun <= initial @ initial:
            coefs = r.x
    j = 0
    for y in ys:
        for term in model["terms"][y]:
            term["coefficient"] = float(coefs[j])
            j += 1
    return model | {"fitted": True, "optimizer_nfev": calls}


def describe(model):
    """Expose closed equations, effective dependency edges and initialization rules."""
    equations, sources, initials, initial_sources, shifts = {}, {}, {}, {}, {}
    count = 0
    used = set(model["targets"] + model["supplied"])
    if model["memory"]:
        used.add(model["memory"]["name"])
    for y in model["targets"]:
        terms = model["terms"][y]
        dynamic, displacement = [], []
        direct, increment, nonlinear = {}, {}, set()
        for counter, term in enumerate(terms, 1):
            count += 1
            coef = term.get("coefficient")
            gain = f"{coef:.12g}" if coef is not None else f"b_{y}_{counter}"
            kind, args = term["kind"], term["channels"]
            symbol = args[0] if args else "1"
            if kind == "contrast":
                symbol = f"({args[0]} - {args[1]})"
            if kind in {"square", "product"}:
                symbol = (
                    f"{args[0]}^2" if kind == "square" else f"({args[0]} * {args[1]})"
                )
                dynamic.append(f"({gain}) * {symbol}")
                if coef != 0:
                    nonlinear.update(args)
                continue
            dest = displacement if kind == "increment" else dynamic
            dest.append(f"({gain}) * {symbol}")
            for j, s in enumerate(args):
                dest2 = increment if kind == "increment" else direct
                if coef is None:
                    dest2[s] = None
                else:
                    dest2[s] = dest2.get(s, 0.0) + coef * (1 if j == 0 else -1)
        sources[y] = sorted(
            {s for group in (direct, increment) for s, v in group.items() if v != 0}
            | nonlinear
        )
        initials[y] = f"{y}(0) = observed {y}(0)"
        initial_sources[y] = [y]
        lhs = y
        if displacement:
            lhs = "q_" + y
            while lhs in used:
                lhs += "_"
            used.add(lhs)
            shift = " + ".join(displacement)
            equations[y] = f"{y} = {lhs} + {shift}"
            initial_sources[lhs] = [y, *sorted(increment)]
            initials[lhs] = f"{lhs}(0) = observed {y}(0) - ({shift}) at time zero"
            shifts[y] = increment
        equations["d" + lhs + "/dt"] = f"d{lhs}/dt = " + (" + ".join(dynamic) or "0")
    memory = model["memory"]
    hidden = []
    if memory:
        z, u, center, tau = (memory[k] for k in ("name", "driver", "center", "tau"))
        hidden = [z]
        sources[z] = [z, u]
        equations["d" + z + "/dt"] = (
            f"d{z}/dt = ({u} - ({center:.12g}) - {z}) / {tau:.12g}"
        )
        initials[z] = f"{z}(0) = 0"
        initial_sources[z] = []
    return {
        "equations": equations,
        "dependencies": sources,
        "rhs_sources": sources,
        "target_kinds": dict.fromkeys(model["targets"], "differential"),
        "initial_dependencies": initial_sources,
        "initializations": initials,
        "coordinate_shifts": shifts,
        "latent_states": hidden,
        "latent_count": len(hidden),
        "parameter_count": count,
    }
