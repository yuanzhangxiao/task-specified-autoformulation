"""Probe disputed input-to-output pathways without receiving an answer key.

Compare graphs under identical training folds, retaining the vector, graph
and initialization of every fitted alternative. Only the matched-pair logic
can rule out a response premise. Prediction errors rank numerical proposals.
"""

from __future__ import annotations

from itertools import combinations, product

import numpy as np
from scipy.optimize import least_squares

from autoformalism.research import common_input_revision as routes
from autoformalism.research import public_latent_equations as lag
from autoformalism.research import specification_revision as clauses
from autoformalism.research.discovery_checks import MEAN_LIMIT
from autoformalism.research.trajectory_function_fitting import _rows

FORMS = ("omit", "direct", "mediated", "both")
POLICY = {
    "rates_per_axis": 6,
    "relative_point_error": 0.01,
    "rmse_slack_sd": 0.01,
    "adequacy_nmse": MEAN_LIMIT,
    "minimum_excited_events": 2,
    "refinement_evaluations": 18,
}


def _crossing(events, target, err):
    """A scalar Markov ODE cannot reverse strict order under shared forcing."""
    for a, b in combinations(events, 2):
        if a.time != b.time or a.covariates != b.covariates:
            continue
        u, v = a.inputs | a.auxiliaries, b.inputs | b.auxiliaries
        start = 0
        for k in u:
            idx = np.flatnonzero(np.not_equal(u[k], v[k]))
            if idx.size:
                start = max(start, int(idx[-1]) + 1)
        if start + 1 >= len(a.time):
            continue
        x, y = a.targets[target], b.targets[target]
        delta = np.subtract(y[start:], x[start:])
        i, j = sorted([start + int(delta.argmin()), start + int(delta.argmax())])
        if (x[i] < y[i]) == (x[j] < y[j]):
            continue
        if all(clauses._exceeds(x[t], y[t], err) for t in (i, j)):
            return {
                "events": [a.trajectory_id, b.trajectory_id],
                "times": [a.time[i], a.time[j]],
                "differences": [y[t] - x[t] for t in (i, j)],
                "tolerance": err,
            }
    return None


def _ordered(pairs, by_id, driver, target, err):
    """Refute a uniform order restriction using two ordered input prefixes."""
    excluded = {}
    for p in pairs:
        a, b = by_id[p["off"]], by_id[p["on"]]
        end = len(a.time)
        for n in p["changed_auxiliaries"]:
            first = np.flatnonzero(np.not_equal(a.auxiliaries[n], b.auxiliaries[n]))
            if first.size:
                end = min(end, int(first[0]))
        for lo, hi in ((a, b), (b, a)):
            lower, higher = np.array(lo.inputs[driver]), np.array(hi.inputs[driver])
            ordered = np.minimum.accumulate(lower <= higher)
            active = np.maximum.accumulate(lower < higher)
            indices = np.flatnonzero((ordered & active)[:end])
            if not indices.size:
                continue
            x, y = lo.targets[target], hi.targets[target]
            d = np.subtract(y, x)[indices]
            for claim, idx in (
                ("nondecreasing", d.argmin()),
                ("nonincreasing", d.argmax()),
            ):
                i = int(indices[idx])
                if (claim == "nondecreasing") != (y[i] < x[i]):
                    continue
                if not clauses._exceeds(x[i], y[i], err):
                    continue
                if claim in excluded and abs(excluded[claim]["difference"]) >= abs(
                    d[idx]
                ):
                    continue
                excluded[claim] = {
                    "events": [lo.trajectory_id, hi.trajectory_id],
                    "time": a.time[i],
                    "observed": [x[i], y[i]],
                    "difference": float(d[idx]),
                    "error_bound": abs(float(d[idx])) / 2,
                    "tolerance": err,
                }
    return excluded


def diagnose(rows: list[dict], *, initialization: str, tolerance: float) -> dict:
    """All targets. The tolerance is an allowed error in pooled training SDs."""
    events = sorted(_rows(rows, "train"), key=lambda r: r.trajectory_id)
    by_id = {r.trajectory_id: r for r in events}
    errors = {
        n: float(tolerance * np.std(np.concatenate([r.targets[n] for r in events])))
        for n in events[0].targets
    }
    base = clauses.screen(rows, initialization=initialization, errors=errors)
    result = {}
    for driver, evidence in base.items():
        pairs = routes.schedule_pairs(rows, driver)
        result[driver] = {}
        for target, err in errors.items():
            allowed = initialization in clauses.SHARED and not evidence["conflict"]
            excluded = {
                k: v[target] for k, v in evidence["excluded"].items() if target in v
            }
            if allowed:
                excluded.update(_ordered(pairs, by_id, driver, target, err))
            result[driver][target] = {
                "shared_start": initialization in clauses.SHARED,
                "excluded": excluded,
                "pairs": len(pairs),
                "conflict": evidence["conflict"],
                "scalar_crossing": _crossing(events, target, err) if allowed else None,
            }
    return result


def _designs(events, names, targets, decay, pole):
    """Compress each event's exact affine rollout by QR for all training folds.

    z'=-pole*z+c.x, y'=-decay*y+a+b.x+z. All states start from the observed
    target or zero. Column 0 of the latent block filters a constant, permitting
    an initial transient under either pathway hypothesis, even at zero input.
    """
    out = []
    n = len(names)
    for r in events:
        t = np.asarray(r.time)
        ext = r.inputs | r.auxiliaries
        x = np.column_stack([np.ones(len(t)), *(ext[k] for k in names)])
        matrix = lag._design(t, x, range(n + 1), [decay] + [pole] * (n + 1))
        # _design prepends a constant and appends filter initial columns.
        basis = matrix[:, 1 : 2 * n + 3]
        y = np.column_stack([r.targets[k] for k in targets])
        residual = y - np.exp(-decay * (t - t[0]))[:, None] * y[0]
        joint = np.column_stack([basis, residual])[1:]
        out.append(np.linalg.qr(joint, mode="r") / np.sqrt(len(joint)))
    return out


def _fit_fold(blocks, columns, outputs, held):
    """Optimize only on fitting events. Each event carries the same weight."""
    train = np.vstack([m for i, m in enumerate(blocks) if i != held])
    x = train[:, columns]
    norms = np.linalg.norm(x, axis=0)
    norms[norms == 0] = 1
    coef = (
        np.linalg.lstsq(x / norms, train[:, outputs], rcond=1e-10)[0] / norms[:, None]
    )
    mse = np.sum((x @ coef - train[:, outputs]) ** 2, axis=0) / (
        len(blocks) - (held is not None)
    )
    return coef, mse


def _continuous(events, names, target, cols, held, initial, bounds):
    """Re-optimize both rates by variable projection on fitting rows only."""
    groups = {}
    for i, event in enumerate(events):
        if i != held:
            groups.setdefault(event.time, []).append(event)
    data = []
    for grid, group in groups.items():
        t = np.asarray(grid)
        x = np.column_stack(
            [
                np.column_stack(
                    [np.ones(len(t)), *((e.inputs | e.auxiliaries)[n] for n in names)]
                )
                for e in group
            ]
        )
        h = np.diff(t)
        if np.allclose(h, h[0], rtol=1e-12, atol=0):
            dt, idx = [h.mean()], [0]
        else:
            dt, idx = np.unique(h, return_inverse=True)
        y = np.asarray([e.targets[target] for e in group])
        data.append((t - t[0], dt, idx, x, np.diff(x, axis=0) / h[:, None], y))
    scale = max(1e-10, float(np.std(np.concatenate([d[-1].ravel() for d in data]))))
    width = 1 + len(names)
    count = len(events) - int(held is not None)

    def objective(theta, *, vector=False):
        p, q = np.exp(theta)
        matrices, outputs = [], []
        for t, dt, idx, x, slope, y in data:

            def step(a, b, dt=dt, idx=idx):
                return np.stack([lag._step(a, b, h) for h in dt])[idx]

            m = step(p, p)
            direct = lag._advance(
                m[:, 1, 1], m[:, 1, 2, None] * x[:-1] + m[:, 1, 3, None] * slope
            )
            m = step(p, q)
            z = lag._advance(
                m[:, 1, 1], m[:, 1, 2, None] * x[:-1] + m[:, 1, 3, None] * slope
            )
            mediated = lag._advance(
                m[:, 0, 0],
                m[:, 0, 1, None] * z[:-1]
                + m[:, 0, 2, None] * x[:-1]
                + m[:, 0, 3, None] * slope,
            )
            raw = np.concatenate(
                [a[1:].reshape(len(t) - 1, len(y), width) for a in (direct, mediated)],
                axis=2,
            )
            weight = 1 / np.sqrt(len(t) - 1)
            matrices.append(raw.reshape(-1, 2 * width)[:, cols] * weight)
            outputs.append(
                (y[:, 1:] - y[:, :1] * np.exp(-p * t[1:])).T.ravel() * weight
            )
        matrix = np.vstack(matrices)
        obs = np.concatenate(outputs)
        norm = np.linalg.norm(matrix, axis=0)
        norm[norm == 0] = 1.0
        gain = np.linalg.lstsq(matrix / norm, obs, rcond=1e-10)[0] / norm
        residual = matrix @ gain - obs
        if not vector:
            return residual / scale
        v = np.zeros(width * 2)
        v[cols] = gain
        return {
            "decay": float(p),
            "pole": float(q),
            "direct": v[:width].tolist(),
            "mediated": v[width:].tolist(),
            "train_mse": float(residual @ residual / count),
        }

    result = least_squares(
        objective,
        np.log([initial["decay"], initial["pole"]]),
        bounds=np.log(bounds),
        max_nfev=POLICY["refinement_evaluations"],
    )
    fitted = objective(result.x, vector=True)
    if fitted["train_mse"] >= initial["train_mse"]:
        fitted = initial
    elif held is not None:
        e = events[held]
        pred = predict(
            fitted, names, e.time, e.targets[target][0], e.inputs | e.auxiliaries
        )
        fitted["omitted_mse"] = float(np.mean((pred[1:] - e.targets[target][1:]) ** 2))
    return fitted | {"nfev": result.nfev, "converged": bool(result.success)}


def _fit(events, drivers, names, targets, refine):
    """Exhaust the rate grid. Only compare scores within each training fold."""
    n = len(names)
    duration = max(r.time[-1] - r.time[0] for r in events)
    step = max(np.max(np.diff(r.time)) for r in events)
    grid = np.geomspace(1 / duration, 1 / step, POLICY["rates_per_axis"])
    offsets = 2 * (n + 1)
    outputs = list(range(offsets, offsets + len(targets)))
    menu = {(None, "scalar"): list(range(n + 1))}
    for driver in drivers:
        i = 1 + names.index(driver)
        for form in FORMS:
            blocked = set()
            if form in ("omit", "mediated"):
                blocked.add(i)
            if form in ("omit", "direct"):
                blocked.add(i + n + 1)
            menu[driver, form] = [j for j in range(offsets) if j not in blocked]
    best = {}
    for decay, pole in product(grid, repeat=2):
        blocks = _designs(events, names, targets, decay, pole)
        for held in [None, *range(len(events))]:
            for (driver, form), cols in menu.items():
                coeff, errors = _fit_fold(blocks, cols, outputs, held)
                for j, target in enumerate(targets):
                    key = driver, target, form, held
                    if key in best and errors[j] >= best[key]["train_mse"]:
                        continue
                    full = np.zeros(offsets)
                    full[cols] = coeff[:, j]
                    result = {
                        "train_mse": float(errors[j]),
                        "decay": float(decay),
                        "pole": float(pole),
                        "direct": full[: n + 1].tolist(),
                        "mediated": full[n + 1 :].tolist(),
                    }
                    if held is not None:
                        m = blocks[held]
                        err = m[:, cols] @ coeff[:, j] - m[:, outputs[j]]
                        result["omitted_mse"] = float(err @ err)
                    best[key] = result
    if refine and grid[-1] > grid[0]:
        for key, initial in best.items():
            driver, target, form, held = key
            best[key] = _continuous(
                events,
                names,
                target,
                menu[driver, form],
                held,
                initial,
                (grid[0], grid[-1]),
            )
    return best


def predict(
    vector: dict, names: list[str], time, initial: float, supplied: dict
) -> np.ndarray:
    """Reconstruct the explicit two-state ODE on any supplied schedule."""
    t = lag._time(time)
    x = lag._signals(supplied, names, t)
    # Combine the filter drives into one input before independent forecast.
    b, c = vector["direct"], vector["mediated"]
    forcing = np.column_stack([np.ones(len(t)), x])
    model = {
        "target": "output",
        "names": ["d", "m"],
        "drivers": ["m"],
        "target_center": 0,
        "rates": [vector["decay"], vector["pole"]],
        "input_centers": [0.0, 0.0],
        "direct_gains": [1.0, 0.0],
        "latent_gains": [1.0],
        "offset": 0.0,
        "latent_initials": [0.0],
    }
    return lag.forecast(model, t, initial, {"d": forcing @ b, "m": forcing @ c})


def _redundant(events, driver):
    """An affine copy of another supplied signal cannot identify a unique route."""
    signals = [r.inputs | r.auxiliaries for r in events]
    other = sorted(set(signals[0]) - {driver})
    x = np.concatenate([s[driver] for s in signals])
    y = x - x.mean()
    if not np.any(y):
        return True
    if not other:
        return False
    matrix = np.column_stack([np.concatenate([s[n] for s in signals]) for n in other])
    matrix -= matrix.mean(axis=0)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=0), 1e-15)
    residual = y - matrix @ np.linalg.lstsq(matrix, y, rcond=1e-10)[0]
    return bool(np.linalg.norm(residual) <= 1e-9 * np.linalg.norm(y))


def _decision(evidence, scores, excited, aliased):
    """Separate the logical relaxation from the empirical pathway comparison."""
    excluded = evidence["excluded"]
    require = clauses.NONE in excluded
    available = [form for form in scores if form != "omit" or not require]
    best = min(scores[f] for f in available)
    ties = [
        f
        for f in available
        if np.sqrt(scores[f]) <= np.sqrt(best) + POLICY["rmse_slack_sd"]
    ]
    if evidence["conflict"] or not evidence["shared_start"]:
        status = "review_data"
    elif aliased:
        status = "confounded"
    elif excited < POLICY["minimum_excited_events"]:
        status = "insufficient_variation"
    elif best > POLICY["adequacy_nmse"]:
        status = "inadequate_family"
    elif "omit" in ties:
        status = "prefer_omission"
    else:
        status = "support_response"
    # Among near ties report all inclusion-minimal restrictions. Prediction
    # alone never identifies an internal mediator as a physical object.
    options = [f for f in ties if f != "both"] or ties
    return {
        "revise_no_path": "require_response"
        if require
        else "propose_testing_response"
        if status == "support_response"
        else "unresolved",
        "revise_required_path": "propose_omission"
        if status == "prefer_omission"
        else "retain",
        "confidence": "conditional_deduction"
        if require
        else "numerical_support"
        if status in ("prefer_omission", "support_response")
        else "unresolved",
        "forecast_status": status,
        "preferred": ["omit"]
        if status == "prefer_omission"
        else options
        if status == "support_response"
        else [],
        "shortlist": ties if status in ("prefer_omission", "support_response") else [],
        "revise_direction": [
            h for h in ("nondecreasing", "nonincreasing") if h in excluded
        ],
        "revise_scalar": "allow_additional_state_or_history"
        if evidence["scalar_crossing"]
        else "unresolved",
    }


def _comparison(bank, events, driver, target, form, sd):
    folds = {
        r.trajectory_id: bank[driver, target, form, i] for i, r in enumerate(events)
    }
    mse = float(np.mean([x["omitted_mse"] for x in folds.values()]))
    return {
        "all": bank[driver, target, form, None],
        "folds": folds,
        "omitted_nmse": mse / max(sd**2, 1e-24),
    }


def _audit(events, names, vector, target, evidence):
    """Check predictions against each measured contrast, independently of CV."""
    predictions = {}

    def gap(w, t):
        values = []
        for name in w["events"]:
            r = events[name]
            if name not in predictions:
                predictions[name] = predict(
                    vector,
                    names,
                    r.time,
                    r.targets[target][0],
                    r.inputs | r.auxiliaries,
                )
            values.append(predictions[name][r.time.index(t)])
        return float(values[1] - values[0])

    results = []
    for claim, w in evidence["excluded"].items():
        results.append((claim, w["difference"], gap(w, w["time"]), w["tolerance"]))
    if w := evidence["scalar_crossing"]:
        for i, t in enumerate(w["times"]):
            results.append(("scalar", w["differences"][i], gap(w, t), w["tolerance"]))
    return [
        {
            "claim": k,
            "observed": d,
            "predicted": p,
            "same_sign": p * d > 0,
            "within_bound": abs(p - d) <= 2 * e,
        }
        for k, d, p, e in results
    ]


def construct(rows: list[dict], *, initialization: str, refine: bool = False) -> dict:
    """Start with channel roles and training events only. No reference or task ID."""
    events = sorted(_rows(rows, "train"), key=lambda r: r.trajectory_id)
    if len(events) < 3:
        raise ValueError("At least three training events required")
    roles = events[0]
    targets, drivers = sorted(roles.targets), sorted(roles.inputs)
    names = sorted(roles.inputs | roles.auxiliaries)
    if not targets or not drivers:
        raise ValueError("Need a target and a supplied input")
    evidence = diagnose(
        rows, initialization=initialization, tolerance=POLICY["relative_point_error"]
    )
    bank = _fit(events, drivers, names, targets, refine)
    by_id = {r.trajectory_id: r for r in events}
    scalar = {}
    entries = []
    for driver in drivers:
        excited = sum(len(set(r.inputs[driver])) > 1 for r in events)
        aliased = _redundant(events, driver)
        for target in targets:
            alternatives = {}
            sd = float(np.std(np.concatenate([r.targets[target] for r in events])))
            ev = evidence[driver][target]
            if target not in scalar:
                scalar[target] = _comparison(bank, events, None, target, "scalar", sd)
            for form in FORMS:
                result = _comparison(bank, events, driver, target, form, sd)
                result["witness_checks"] = _audit(
                    by_id, names, result["all"], target, ev
                )
                alternatives[form] = result
            scores = {k: v["omitted_nmse"] for k, v in alternatives.items()}
            entries.append(
                {
                    "driver": driver,
                    "target": target,
                    "excited": excited,
                    "evidence": ev,
                    "alternatives": alternatives,
                    "decision": _decision(ev, scores, excited, aliased),
                }
            )
    return {
        "names": names,
        "entries": entries,
        "scalar": scalar,
        "initialization": initialization,
        "initials": {"output": "observed_initial", "latent": 0.0},
        "training_ids": [r.trajectory_id for r in events],
    }
