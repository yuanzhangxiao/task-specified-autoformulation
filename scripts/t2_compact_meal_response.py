"""Choose shared causal response terms using the fitting events of a T2 parent."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular

from scripts import t2_meal_constrained_recovery as calibration
from scripts import t2_meal_curve_guard as guard
from scripts import t2_meal_local_response as local
from scripts import t2_meal_shape_fits as pulse

SIZES = (4, 8, 12, 24, 48)
CENTER_COUNT = 96
PULSE_COUNT = 3 * len(pulse.ORDERS)
SOURCE_COUNT = 8
ROUND_CAP = 6
ITERATION_CAP = 100
PROTOCOL = "t2-compact-meal-response-1"


def _column_names(n_centers):
    names = [
        f"{source}_lag{order}"
        for source in ("meal", "meal_intensity", "meal_with_prior_exposure")
        for order in pulse.ORDERS
    ]
    names += ["meal_gate"]
    names += [
        "meal_gate_" + n
        for n in (
            "Gp_change",
            "Gp_trend",
            "Gt_change",
            "Gt_trend",
            "EGP_change",
            "EGP_trend",
            "meal60",
            "meal12",
        )
    ]
    return names + [f"center_{j}" for j in range(n_centers)]


def _global_columns(f, x, gate, scale):
    # All terms vanish on fasting records. The eight source effects are bounded
    # outside fitting support. The scale is always taken from the fitting cohort.
    pulses = pulse.pulse_features(f.meal, np.zeros_like(f.meal), f.dt)
    return np.concatenate(
        [
            pulses[..., :PULSE_COUNT],
            gate[..., None],
            gate[..., None] * np.tanh(x / scale),
        ],
        axis=-1,
    )


def _select_terms(designs, targets, size):
    """Forward grouped orthogonal least squares on two equal-weight target losses."""
    groups = []
    for design, target in zip(designs, targets, strict=True):
        matrix = design.reshape(-1, design.shape[-1])
        n = len(matrix)
        gram = matrix.T @ matrix / n
        corr = matrix.T @ target.ravel() / n
        # A residualized column smaller than 1e-10 of its original squared
        # norm is redundant for that output.
        tol = 1e-10 * np.maximum(np.diag(gram), 1e-10)
        groups.append((gram, corr, tol))
    keep = []
    for _ in range(size):
        score = np.zeros(len(groups[0][1]))
        for gram, corr, tol in groups:
            d = gram.diagonal()
            score += np.divide(corr**2, d, out=np.zeros_like(d), where=d > tol)
        score[keep] = 0
        j = int(np.argmax(score))
        if score[j] <= 1e-14:
            break
        keep.append(j)
        for gram, corr, tol in groups:
            d = gram[j, j]
            if d > tol[j]:
                col = gram[j].copy()
                corr -= col * (corr[j] / d)
                gram -= np.outer(col, col) / d
    return keep


def _sampled(sys, insulin, adjustment):
    f = sys.forcing
    u = f.uii + np.maximum(
        local._disposal(sys, insulin) + sys.disposal_scale * adjustment, 0
    )
    series = [v[:, :: f.substeps] for v in (sys.gp, insulin, u)]
    if any(not np.isfinite(v).all() or v.min() < -1e-10 for v in series):
        raise ValueError("Unqualified compact meal forecast")
    return [
        dict(zip(guard.TARGETS, rows, strict=True))
        for rows in zip(*series, strict=True)
    ]


def _refine(data):
    """Fit level residuals and then project the model toward observed meal features."""
    f = data.sys.forcing
    R, K = (v[:, :: f.substeps] for v in (data.response, data.kernel))
    s = R.shape[-1]
    base = data.base_i[:, :: f.substeps]
    ins, u = data.obs_i, data.obs_u
    sd = np.sqrt(data.variances["I"])
    zero = np.zeros(s)

    def assess(a, b):
        ip = data.base_i * np.exp(np.clip(data.response @ a, -3, 3))
        return data.metrics(_sampled(data.sys, ip, data.kernel @ b))

    baseline = assess(zero, zero)
    best = (zero, zero, "parent")
    rank = calibration._rank(*baseline[:2])
    work = {
        "linear_solves": 0,
        "projection_iterations": 0,
        "projection_rounds": 0,
        "projection_iteration_cap": ITERATION_CAP,
        "projection_round_cap": ROUND_CAP,
        "projection_status": [],
    }
    if not s:
        return *best, work

    def attempt(a, tag):
        nonlocal best, rank
        ip = data.base_i * np.exp(np.clip(data.response @ a, -3, 3))
        raw = (f.uii + local._disposal(data.sys, ip))[:, :: f.substeps]
        r = (u - raw) / data.sys.disposal_scale
        b = local._ridge(K[:, 1:], r[:, 1:], np.ones_like(r[:, 1:]))
        work["linear_solves"] += 1
        checks, nmse, worst = data.metrics(_sampled(data.sys, ip, data.kernel @ b))
        eligible = (
            np.all(nmse <= baseline[1] + 1e-12)
            and worst["error"] <= baseline[2]["error"] + guard.ERROR_TOL
            and all(
                not ok or checks[i][k]
                for i, m in baseline[0].items()
                for k, ok in m.items()
            )
        )
        competing = calibration._rank(checks, nmse)
        if eligible and competing > rank:
            best, rank = (a.copy(), b, tag), competing
        return checks, ip[:, :: f.substeps]

    a = local._ridge(
        R[:, 1:], np.log(ins / base)[:, 1:], np.maximum(0.15, ins[:, 1:] / sd)
    )
    work["linear_solves"] += 1
    attempt(a, "weighted_ridge")
    log_ratio = R @ a
    ip = base * np.exp(np.clip(log_ratio, -3, 3))
    J = (R[:, 1:] * (ip * (abs(log_ratio) < 3))[:, 1:, None] / sd).reshape(-1, s)
    residual = ((ip[:, 1:] - ins[:, 1:]) / sd).ravel()
    gram = J.T @ J / len(J) + np.eye(s) * guard.GAUSS_NEWTON_RIDGE
    chol = cholesky(gram, lower=True)
    center = a - cho_solve((chol, True), J.T @ residual / len(J))
    work["linear_solves"] += 1
    checks, ip = attempt(center, "gauss_newton")
    basis = solve_triangular(chol, R.reshape(-1, s).T, lower=True).T.reshape(R.shape)
    problem = calibration._Problem(base, R @ center, basis)
    for e, row in enumerate(data.rows):
        problem.observations(e, row, ins[e])
    z = np.zeros(s)
    knots = set()
    for _ in range(ROUND_CAP):
        left = ITERATION_CAP - work["projection_iterations"]
        if not problem.a or left <= 0:
            break
        added = guard._envelope(problem, ip, ins, baseline[2]["error"], knots)
        failed = {
            e
            for e, row in enumerate(data.rows)
            if not all(checks.get(row["trajectory_id"], {}).values())
        }
        added += problem.cut(ip, failed)
        if not added and (not failed or work["projection_rounds"]):
            break
        z, n, lv, pv, status = problem.solve(z, left)
        work["projection_rounds"] += 1
        work["projection_iterations"] += n
        work["projection_status"].append(status)
        if lv is None or max(lv, pv) > calibration.FEASIBILITY_TOL:
            break
        checks, ip = attempt(center + solve_triangular(chol.T, z), "shape_projection")
    return *best, work


def fit(reference, rows, size: int) -> dict:
    """Fit at most size shared terms. Parent fallback has zero new coefficients."""
    rows = sorted(rows, key=lambda r: r["trajectory_id"])
    ids = [r["trajectory_id"] for r in rows]
    if (
        size not in SIZES
        or not ids
        or not all(i.startswith("train_") for i in ids)
        or len(set(ids)) != len(ids)
        or set(ids) != set(reference["parent"]["fit_ids"])
    ):
        raise ValueError("Unexpected size or parent training cohort")
    sys, x, gate = local.coordinates(reference, rows)
    f = sys.forcing
    c, scale, width = local.centers(x, gate, CENTER_COUNT)
    global_cols = _global_columns(f, x, gate, scale)
    k0 = global_cols.shape[-1]
    K = np.concatenate([global_cols, local.basis(x, gate, c, scale, width)], axis=-1)
    R = local._lag_basis(K, f.dt)
    obs_i, obs_u = (
        np.stack(
            [local.hist.sequence.base.ode._vector(r, "targets", name) for r in rows]
        )
        for name in ("I", "U")
    )
    original = local._base_i(sys)
    base = original[:, :: f.substeps]
    if (
        not np.isfinite([obs_i, obs_u, base]).all()
        or np.minimum(obs_i, base).min() <= 0
    ):
        raise ValueError("Require finite training values and positive training insulin")
    # Equal-weight whole-curve residual reductions, with each target normalized
    # by the frozen parent's fitting scale.
    scales = reference["parent"]["scales"]
    sd, ud = scales["I"], scales["U"]
    u0 = (f.uii + np.maximum(local._disposal(sys, original), 0))[:, :: f.substeps]
    keep = _select_terms(
        [
            R[:, :: f.substeps][:, 1:] * (base[:, 1:, None] / sd),
            K[:, :: f.substeps][:, 1:] * (sys.disposal_scale / ud),
        ],
        [(obs_i - base)[:, 1:] / sd, (obs_u - u0)[:, 1:] / ud],
        size,
    )
    data = guard._Cohort(
        rows,
        sys,
        K[..., keep],
        gate,
        R[..., keep],
        original,
        obs_i,
        obs_u,
        {k: v**2 for k, v in scales.items()},
    )
    a, b, tag, work = _refine(data)
    names = _column_names(len(c))
    work.update(
        dictionary_size=len(names),
        rank_steps=len(keep),
        screened_terms=[names[j] for j in keep],
        selected_step=tag,
    )
    if tag == "parent":
        keep, a, b = [], [], []
    selected_centers = [c[j - k0].tolist() for j in keep if j >= k0]
    return {
        "protocol": PROTOCOL,
        "reference": reference,
        "size": size,
        "fit_ids": ids,
        "terms": [names[j] for j in keep],
        "centers": selected_centers,
        "scale": scale.tolist(),
        "width": width,
        "alpha": list(map(float, a)),
        "beta": list(map(float, b)),
        "coefficient_count": 2 * len(keep),
        "center_coordinate_count": len(selected_centers) * len(scale),
        "fit_work": work,
    }


def predict(endpoint: dict, row: dict) -> dict:
    """Predict one event using its initial targets and supplied forcing histories."""
    if endpoint["protocol"] != PROTOCOL or endpoint["size"] not in SIZES:
        raise ValueError("Unknown compact meal endpoint")
    sys, x, gate = local.coordinates(endpoint["reference"], [row])
    terms = endpoint["terms"]
    names = _column_names(CENTER_COUNT)
    k0 = len(names) - CENTER_COUNT
    ids = {name: i for i, name in enumerate(names)}
    if (
        len(terms) > endpoint["size"]
        or len(terms) != len(set(terms))
        or any(term not in ids for term in terms)
    ):
        raise ValueError("Invalid compact source terms")
    ix = [ids[n] for n in terms]
    nc = sum(j >= k0 for j in ix)
    a, b, scale, c = [
        np.asarray(endpoint[k], dtype=float)
        for k in ("alpha", "beta", "scale", "centers")
    ]
    width = endpoint["width"]
    if (
        a.shape != (len(ix),)
        or b.shape != a.shape
        or scale.shape != (SOURCE_COUNT,)
        or (nc and c.shape != (nc, SOURCE_COUNT))
        or (not nc and c.size != 0)
        or np.min(scale) <= 0
        or not np.isfinite(width)
        or width <= 0
        or any(not np.isfinite(v).all() for v in (a, b, scale, c))
    ):
        raise ValueError("Invalid compact response parameters")
    global_cols = (
        _global_columns(sys.forcing, x, gate, scale)
        if any(j < k0 for j in ix)
        else None
    )
    centers = (
        iter(np.moveaxis(local.basis(x, gate, c, scale, width), -1, 0))
        if nc
        else iter(())
    )
    columns = [global_cols[..., j] if j < k0 else next(centers) for j in ix]
    f = sys.forcing
    if columns:
        K = np.stack(columns, axis=-1)
        lag = local.hist.sequence.base.ode._lag(
            K @ a, np.zeros_like(f.i0), local.TAU, f.dt
        )
        insulin = local._base_i(sys) * np.exp(np.clip(lag, -3, 3))
        disposal = K @ b
    else:
        insulin, disposal = local._base_i(sys), 0
    return _sampled(sys, insulin, disposal)[0]
