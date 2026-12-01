"""Source-error-bounded coefficient revisions of the T2 meal-response model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular

from scripts import t2_meal_constrained_recovery as calibration
from scripts import t2_meal_local_response as local

ROUND_CAP = 14
ITERATION_CAP = 150
GAUSS_NEWTON_RIDGE = 1e-8
ERROR_TOL = 1e-7
INFUSION_TAUS = (2.0, 8.0, 30.0)
TARGETS = calibration.audit.TARGETS


def _infusion_basis(f, gate):
    """Three stable responses to infused insulin during residual meal exposure."""
    v = f.infusion * gate
    zero = np.zeros_like(f.i0)
    return np.stack(
        [
            local.hist.sequence.base.ode._lag(v, zero, tau, f.dt)
            for tau in INFUSION_TAUS
        ],
        axis=-1,
    )


def predict(endpoint, row):
    """Roll out with initial target values and supplied forcings only."""
    if "meal_infusion_coefficients" not in endpoint:
        return local.predict(endpoint, row)
    gamma = np.asarray(endpoint["meal_infusion_coefficients"], dtype=float)
    if gamma.shape != (len(INFUSION_TAUS),) or not np.isfinite(gamma).all():
        raise ValueError("Invalid meal-infusion coefficients")
    sys, x, gate = local.coordinates(endpoint["reference"], [row])
    f = sys.forcing
    K = local.basis(
        x,
        gate,
        np.array(endpoint["centers"]),
        np.array(endpoint["scale"]),
        endpoint["width"],
    )
    zero = np.zeros_like(f.i0)
    base = local.hist.sequence.base.ode._lag(
        K @ np.asarray(endpoint["alpha"]), zero, local.TAU, f.dt
    )
    response = base + _infusion_basis(f, gate) @ gamma
    i = local._base_i(sys) * np.exp(np.clip(response, -3, 3))
    d = local._disposal(sys, i) + sys.disposal_scale * (
        K @ np.asarray(endpoint["beta"])
    )
    out = {
        k: v[0, :: f.substeps]
        for k, v in zip(TARGETS, (sys.gp, i, f.uii + np.maximum(d, 0)), strict=True)
    }
    if any(not np.isfinite(v).all() or v.min() < -1e-10 for v in out.values()):
        raise ValueError("Unqualified meal-infusion forecast")
    return out


def fixed_endpoint(endpoint):
    """Return the fixed-only result, including when the interaction was selected."""
    if "fixed96_coefficients" not in endpoint:
        return endpoint
    return {
        k: v
        for k, v in endpoint.items()
        if k
        not in (
            "fixed96_coefficients",
            "meal_infusion_coefficients",
            "curve_guard_audit",
        )
    } | endpoint["fixed96_coefficients"]


@dataclass
class _Cohort:
    rows: list
    sys: object
    kernel: np.ndarray
    gate: np.ndarray
    response: np.ndarray
    base_i: np.ndarray
    obs_i: np.ndarray
    obs_u: np.ndarray
    variances: dict

    @classmethod
    def build(cls, ep, rows):
        ids = [r["trajectory_id"] for r in rows]
        ref = ep["reference"]
        if (
            ep["size"] != 96
            or not ids
            or not all(i.startswith("train_") for i in ids)
            or len(ids) != len(set(ids))
            or set(ids) != set(ep["fit_ids"])
            or set(ids) != set(ref["parent"]["fit_ids"])
            or "meal_infusion_coefficients" in ep
        ):
            raise ValueError(
                "Require the original 96-center model and exact training cohort"
            )
        sys, x, gate = local.coordinates(ref, rows)
        K = local.basis(
            x, gate, np.array(ep["centers"]), np.array(ep["scale"]), ep["width"]
        )
        obs_i, obs_u = (
            np.stack(
                [local.hist.sequence.base.ode._vector(r, "targets", key) for r in rows]
            )
            for key in ("I", "U")
        )
        return cls(
            rows,
            sys,
            K,
            gate,
            local._lag_basis(K, sys.forcing.dt),
            local._base_i(sys),
            obs_i,
            obs_u,
            {k: v**2 for k, v in ref["parent"]["scales"].items()},
        )

    def metrics(self, preds):
        checks = {}
        errors = []
        largest = {"error": -1.0}
        for row, p in zip(self.rows, preds, strict=True):
            i = row["trajectory_id"]
            y = np.asarray(row["targets"]["I"])
            d = abs(y - p["I"])
            j = int(np.argmax(d))
            if d[j] > largest["error"]:
                largest = {
                    "error": float(d[j]),
                    "trajectory_id": i,
                    "time": float(row["time"][j]),
                    "observed": float(y[j]),
                    "forecast": float(p["I"][j]),
                }
            e = calibration.audit.shape_event(
                row["time"],
                row["inputs"][local.hist.sequence.base.MEAL],
                row["targets"],
                p,
                self.variances,
            )
            if e["meal_count"]:
                a, b = (e["prominent_peaks"][k] for k in ("observed", "forecast"))
                checks[i] = e["checks"] | {
                    "all_prominent_peaks": (
                        len(a) == len(b)
                        and all(
                            abs(x - y) <= calibration.audit.TIMING_MIN
                            for x, y in zip(a, b, strict=True)
                        )
                    )
                }
            errors.append([e["target_nmse"][k] for k in TARGETS])
        return checks, np.mean(errors, axis=0), largest


def _envelope(problem, p, obs, limit, knots):
    """Separate a violated sample inequality at the worst point of each fit event."""
    delta = np.abs(p - obs)
    added = 0
    for e, j in enumerate(np.argmax(delta, axis=1)):
        if delta[e, j] <= limit + ERROR_TOL or (e, j) in knots:
            continue
        lo, hi = obs[e, j] - limit, obs[e, j] + limit
        base, raw, v = problem.base[e, j], problem.raw[e, j], problem.basis[e, j]
        # The exact preimage of the clipped log-response. Cannot exclude
        # saturated coefficients when the corresponding bound already holds.
        if hi < base * np.exp(-3) or lo > base * np.exp(3):
            problem.add(np.zeros_like(v), -1.0, "unreachable_sample_envelope")
        elif hi < base * np.exp(3):
            problem.add(v, np.log(hi / base) - raw, "sample_envelope")
        if lo > 0 and lo > base * np.exp(-3):
            problem.add(-v, raw - np.log(lo / base), "sample_envelope")
        knots.add((e, j))
        added += 1
    return added


def _branch(old, data, nested, original, incumbent, previous):
    sys = data.sys
    f = sys.forcing
    dense = data.response
    alpha = np.asarray(old["alpha"])
    n = len(alpha)
    if nested:
        dense = np.concatenate([dense, _infusion_basis(f, data.gate)], axis=-1)
        alpha = np.r_[alpha, np.zeros(len(INFUSION_TAUS))]
    R = dense[:, :: f.substeps]
    nominal = data.base_i[:, :: f.substeps]
    orig_i = nominal * np.exp(np.clip(R @ alpha, -3, 3))
    if np.minimum(nominal, data.obs_i).min() <= 0:
        raise ValueError("Require positive measured and parent insulin")
    # Minimize the first-order whole-curve residual in concentration units.
    # Weak damping provides a unique linearized problem even at absent inputs.
    sd = np.sqrt(data.variances["I"])
    residual = ((orig_i[:, 1:] - data.obs_i[:, 1:]) / sd).ravel()
    sensitivity = orig_i * (np.abs(R @ alpha) < 3)
    J = (R[:, 1:] * sensitivity[:, 1:, None] / sd).reshape(-1, len(alpha))
    gram = J.T @ J / len(J) + np.eye(len(alpha)) * GAUSS_NEWTON_RIDGE
    chol = cholesky(gram, lower=True)
    center = alpha - cho_solve((chol, True), J.T @ residual / len(J))
    basis = solve_triangular(chol, R.reshape(-1, len(alpha)).T, lower=True).T.reshape(
        R.shape
    )
    problem = calibration._Problem(nominal, R @ center, basis)
    for e, row in enumerate(data.rows):
        problem.observations(e, row, data.obs_i[e])
    before, ref_errors, worst = original
    best, best_result = incumbent, previous
    rank = calibration._rank(best_result[0], best_result[1])
    z = np.zeros(len(alpha))
    cap = worst["error"]
    knots, trace = set(), []
    nit = solves = 0
    for k in range(ROUND_CAP):
        if (
            not problem.a
            or nit >= ITERATION_CAP
            or all(all(v.values()) for v in best_result[0].values())
        ):
            break
        z, used, log_error, physical_error, status = problem.solve(
            z, ITERATION_CAP - nit
        )
        nit += used
        rec = {
            "round": k + 1,
            "iterations": used,
            "solver_status": status,
            "max_log_violation": log_error,
            "max_concentration_violation": physical_error,
            "constraints_by_kind": dict(problem.kinds),
        }
        trace.append(rec)
        if (
            log_error is None
            or max(log_error, physical_error) > calibration.FEASIBILITY_TOL
        ):
            break
        coef = center + solve_triangular(chol.T, z)
        corrected = data.base_i * np.exp(np.clip(dense @ coef, -3, 3))
        r = (
            data.obs_u - (f.uii + local._disposal(sys, corrected))[:, :: f.substeps]
        ) / sys.disposal_scale
        beta = local._ridge(
            data.kernel[:, :: f.substeps][:, 1:], r[:, 1:], np.ones_like(r[:, 1:])
        )
        solves += 1
        trial = old | {"alpha": coef[:n].tolist(), "beta": beta.tolist()}
        if nested:
            trial["meal_infusion_coefficients"] = coef[n:].tolist()
        # Through the normal one-event forecast entry point, including clipping,
        # lag on the fine grid and conditional disposal.
        result = data.metrics([predict(trial, row) for row in data.rows])
        checks, nmse, outlier = result
        strict = bool(
            np.all(nmse <= ref_errors + 1e-12) and outlier["error"] <= cap + ERROR_TOL
        )
        protected = all(
            not yes or checks[i][key]
            for i, m in before.items()
            for key, yes in m.items()
        )
        gains = any(
            yes and not before[i][key]
            for i, m in checks.items()
            for key, yes in m.items()
        )
        admissible = bool(strict and protected and gains)
        candidate_rank = calibration._rank(checks, nmse)
        rec.update(
            whole_meal_matches=candidate_rank[0],
            passed_checks=candidate_rank[1],
            target_nmse=dict(zip(TARGETS, nmse.tolist(), strict=True)),
            worst_insulin=outlier,
            strict_source_guards=strict,
            checks_preserved=protected,
            checks_gained=gains,
            admitted=admissible,
        )
        if admissible and candidate_rank > rank:
            best, best_result, rank = trial, result, candidate_rank
        failed = {
            i
            for i, row in enumerate(data.rows)
            if not all(checks.get(row["trajectory_id"], {}).values())
        }
        ins = corrected[:, :: f.substeps]
        added = _envelope(problem, ins, data.obs_i, cap, knots)
        added += problem.cut(ins, failed)
        if not added:
            break
    info = {
        "fixed_coefficients": not nested,
        "input_interaction_coefficients": 3 if nested else 0,
        "gauss_newton_solves": 1,
        "projection_iterations": nit,
        "conditional_disposal_solves": solves,
        "rounds": trace,
    }
    return best, best_result, info


def fit(original_local_endpoint, rows):
    """Retain only physical trajectories improving the source's fit check counts."""
    old = original_local_endpoint
    data = _Cohort.build(old, rows)
    source = data.metrics([local.predict(old, row) for row in rows])
    fixed, best, history = _branch(old, data, False, source, old, source)
    result, branches = fixed, {"fixed96": history}
    if not all(all(v.values()) for v in best[0].values()) and np.any(
        data.sys.forcing.infusion * data.gate > 0
    ):
        result, best, buf = _branch(old, data, True, source, fixed, best)
        branches["meal_infusion"] = buf
    still_fixed = "meal_infusion_coefficients" not in result
    if not still_fixed:
        result = result | {
            "fixed96_coefficients": {k: fixed[k] for k in ("alpha", "beta")}
        }
    out = {
        "protocol": "t2-meal-whole-curve-guard-1",
        "selected_changes": result is not old,
        "selected_family": "fixed96" if still_fixed else "meal_infusion",
        "source_worst_insulin": source[2],
        "selected_worst_insulin": best[2],
        "source_fit_nmse": dict(zip(TARGETS, source[1].tolist(), strict=True)),
        "selected_fit_nmse": dict(zip(TARGETS, best[1].tolist(), strict=True)),
        "original_fit_checks": source[0],
        "selected_fit_checks": best[0],
        "branch_round_cap": ROUND_CAP,
        "branch_iteration_cap": ITERATION_CAP,
        "gauss_newton_ridge": GAUSS_NEWTON_RIDGE,
        "branches": branches,
    }
    return result | {"curve_guard_audit": out}
