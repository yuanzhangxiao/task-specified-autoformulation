"""Calibrate a frozen T2 meal-response law to training levels and turning points."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize
from scipy.signal import find_peaks

from scripts import t2_meal_local_response as local
from scripts import t2_meal_shape_audit as audit

MAXITER = 150
MAX_ROUNDS = 8
FEASIBILITY_TOL = 2e-7
# Leave numerical headroom inside the reporting tolerance (5 pmol/L).
LATE_MARGIN = audit.ABSOLUTE_INSULIN - 0.02
PROMINENCE_MARGIN = audit.PROMINENCE + 0.4


@dataclass
class _Problem:
    """Reparameterize the fit around the existing solution in its ridge metric."""

    base: np.ndarray
    raw: np.ndarray
    basis: np.ndarray
    a: list[np.ndarray] = field(default_factory=list)
    b: list[float] = field(default_factory=list)
    kinds: Counter = field(default_factory=Counter)
    segments: list = field(default_factory=list)
    physical: list = field(default_factory=list)
    protected_knots: set = field(default_factory=set)
    cuts: set = field(default_factory=set)

    def active(self, z):
        pre = self.raw + self.basis @ z
        ins = self.base * np.exp(np.clip(pre, -3, 3))
        return ins, (np.abs(pre) < 3)

    def add(self, a, b, name):
        self.a.append(a)
        self.b.append(float(b))
        self.kinds[name] += 1

    def knot(self, e, i):
        if (e, i) not in self.protected_knots:
            v, raw = self.basis[e, i], self.raw[e, i]
            self.add(v, 3 - raw, "clip")
            self.add(-v, 3 + raw, "clip")
            self.protected_knots.add((e, i))

    def level(self, e, i, lo, hi, kind):
        self.knot(e, i)
        x, raw = self.basis[e, i], self.raw[e, i]
        logp = np.log(self.base[e, i]) + raw
        self.add(x, np.log(hi) - logp, kind)
        if lo > 0:
            self.add(-x, logp - np.log(lo), kind)

    def ratio(self, e, high, low, ratio, kind):
        self.knot(e, high)
        self.knot(e, low)
        logp = np.log(self.base[e]) + self.raw[e]
        self.add(
            self.basis[e, low] - self.basis[e, high],
            logp[high] - logp[low] - np.log(ratio),
            kind,
        )

    def observations(self, e: int, row: dict, y: np.ndarray):
        rate = np.asarray(row["inputs"][local.hist.sequence.base.MEAL])
        active = np.flatnonzero(rate > 0)
        if not len(active):
            return
        first = max(0, int(active[0]) - 1)
        t = np.asarray(row["time"])
        last = len(t) - 1
        self.level(e, last, y[-1] - LATE_MARGIN, y[-1] + LATE_MARGIN, "endpoint")
        if t[-1] - t[first] >= 60:
            target = t[-1] - 60
            hi = int(np.searchsorted(t, target))
            lo = max(0, hi - 1)
            frac = (target - t[lo]) / (t[hi] - t[lo]) if hi != lo else 1
            delta = y[-1] - np.interp(target, t, y)
            self.physical.append(
                (e, last, lo, hi, frac, delta - LATE_MARGIN, delta + LATE_MARGIN)
            )
            self.kinds["final_hour_change"] += 1

        dominant = first + int(np.argmax(y[first:]))
        rise = y[dominant] - y[first]
        margin = 0.95 * max(audit.ABSOLUTE_INSULIN, audit.RISE_FRACTION * abs(rise))
        # The first meal begins at a fixed, unedited insulin level.
        baseline = self.base[e, first] * np.exp(np.clip(self.raw[e, first], -3, 3))
        self.level(
            e, dominant, baseline + rise - margin, baseline + rise + margin, "rise"
        )
        peaks = find_peaks(y[first:], prominence=audit.PROMINENCE)[0] + first
        valleys = find_peaks(-y[first:], prominence=audit.PROMINENCE)[0] + first
        points = np.unique([first, *peaks, *valleys, last])
        for a, b in pairwise(points):
            inc = y[b] > y[a]
            self.segments.append((e, a, b, inc))
            high, low = (b, a) if inc else (a, b)
            if high in peaks and low in valleys:
                self.physical.append((e, high, low, low, 1, PROMINENCE_MARGIN, np.inf))
                self.kinds["prominence"] += 1
            if high in peaks and y[high] > y[low]:
                bracket = t[high] + (-1 if high == b else 1) * audit.TIMING_MIN
                edge = int(np.clip(np.searchsorted(t, bracket), a, b))
                if edge != high and y[high] > y[edge]:
                    self.ratio(e, high, edge, 1.00005, "peak_bracket")
            if low in valleys:
                bracket = t[low] + (-1 if low == b else 1) * audit.TIMING_MIN
                edge = int(np.clip(np.searchsorted(t, bracket), a, b))
                if edge != low and y[edge] > y[low]:
                    self.ratio(e, edge, low, 1.00005, "valley_bracket")
        for p in peaks:
            if p != dominant and y[dominant] > 1.003 * y[p]:
                self.ratio(e, dominant, p, 1.003, "dominant_peak")

    def cut(self, p: np.ndarray, failed: set[int]) -> int:
        """Constrain one worst unsupported reversal per affected observed segment."""
        count = 0
        for e, first, last, increase in self.segments:
            if e not in failed:
                continue
            ix = np.arange(first, last + 1)
            if not increase:
                ix = ix[::-1]
            v = p[e, ix]
            dip = np.maximum.accumulate(v) - v
            for j in np.argsort(dip)[::-1]:
                if dip[j] < 2:
                    break
                high, low = int(ix[np.argmax(v[: j + 1])]), int(ix[j])
                if (e, high, low) in self.cuts or high == low:
                    continue
                # Permit a small local reversal, equivalent to 1.5 pmol/L
                # at the witnessed high level in this iteration.
                ratio = 1 - 1.5 / p[e, high]
                if ratio > 0:
                    self.ratio(e, low, high, ratio, "unsupported_reversal")
                    self.cuts.add((e, high, low))
                    count += 1
                    break
        return count

    def solve(self, z, budget):
        mat = np.asarray(self.a)
        b = np.asarray(self.b)
        lengths = np.linalg.norm(mat, axis=1)
        active = lengths > 1e-10
        if np.any(b[~active] < -FEASIBILITY_TOL):
            return z, 0, None, None, "Infeasible fixed initial value"
        cons = []
        if np.any(active):
            cons.append(
                LinearConstraint(
                    mat[active] / lengths[active, None],
                    -np.inf,
                    b[active] / lengths[active],
                )
            )
        if self.physical:
            e, h, lo, hi = np.asarray([r[:4] for r in self.physical]).T
            w, lower, upper = np.asarray([r[4:] for r in self.physical]).T

            def changes(z):
                p, _ = self.active(z)
                return p[e, h] - (1 - w) * p[e, lo] - w * p[e, hi]

            def jac(z):
                p, inside = self.active(z)
                d = p * inside
                return (
                    (d[e, h])[:, None] * self.basis[e, h]
                    - ((1 - w) * d[e, lo])[:, None] * self.basis[e, lo]
                    - (w * d[e, hi])[:, None] * self.basis[e, hi]
                )

            cons.append(NonlinearConstraint(changes, lower, upper, jac=jac))
        result = minimize(
            lambda x: (0.5 * (x @ x), x),
            z,
            jac=True,
            method="SLSQP",
            constraints=cons,
            options={"maxiter": budget, "ftol": 1e-9},
        )
        z = result.x
        lv = float(max(0, np.max(mat @ z - b)))
        pv = 0.0
        if self.physical:
            v = changes(z)
            pv = float(max(0, np.max(lower - v), np.max(v - upper)))
        return z, int(result.nit), lv, pv, str(result.message)


def _score(model, rows, variances, *, sequence=False):
    checks, errors = {}, []
    for row in rows:
        p = (
            local.hist.sequence.predict(model, row)
            if sequence
            else local.predict(model, row)
        )
        e = audit.shape_event(
            row["time"],
            row["inputs"][local.hist.sequence.base.MEAL],
            row["targets"],
            p,
            variances,
        )
        if e["meal_count"]:
            obs, pred = (e["prominent_peaks"][k] for k in ("observed", "forecast"))
            checks[row["trajectory_id"]] = dict(e["checks"]) | {
                "all_prominent_peaks": len(obs) == len(pred)
                and all(
                    abs(a - b) <= audit.TIMING_MIN
                    for a, b in zip(obs, pred, strict=True)
                )
            }
        errors.append([e["target_nmse"][n] for n in audit.TARGETS])
    return checks, np.mean(errors, axis=0)


def _rank(checks, nmse):
    return (
        sum(all(v.values()) for v in checks.values()),
        sum(sum(v.values()) for v in checks.values()),
        -float(np.mean(nmse)),
    )


def fit(original_local_endpoint: dict, rows: list[dict]) -> dict:
    """Retain a coefficient change only after verifying the training rollouts."""
    old = original_local_endpoint
    ids = [r["trajectory_id"] for r in rows]
    ref = old["reference"]
    if (
        old["size"] != 96
        or not ids
        or not all(i.startswith("train_") for i in ids)
        or len(ids) != len(set(ids))
        or set(ids) != set(old["fit_ids"])
        or set(ids) != set(ref["parent"]["fit_ids"])
    ):
        raise ValueError("Require a fixed size-96 model and its exact training cohort")
    sys, x, gate = local.coordinates(ref, rows)
    f = sys.forcing
    scales = ref["parent"]["scales"]
    variances = {k: v**2 for k, v in scales.items()}
    K = local.basis(
        x, gate, np.array(old["centers"]), np.array(old["scale"]), old["width"]
    )
    dense = local._lag_basis(K, f.dt)
    R = dense[:, :: f.substeps]
    nominal = local._base_i(sys)
    ins, u = (
        np.stack([local.hist.sequence.base.ode._vector(r, "targets", n) for r in rows])
        for n in ("I", "U")
    )
    if np.min(ins) <= 0 or np.min(nominal) <= 0:
        raise ValueError("Require positive measured and parent insulin")
    source = np.asarray(old["alpha"])
    w = np.maximum(0.15, ins[:, 1:] / scales["I"])
    design = (R[:, 1:] * w[..., None]).reshape(-1, len(source))
    gram = design.T @ design / len(design) + np.eye(len(source)) * local.RIDGE
    chol = cholesky(gram, lower=True)
    whitened = solve_triangular(
        chol, R.reshape(-1, len(source)).T, lower=True
    ).T.reshape(R.shape)
    problem = _Problem(nominal[:, :: f.substeps], R @ source, whitened)
    for i, row in enumerate(rows):
        problem.observations(i, row, ins[i])
    original, original_nmse = _score(old, rows, variances)
    parent_nmse = _score(ref, rows, variances, sequence=True)[1]
    best, best_checks, best_nmse = old, original, original_nmse
    z = np.zeros(len(source))
    trials = []
    iterations, solves = 0, 0
    best_round = None
    for k in range(MAX_ROUNDS):
        if (
            not problem.a
            or iterations >= MAXITER
            or all(all(v.values()) for v in best_checks.values())
        ):
            break
        z, nit, lv, pv, status = problem.solve(z, MAXITER - iterations)
        iterations += nit
        ok = lv is not None and lv <= FEASIBILITY_TOL and pv <= FEASIBILITY_TOL
        rec = {
            "round": k + 1,
            "solver_status": status,
            "iterations": nit,
            "feasible": bool(ok),
            "max_log_violation": lv,
            "max_concentration_violation": pv,
            "constraints_by_kind": dict(problem.kinds),
            "squared_ridge_distance": float(z @ z),
        }
        trials.append(rec)
        if not ok:
            break
        a = source + solve_triangular(chol.T, z)
        corrected_i = nominal * np.exp(np.clip(dense @ a, -3, 3))
        resid = (
            u - (f.uii + local._disposal(sys, corrected_i))[:, :: f.substeps]
        ) / sys.disposal_scale
        b = local._ridge(
            K[:, :: f.substeps][:, 1:], resid[:, 1:], np.ones_like(resid[:, 1:])
        )
        solves += 1
        trial = old | {"alpha": a.tolist(), "beta": b.tolist()}
        checks, nmse = _score(trial, rows, variances)
        preserved = all(
            not v or checks[i][n] for i, c in original.items() for n, v in c.items()
        )
        gained = any(
            v and not original[i][n] for i, c in checks.items() for n, v in c.items()
        )
        qualified = bool(preserved and gained and np.all(nmse <= parent_nmse + 1e-12))
        rec.update(
            matched_events=_rank(checks, nmse)[0],
            registered_checklist_matches=sum(
                all(value for name, value in m.items() if name != "all_prominent_peaks")
                for m in checks.values()
            ),
            true_checks=_rank(checks, nmse)[1],
            preserved=preserved,
            gained=gained,
            admitted=qualified,
            target_nmse=dict(zip(audit.TARGETS, nmse.tolist(), strict=True)),
        )
        if qualified and _rank(checks, nmse) > _rank(best_checks, best_nmse):
            best, best_checks, best_nmse, best_round = trial, checks, nmse, k + 1
        failed = {
            i
            for i, name in enumerate(ids)
            if name in checks and not all(checks[name].values())
        }
        if not failed or not problem.cut(corrected_i[:, :: f.substeps], failed):
            break
    record = {
        "protocol": "t2-meal-training-constraint-projection-1",
        "selected_changes": best_round is not None,
        "selected_round": best_round,
        "projection_iterations": iterations,
        "max_projection_iterations": MAXITER,
        "max_rounds": MAX_ROUNDS,
        "additional_disposal_solves": solves,
        "rounds": trials,
        "original_fit_checks": original,
        "selected_fit_checks": best_checks,
        "original_fit_nmse": dict(
            zip(audit.TARGETS, original_nmse.tolist(), strict=True)
        ),
        "selected_fit_nmse": dict(zip(audit.TARGETS, best_nmse.tolist(), strict=True)),
        "sequence_fit_nmse": dict(
            zip(audit.TARGETS, parent_nmse.tolist(), strict=True)
        ),
    }
    return best | {"constraint_audit": record}
