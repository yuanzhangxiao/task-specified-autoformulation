"""Search the same routed insulin equation for simultaneous peak and recovery fits."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, linprog
from scipy.signal import find_peaks
from scipy.stats import qmc

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import refine_t2_split_peak_capacity as refine

grid = refine.grid
NAMES = ("log_tau_insulin", "log_tau_delay", "i_offset", "i_egp", "i_meal", "i_glucose")
DEFAULT = grid.DEFAULT.parent / "t2-peak-recovery-fit-v1"


def recovery_features(t, curves):
    """Extract final levels and final-hour changes along the last time axis."""
    if t[-1] - t[0] < 60 or np.any(np.diff(t) <= 0):
        raise ValueError("Require at least one hour on an increasing time grid")
    start = t[-1] - 60
    idx = np.searchsorted(t, start, side="right") - 1
    weight = (start - t[idx]) / (t[idx + 1] - t[idx])
    before = (1 - weight) * curves[..., idx] + weight * curves[..., idx + 1]
    return np.stack((curves[..., -1], curves[..., -1] - before), axis=-1)


def recovery_lp(t, b, x, truth, observed_peaks, tolerance, effective, z0, spec):
    """Fit two gains with hard recovery constraints and bounded peak-window deficits.

    A feasible peak must reach the lower height limit somewhere within its timing
    window. Separate maxima of each nonnegative gain column give a necessary
    linear inequality; satisfying it need not produce a local maximum.
    """
    target = recovery_features(t, truth) - recovery_features(t, b)
    design = np.moveaxis(recovery_features(t, x.swapaxes(1, 2)), 1, -1).reshape(-1, 2)
    target = target.ravel()
    off_lo, off_hi = spec["i_offset"][1:]
    A = [[0, -z0, 0], [0, z0, 0]]
    B = [off_hi - effective, effective - off_lo]
    for row, rhs in zip(design, target, strict=True):
        A.extend(([*row, 0], [*(-row), 0]))
        B.extend((rhs + 5, 5 - rhs))
    for k, peaks in enumerate(observed_peaks):
        for peak in peaks:
            mask = abs(t - peak) <= 10
            lower = np.interp(peak, t, truth[k]) - tolerance[k]
            A.append([*(-x[k, mask].max(axis=0)), -tolerance[k]])
            B.append(b[k, mask].max() - lower)
    gains = [spec[name][1:] for name in ("i_meal", "i_glucose")]
    solution = linprog([0, 0, 1], A_ub=A, b_ub=B, bounds=[*gains, (0, None)])
    if solution.status == 2:
        return None
    if not solution.success:
        raise ValueError(f"Unexpected LP termination {solution.message}")
    return solution.x


class Experiment:
    """Two measured-glucose fitting schedules, with the published scoring windows."""

    def __init__(self, fit, rows):
        self.fit, self.rows = fit, rows
        ref = fit["reference"]
        self.f = grid.study.engine.base._forcing(ref, rows, ref["substeps"])
        self.t = np.array(rows[0]["time"], dtype=float)
        ts = np.linspace(self.t[0], self.t[-1], self.f.meal.shape[1])
        self.gp = np.stack([np.interp(ts, self.t, r["targets"]["Gp"]) for r in rows])
        gm, gs = ref["normalizers"]["Gp"]
        self.z0 = (self.f.g0[0] - gm) / gs
        self.y = np.array([r["targets"]["I"] for r in rows])
        self.onsets, self.peaks, self.heights, self.tolerance = [], [], [], []
        for row, y in zip(rows, self.y, strict=True):
            w = grid.conditional.trial.engine.prior.scores.first_meal_window(
                self.t, row["inputs"][grid.study.engine.base.ode.MEAL]
            )
            onset = int(np.searchsorted(self.t, w["onset"]))
            peaks, _ = find_peaks(y[onset:], prominence=10)
            peaks = peaks + onset
            if len(peaks) != 2 or y[peaks[0]] != max(y[onset:]):
                raise ValueError(
                    "This diagnostic requires two peaks, the first dominant"
                )
            self.onsets.append(onset)
            self.peaks.append(peaks)
            self.heights.append(y[peaks])
            self.tolerance.append(max(5.0, 0.1 * (y.max() - y[onset])))
        self.peak_times = [self.t[p] for p in self.peaks]
        self.recovery = recovery_features(self.t, self.y)
        self.spec = grid.study.engine.base.parameter_spec("secretion")
        self.bounds = np.asarray([self.spec[k][1:] for k in NAMES])

    def basis(self, params):
        log_i, log_s, offset, egp, _, glucose = params
        return grid.insulin_basis(
            self.fit,
            self.f,
            self.gp,
            np.exp(log_i),
            np.exp(log_s),
            offset + self.z0 * glucose,
            egp,
        )

    def vector(self, p):
        return np.array([p[k] for k in NAMES])

    def parameters(self, vec):
        return self.fit["parameters"] | dict(zip(NAMES, vec.tolist(), strict=True))

    def violations(self, y, penalize_extras=True):
        """Score peak prominence and shape, recovery and whole-curve RMSE."""
        peak_err = 0.0
        for i, pred in enumerate(y):
            onset = self.onsets[i]
            indices, props = find_peaks(pred[onset:], prominence=0.01)
            indices = indices + onset
            prominences = props["prominences"]
            mid = int(
                np.argmin(self.y[i, self.peaks[i][0] : self.peaks[i][1]])
                + self.peaks[i][0]
            )
            matched = []
            for peak, left, right in zip(
                self.peaks[i], (onset, mid), (mid, len(pred)), strict=True
            ):
                eligible = np.flatnonzero((indices >= left) & (indices < right))
                if len(eligible):
                    j = eligible[np.argmin(abs(indices[eligible] - peak))]
                    matched.append(int(indices[j]))
                    peak_err = max(peak_err, 2 - prominences[j] / 10)
                else:
                    matched.append(left + int(np.argmax(pred[left:right])))
                    peak_err = max(peak_err, 2.0)
            extra = ~np.isin(indices, matched)
            if penalize_extras:
                peak_err = max(peak_err, float(prominences[extra].max(initial=0)) / 10)
            pk = np.array(matched)
            timing = np.max(abs(self.t[pk] - self.peak_times[i])) / 10
            magnitude = np.max(abs(pred[pk] - self.heights[i])) / self.tolerance[i]
            dom = self.onsets[i] + np.argmax(pred[self.onsets[i] :])
            lag = abs(self.t[dom] - self.peak_times[i][0]) / 10
            peak_err = max(peak_err, timing, magnitude, lag)
        recovery = np.max(abs(recovery_features(self.t, y) - self.recovery)) / 5.0
        rmse = float(np.sqrt(np.mean((self.y - y) ** 2)))
        return peak_err, recovery, rmse


def profiles(exp, starts):
    """Search bounded backgrounds. The gain feasibility bound is exact per LP."""
    seed = np.array([exp.vector(p) for p in starts])
    # Sample both the neighborhood that previously produced peaks and the full box.
    full = qmc.Sobol(4, scramble=True, seed=171).random_base2(9)
    local = qmc.Sobol(4, scramble=True, seed=172).random_base2(10)
    box = exp.bounds[:4].copy()
    local_box = np.array([[np.log(2), np.log(40)], [0, np.log(48)], [-4, 1], [-3, 0.5]])
    vectors = [*seed]
    for sample, bounds in ((full, box), (local, local_box)):
        for a, b, effective, egp in qmc.scale(sample, *bounds.T):
            vectors.append([a, b, effective, egp, 0.0, 0.0])
    records = []
    impossible = 0
    for v in vectors:
        b, x = exp.basis(v)
        effective = v[2] + v[5] * exp.z0
        sol = recovery_lp(
            exp.t,
            b,
            x,
            exp.y,
            exp.peak_times,
            exp.tolerance,
            effective,
            exp.z0,
            exp.spec,
        )
        if sol is None:
            impossible += 1
            continue
        p = np.array([*v[:2], effective - exp.z0 * sol[1], v[3], *sol[:2]])
        pk, recovery, rmse = exp.violations(b + x @ sol[:2])
        records.append((float(sol[2]), max(pk, recovery), rmse, p.tolist()))
    return {
        "profiles": len(vectors),
        "infeasible_recovery": impossible,
        "recovery_feasible": len(records),
        "excluded_by_peak_bound": sum(r[0] > 1e-8 for r in records),
        "minimum_peak_shortfall_in_tolerances": min(
            (r[0] for r in records), default=None
        ),
        "starts": [r[-1] for r in sorted(records)[:12]],
    }


def search(exp, starts, mode, seed):
    """Compare bounded joint extrema/recovery fits, starting with archived vectors."""
    rng = np.random.default_rng(seed)
    bounds = exp.bounds
    lo, hi = bounds.T
    # Include broad coverage, local perturbations of informative feasible profiles
    # and the original unmodified vectors. All vectors lie inside the fitted box.
    n = 48
    pop = qmc.scale(qmc.LatinHypercube(len(lo), seed=seed).random(n), lo, hi)
    width = np.array([1.2, 1.3, 0.9, 0.9, 0.8, 0.5])
    for i in range(n - 8):
        p = starts[i % len(starts)]
        if i >= len(starts):
            p = p + rng.normal(size=len(p)) * width
        pop[i] = np.clip(p, lo, hi)

    def objective(vec):
        b, x = exp.basis(vec)
        pk, rec, rmse = exp.violations(b + x @ vec[-2:], mode != "paired")
        excess_pk, excess_rec = max(0, pk - 1), max(0, rec - 1)
        if mode == "paired":
            return 100 * (excess_pk + excess_rec) + 0.01 * rmse
        if mode == "peaks":
            return 1000 * excess_pk + rec + 0.00001 * rmse
        if mode == "recovery":
            return 1000 * excess_rec + pk + 0.0001 * rmse
        return (
            max(excess_pk, excess_rec) + 0.1 * (excess_pk + excess_rec) + 0.0001 * rmse
        )

    result = differential_evolution(
        objective,
        bounds,
        init=pop,
        seed=seed,
        maxiter=160,
        polish=False,
        tol=1e-5,
        atol=1e-8,
    )
    return {
        "parameters": exp.parameters(result.x),
        "evaluations": result.nfev,
        "objective": float(result.fun),
        "mode": mode,
        "seed": seed,
    }


def landmark_search(exp, starts, vary_meal):
    """Drive early secondary maxima below prominence threshold while preserving peaks.

    Within each of the two measured peak windows we choose the simulated maximum.
    Constraints on intervening and out-of-window levels guide the search even when
    a prominent extremum vanishes. The original peak detector decides acceptance.
    """
    from scipy.optimize import least_squares

    bounds = exp.bounds
    p = exp.fit["parameters"]
    if vary_meal:
        bounds = np.vstack((bounds, exp.spec["log_tau_meal"][1:]))
    truth = []
    for i, pk in enumerate(exp.peaks):
        left, right = zip(
            *[
                (
                    np.flatnonzero(abs(exp.t - exp.t[j]) <= 10)[0],
                    np.flatnonzero(abs(exp.t - exp.t[j]) <= 10)[-1],
                )
                for j in pk
            ],
            strict=True,
        )
        mid = int(pk[0] + np.argmin(exp.y[i, pk[0] : pk[1]]))
        truth.append((left, right, mid))

    def residual(v):
        ep = exp.fit
        if vary_meal:
            ep = ep | {"parameters": p | {"log_tau_meal": v[-1]}}
        li, ls, offset, egp, m, g = v[:6]
        b, x = grid.insulin_basis(
            ep, exp.f, exp.gp, np.exp(li), np.exp(ls), offset + exp.z0 * g, egp
        )
        y = b + x @ [m, g]
        errors = []
        for i, yi in enumerate(y):
            left, right, mid = truth[i]
            k, j = (
                lo + int(np.argmax(yi[lo : hi + 1]))
                for lo, hi in zip(left, right, strict=True)
            )
            # Small margins reduce sensitivity to integration step size.
            early = yi[exp.onsets[i] : left[0]]
            drop = np.max(np.maximum.accumulate(early) - early)
            errors.extend(
                [
                    max(0, drop - 9.8) / 10,
                    max(0, 10.2 - yi[j] + np.min(yi[k : j + 1])) / 10,
                    max(0, 10.2 - yi[j] + np.min(yi[j:])) / 10,
                    max(0, yi[j] - yi[k] + 0.15) / 10,
                ]
            )
            for ctr, low, high, start, end in zip(
                (k, j), left, right, (exp.onsets[i], mid), (mid, len(yi)), strict=True
            ):
                outsider = max(yi[start:low].max(), yi[high + 1 : end].max())
                errors.append(max(0, outsider - yi[ctr] + 0.02))
            errors.extend(
                np.maximum(
                    0, abs(yi[[k, j]] - exp.heights[i]) - exp.tolerance[i] + 0.03
                )
                / 10
            )
        errors.extend(
            np.maximum(
                0, abs(recovery_features(exp.t, y) - exp.recovery) - 4.95
            ).ravel()
            / 5
        )
        # Small dense residual selects useful descent directions on flat faces.
        return np.r_[errors, (y[:, ::5] - exp.y[:, ::5]).ravel() * 0.00001]

    # Search the smooth landscape too. These are shape constraints used only on
    # the fitting schedules, followed by the unchanged prominence detector.
    population = []
    rng = np.random.default_rng(310)
    width = np.array([0.6, 0.8, 0.6, 0.5, 0.4, 0.2] + ([0.3] if vary_meal else []))
    for i in range(64):
        v = starts[i % len(starts)]
        if vary_meal:
            v = np.r_[v, p["log_tau_meal"]]
        if i >= len(starts):
            v = np.clip(v + width * rng.normal(size=len(v)), *bounds.T)
        population.append(v)

    def error(v):
        return np.linalg.norm(residual(v))

    global_fit = differential_evolution(
        error, bounds, init=np.array(population), seed=310, maxiter=200, polish=False
    )
    candidates = []
    for v in [*starts, global_fit.x[:6]]:
        if vary_meal:
            v = (
                global_fit.x
                if np.array_equal(v, global_fit.x[:6])
                else np.r_[v, p["log_tau_meal"]]
            )
        opt = least_squares(residual, v, bounds=bounds.T, max_nfev=400)
        q = exp.parameters(opt.x[:6])
        if vary_meal:
            q |= {"log_tau_meal": opt.x[-1]}
        candidates.append(
            {
                "mode": "joint_landmarks",
                "parameters": q,
                "evaluations": opt.nfev,
                "objective": float(opt.cost),
            }
        )
    return {"candidates": candidates, "global_evaluations": global_fit.nfev}


def verdict(events):
    """Use actual recorded-grid maxima and require every test on both schedules."""
    checks = {}
    for key, m in events.items():
        lag = m["lag"]
        checks[key] = {
            "two_peaks_timed": m["timing"],
            "individual_heights": m["both_heights"],
            "dominant_lag": lag is not None and abs(lag - m["observed_lag"]) <= 10,
            "final_level": abs(m["endpoint_error"]) <= 5,
            "final_hour_change": abs(m["late_change_error"]) <= 5,
        }
    return checks


def evaluate(exp, result):
    """Reconstruct both native and fourfold-finer solver outputs using original RHS."""
    ep = exp.fit | {"parameters": result["parameters"]}
    grid.study.engine.prior.prior._parameters(ep)
    n = ep["reference"]["substeps"]
    native, native_curves = refine.audit(ep, exp.rows, n)
    fine, curves = refine.audit(ep, exp.rows, 4 * n)
    checks = {k: verdict(v) for k, v in (("native", native), ("fine", fine))}
    errors = {
        label: list(exp.violations(np.array([v["predicted"] for v in data.values()])))
        for label, data in (("native", native_curves), ("fine", curves))
    }
    return result | {
        "violations": errors,
        "fine_local_maxima": {
            k: [
                {
                    "time": c["time"][j],
                    "level": c["predicted"][j],
                    "prominence": float(prom),
                }
                for j, prom in zip(indices, props["prominences"], strict=True)
            ]
            for k, c in curves.items()
            for indices, props in [find_peaks(c["predicted"], prominence=0.1)]
        },
        "native": native,
        "fine": fine,
        "checks": checks,
        "curves": curves,
        "passes": all(
            all(c.values())
            for grid_checks in checks.values()
            for c in grid_checks.values()
        ),
    }


def early_peak_changes(exp, result):
    """Decompose each extra pre-peak decline on the fine integration grid."""
    p = result["parameters"]
    ref = exp.fit["reference"]
    f = grid.study.engine.base._forcing(ref, exp.rows, 4 * ref["substeps"])
    dense_t = np.linspace(exp.t[0], exp.t[-1], f.meal.shape[1])
    gp = np.array([np.interp(dense_t, exp.t, r["targets"]["Gp"]) for r in exp.rows])
    b, x = grid.insulin_basis(
        exp.fit | {"parameters": p},
        f,
        gp,
        np.exp(p["log_tau_insulin"]),
        np.exp(p["log_tau_delay"]),
        p["i_offset"] + p["i_glucose"] * exp.z0,
        p["i_egp"],
    )
    sources = {
        "background": b,
        "meal": x[..., 0] * p["i_meal"],
        "glucose": x[..., 1] * p["i_glucose"],
    }
    changes = {}
    for i, row in enumerate(exp.rows):
        ev = row["trajectory_id"]
        forecast = np.array(result["curves"][ev]["predicted"])
        np.testing.assert_allclose(
            sum(s[i] for s in sources.values()), forecast, rtol=2e-12, atol=1e-10
        )
        peaks, _ = find_peaks(forecast[exp.onsets[i] :], prominence=10)
        early = [
            j for j in peaks + exp.onsets[i] if exp.t[j] < exp.peak_times[i][0] - 10
        ]
        for a in early[:1]:
            troughs, _ = find_peaks(-forecast[a:])
            if not len(troughs):
                continue
            z = a + int(troughs[0])
            changes[ev] = {
                "peak_time": exp.t[a],
                "trough_time": exp.t[z],
                "predicted_levels": forecast[[a, z]].tolist(),
                "observed_levels": exp.y[i, [a, z]].tolist(),
                "predicted_change": forecast[z] - forecast[a],
                "observed_change": exp.y[i, z] - exp.y[i, a],
                "changes": {
                    k: values[i, z] - values[i, a] for k, values in sources.items()
                },
            }
    return changes


def rank(result):
    """Rank both resolutions by worst normalized feature error, then curve error."""
    scores = np.array(list(result["violations"].values()))
    return (
        not result["passes"],
        max(1.0, scores[:, :2].max()),
        np.maximum(0.0, scores[:, :2] - 1).sum(),
        scores[:, 2].mean(),
    )


def run(root, source=grid.study.DEFAULT, previous=grid.DEFAULT):
    rec = sealed_read(source / "fits/fold0/secretion_routed.json")
    first, refined = (
        sealed_read(previous / name)
        for name in ("capacity.json", "capacity-refined.json")
    )
    fit = rec["value"]
    cohort = grid.study.primary.prior.base.load_rows()
    rows = [cohort[k] for k in grid.EVENTS]
    if (
        first["source"] != rec["artifact_sha256"]
        or first["rows"] != content_sha256(rows)
        or refined["capacity"] != first["artifact_sha256"]
        or not set(grid.EVENTS) <= set(fit["fit_ids"])
    ):
        raise ValueError("Changed archived fit or diagnostic schedules")
    exp = Experiment(fit, rows)
    identity = {
        "source": rec["artifact_sha256"],
        "refined": refined["artifact_sha256"],
        "rows": first["rows"],
        "code": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    cache = root / "capacity-profiles" / identity["code"][:12]
    cached = grid.study.primary.prior.cached
    starts = [r["parameters"] for r in refined["arms"].values()]
    starts.extend(
        [
            first["best_curve"]["parameters"],
            first["best"]["parameters"],
            fit["parameters"],
        ]
    )
    profile = cached(cache / "linear.json", identity, lambda: profiles(exp, starts))[
        "value"
    ]
    init = np.array([*[exp.vector(p) for p in starts], *profile["starts"]])
    results = []
    for label, p in zip(
        ("archived_free", "archived_positive", "best_curve", "best_grid", "fold0"),
        starts,
        strict=True,
    ):
        results.append(
            evaluate(exp, {"mode": label, "parameters": p, "evaluations": 0})
        )
    for seed in (112, 113, 114):
        for mode in ("balanced", "peaks", "recovery", "paired"):
            value = cached(
                cache / f"{mode}-{seed}.json",
                identity | {"mode": mode, "seed": seed},
                lambda mode=mode, seed=seed: search(exp, init, mode, seed),
            )["value"]
            results.append(evaluate(exp, value))
    starts = [exp.vector(r["parameters"]) for r in results]
    for vary, label in ((False, "fixed"), (True, "released")):
        f = cached(
            cache / f"landmarks-{label}.json",
            identity | {"vary_meal": vary},
            lambda vary=vary: landmark_search(exp, starts, vary),
        )["value"]
        assessed = [evaluate(exp, r) for r in f["candidates"]]
        if vary:
            sensitivity = min(assessed, key=rank) | {
                "joint_passes": sum(r["passes"] for r in assessed),
                "starts": len(assessed),
                "total_evaluations": sum(r["evaluations"] for r in assessed)
                + f["global_evaluations"],
            }
        else:
            results.extend(assessed)
    best = min(results, key=rank)
    paired = [r for r in results if r["mode"] == "paired"]

    def paired_rank(r):
        v = exp.violations(
            np.array([c["predicted"] for c in r["curves"].values()]), False
        )
        return (max(1.0, v[0], v[1]), v[2])

    extra = dict(min(paired, key=paired_rank))
    extra["early_peak_changes"] = early_peak_changes(exp, extra)
    return sealed_write(
        root / "capacity.json",
        identity
        | {
            "protocol": "t2-split-peak-recovery-capacity-v1",
            "events": list(grid.EVENTS),
            "fixed_meal_time_minutes": float(np.exp(fit["parameters"]["log_tau_meal"])),
            "observed_glucose_input": True,
            "used_for_model_selection": False,
            "source_parameters": list(NAMES),
            "parameter_bounds": exp.bounds.tolist(),
            "recovery_lp": {k: v for k, v in profile.items() if k != "starts"},
            "best": best,
            "best_paired_with_extra": extra,
            "candidates": results,
            "released_meal_timescale_sensitivity": sensitivity,
            "joint_passes": sum(r["passes"] for r in results),
            "curve_grid_substeps": 4 * fit["reference"]["substeps"],
            "global_infeasibility_established": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    r = run(args.root)
    print({k: r[k] for k in ("events", "joint_passes", "recovery_lp")})
