"""Compare linear and saturating meal stimulation on two known split meals."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, least_squares, minimize
from scipy.signal import find_peaks

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import check_t2_peak_recovery_capacity as previous
from scripts import t2_saturating_meal_fit as model

DEFAULT = previous.DEFAULT.parent / "t2-saturating-meal-v1"
ARMS = ("linear", "saturating")
SEEDS = (215, 216, 217)
B_MAX = model.B_MAX
NAMES = previous.NAMES
grid = previous.grid


def drawdown(y: np.ndarray) -> float:
    """Largest decline from a preceding value within a specified interval."""
    return float(np.max(np.maximum.accumulate(y) - y))


class SplitMeal(previous.Experiment):
    """Preserve glucose, initialization, meal appearance and the two fitting events."""

    def __init__(self, fit: dict, rows: list[dict], substeps: int):
        ref = fit["reference"] | {"substeps": substeps}
        super().__init__(fit | {"reference": ref}, rows)
        self.drives = model.Drives.prepare(self.fit, self.f, self.gp)
        self.windows = [
            [np.flatnonzero(abs(self.t - time) <= 10) for time in event]
            for event in self.peak_times
        ]
        self.mid = [
            a + np.argmin(y[a : b + 1])
            for (a, b), y in zip(self.peaks, self.y, strict=True)
        ]

    def curve(self, vector: np.ndarray) -> np.ndarray:
        """Integrate the same insulin equation after optional positive saturation."""
        b = float(vector[6]) if len(vector) == 7 else 0.0
        ep = self.fit | {"parameters": self.parameters(vector[:6])}
        arm = "saturate_meal" if b else "linear"
        return self.drives.insulin(ep, self.f, arm, b)[:, :: self.f.substeps]

    def residuals(self, pred: np.ndarray) -> np.ndarray:
        """Give continuous guidance for preserving the two principal extrema.

        In the rising portion limit peak-to-trough drawdown; reverse the sign in
        the declining portion. This sufficient condition discourages an extra
        prominent peak even when a candidate maximum moves from sample to sample.
        Acceptance is determined independently from the actual peak detector.
        """
        errs = []
        for idx, y in enumerate(pred):
            left, right = self.windows[idx]
            i, j = (w[np.argmax(y[w])] for w in (left, right))
            v = i + np.argmin(y[i : j + 1])
            start = self.onsets[idx]
            # Work in insulin units even for the window constraints; the selected
            # maxima must surpass outside-window competitors and a shared trough.
            for loc, win, bounds in (
                (i, left, (start, self.mid[idx])),
                (j, right, (self.mid[idx], len(y))),
            ):
                a, z = bounds
                mask = np.arange(a, z)
                other = mask[(mask < win[0]) | (mask > win[-1])]
                errs.append(max(0.0, y[other].max() - y[loc] + 0.03))
            errs.extend(
                np.maximum(
                    0, abs(y[[i, j]] - self.heights[idx]) - self.tolerance[idx] + 0.08
                )
            )
            # Do not depend on which peak is higher until after enforcing both.
            errs.extend(
                [
                    max(0, 10.2 - y[i] + y[v]),
                    max(0, 10.2 - y[j] + y[v]),
                    max(0, 10.2 - y[j] + min(y[j:])),
                    max(0, y[j] - y[i] + 0.08),
                ]
            )
            for segment in (y[start : i + 1], -y[i : v + 1], y[v : j + 1], -y[j:]):
                errs.append(max(0, drawdown(segment) - 9.8))
        end = abs(previous.recovery_features(self.t, pred) - self.recovery)
        errs.extend(np.maximum(0, end.ravel() - 4.95))
        return np.r_[np.asarray(errs), (self.y - pred)[:, ::6].ravel() * 0.0003]


def required_margins(exp: SplitMeal, pred: np.ndarray) -> tuple[np.ndarray, float]:
    """Return the peak and recovery margins and the largest extra drawdown."""
    margins, drops = [], []
    for n, y in enumerate(pred):
        wa, wb = exp.windows[n]
        i, j = (int(w[np.argmax(y[w])]) for w in (wa, wb))
        v = i + int(np.argmin(y[i : j + 1]))
        onset, mid = exp.onsets[n], exp.mid[n]
        for k, w, left, right in ((i, wa, onset, mid), (j, wb, mid, len(y))):
            outside = max(y[left : w[0]].max(), y[w[-1] + 1 : right].max())
            margins.append(y[k] - outside - 0.002)
        margins.extend(exp.tolerance[n] - abs(y[[i, j]] - exp.heights[n]) - 0.02)
        margins.extend(
            [
                y[i] - y[j] - 0.005,
                y[i] - y[v] - 10.01,
                y[j] - y[v] - 10.01,
                y[j] - np.min(y[j:]) - 10.01,
            ]
        )
        for block in (y[onset : i + 1], -y[i : v + 1], y[v : j + 1], -y[j:]):
            drops.append(drawdown(block))
    margins.extend(
        (4.99 - abs(previous.recovery_features(exp.t, pred) - exp.recovery)).ravel()
    )
    return np.array(margins), max(drops)


def extra_prominence(exp: SplitMeal, pred: np.ndarray) -> float | None:
    """Return the largest extra prominence if required peaks and recovery pass."""
    if np.max(abs(previous.recovery_features(exp.t, pred) - exp.recovery)) > 5:
        return None
    max_extra = 0.0
    for e, y in enumerate(pred):
        onset = exp.onsets[e]
        indices, props = find_peaks(y[onset:], prominence=0)
        indices += onset
        heights = props["prominences"]
        dominant = onset + int(np.argmax(y[onset:]))
        if abs(exp.t[dominant] - exp.peak_times[e][0]) > 10:
            return None
        matches = []
        for tp, height in zip(exp.peak_times[e], exp.heights[e], strict=True):
            eligible = np.flatnonzero(
                (abs(exp.t[indices] - tp) <= 10)
                & (abs(y[indices] - height) <= exp.tolerance[e])
                & (heights >= 10)
            )
            if not len(eligible):
                return None
            matches.append(eligible[np.argmax(heights[eligible])])
        max_extra = max(
            max_extra,
            float(heights[~np.isin(np.arange(len(indices)), matches)].max(initial=0.0)),
        )
    return max_extra


def suppress(
    exp: SplitMeal, start: np.ndarray, arm: str, seed: int, budget: int
) -> dict:
    """Minimize the extra oscillation subject to retaining both observed peaks."""
    sat = arm == "saturating"
    bounds = np.vstack((exp.bounds, [0, B_MAX])) if sat else exp.bounds
    rng = np.random.default_rng(seed)
    used = successes = 0
    best_x, rank, last, saved = None, None, None, None

    class Limit(Exception):
        pass

    def observe(v):
        nonlocal used, best_x, rank, last, saved, successes
        if last is not None and np.array_equal(last, v):
            return saved
        if used >= budget:
            raise Limit
        y = exp.curve(v)
        used += 1
        rmse = float(np.sqrt(np.mean((y - exp.y) ** 2)))
        extra = extra_prominence(exp, y)
        if extra is not None:
            successes += int(extra < 10)
            trial = (extra >= 10, extra if extra >= 10 else rmse, rmse)
            if rank is None or trial < rank:
                rank, best_x = trial, v.copy()
        margins, drop = required_margins(exp, y)
        saved = (margins, drop + 0.0001 * rmse)
        last = v.copy()
        return saved

    x = np.r_[start, 0.0] if sat else start.copy()
    observe(x)
    if rank is None:
        raise ValueError(
            "Common initial vector must satisfy the two required peaks and recovery"
        )
    try:
        count = 0
        while used < budget:
            if count:
                x = best_x.copy()
                x[:6] += rng.normal(size=6) * [0.2, 0.35, 0.25, 0.15, 0.20, 0.08]
                if sat:
                    new_b = (
                        rng.uniform(0, B_MAX)
                        if count % 3 == 1
                        else max(0.0, x[6] + rng.normal())
                    )
                    x[4] *= (1 + new_b * exp.drives.meal.max()) / (
                        1 + x[6] * exp.drives.meal.max()
                    )
                    x[6] = new_b
            res = minimize(
                lambda v: observe(v)[1],
                np.clip(x, *bounds.T),
                method="SLSQP",
                bounds=bounds,
                constraints=[{"type": "ineq", "fun": lambda v: observe(v)[0]}],
                options={"maxiter": 110, "ftol": 1e-9},
            )
            observe(res.x)
            count += 1
    except Limit:
        pass
    return {
        "parameters": exp.parameters(best_x[:6]),
        "b": float(best_x[6]) if sat else 0.0,
        "objective": float(rank[1]),
        "passing_evaluations": successes,
        "evaluations": used,
        "iterations": count,
        "criterion": "suppress_extra_peak",
    }


def search(exp: SplitMeal, vectors: list, arm: str, seed: int, budget: int) -> dict:
    """Spend the same number of forward evaluations on each nested arm."""
    if arm not in ARMS or budget < 120:
        raise ValueError("Require a registered arm and at least 120 evaluations")
    sat = arm == "saturating"
    bounds = np.vstack((exp.bounds, [0, B_MAX])) if sat else exp.bounds
    lower, upper = bounds.T
    gen = np.random.default_rng(seed)
    starts = [np.r_[v, 0.0] if sat else v.copy() for v in vectors]
    incumbent, best = starts[0].copy(), np.inf
    used = passing = 0
    best_passing = None
    best_passing_rmse = np.inf

    class Limit(Exception):
        pass

    def residual(v):
        nonlocal used, incumbent, best, passing, best_passing, best_passing_rmse
        if used == budget:
            raise Limit
        used += 1
        y = exp.curve(v)
        r = exp.residuals(y)
        extra = extra_prominence(exp, y)
        if extra is not None and extra < 10.0:
            passing += 1
            rmse = float(np.sqrt(np.mean((y - exp.y) ** 2)))
            if rmse < best_passing_rmse:
                best_passing, best_passing_rmse = v.copy(), rmse
        value = float(r @ r)
        if value < best:
            incumbent, best = v.copy(), value
        return r

    # Run a fixed global phase first. Scale gains to preserve approximate
    # response near the peak meal appearance when initializing curvature.
    ref_m = float(np.max(exp.drives.meal))
    width = np.array([0.45, 0.7, 0.5, 0.4, 0.35, 0.2])
    population = []
    for i in range(40):
        v = vectors[i % len(vectors)].copy()
        perturb = gen.normal(size=6)
        b = 0.0 if i == 0 else B_MAX * (i % 9) / 8
        if i >= len(vectors):
            v = np.clip(v + width * perturb, *exp.bounds.T)
        if sat:
            v[4] *= 1 + b * ref_m
            v = np.r_[v, b]
        population.append(np.clip(v, lower, upper))
    gens = max(1, budget // (2 * len(population)) - 1)
    differential_evolution(
        lambda v: np.linalg.norm(residual(v)),
        bounds,
        init=np.array(population),
        rng=seed,
        maxiter=gens,
        polish=False,
        tol=0,
        atol=-1,
    )
    global_calls = used
    # Restart local least squares until the physical evaluation cap is reached,
    # counting all Jacobian differences and preserving the best feasible region.
    i = 0
    try:
        while used < budget:
            if i == 0:
                v = incumbent.copy()
            elif i <= len(starts):
                v = starts[i - 1].copy()
                if sat:
                    v[-1] = B_MAX * i / len(starts)
                    v[4] *= 1 + v[-1] * ref_m
            else:
                v = incumbent.copy()
                v[:6] += width * gen.normal(size=6)
                if sat:
                    v[6] += gen.normal(scale=2)
            v = np.clip(v, lower, upper)
            least_squares(residual, v, bounds=(lower, upper), max_nfev=150)
            i += 1
    except Limit:
        pass
    if best_passing is not None:
        incumbent = best_passing
        r = exp.residuals(exp.curve(incumbent))  # replay the selected fit
        best = float(r @ r)
    return {
        "passing_evaluations": passing,
        "parameters": exp.parameters(incumbent[:6]),
        "b": float(incumbent[6]) if sat else 0.0,
        "iterations": i,
        "objective": best,
        "global_calls": global_calls,
        "evaluations": used,
    }


def audit(exp: SplitMeal, fit: dict) -> tuple[dict, dict, dict]:
    """Score actual prominent peaks, levels and late changes on the observation grid."""
    v = exp.vector(fit["parameters"])
    pred = exp.curve(np.r_[v, fit["b"]])
    metrics, curves, maxima = {}, {}, {}
    for i, (row, y) in enumerate(zip(exp.rows, pred, strict=True)):
        k = row["trajectory_id"]
        metrics[k] = previous.refine.event_metrics(row, y)
        curves[k] = {
            "time": exp.t.tolist(),
            "observed": exp.y[i].tolist(),
            "predicted": y.tolist(),
        }
        indices, props = find_peaks(y[exp.onsets[i] :], prominence=0.1)
        indices += exp.onsets[i]
        maxima[k] = [
            {"time": float(exp.t[j]), "level": float(y[j]), "prominence": float(h)}
            for j, h in zip(indices, props["prominences"], strict=True)
        ]
    return metrics, curves, maxima


def run(root: Path, *, budget: int = 10000) -> dict:
    """Keep both conditional schedules out of nomination and fold-based selection."""
    rec = sealed_read(grid.study.DEFAULT / "fits/fold0/secretion_routed.json")
    archived = sealed_read(previous.DEFAULT / "capacity.json")
    cohort = grid.study.primary.prior.base.load_rows()
    rows = [cohort[k] for k in grid.EVENTS]
    if (
        rec["artifact_sha256"] != archived["source"]
        or content_sha256(rows) != archived["rows"]
    ):
        raise ValueError("Changed capacity reference or public schedules")
    ep = rec["value"]
    n = ep["reference"]["substeps"]
    native, fine = (SplitMeal(ep, rows, nn) for nn in (n, 4 * n))
    parent = archived["best_paired_with_extra"]
    par = parent["parameters"]
    initial = {"parameters": par, "b": 0.0, "objective": None}
    _, replay, _ = audit(fine, initial)
    for k in grid.EVENTS:
        np.testing.assert_allclose(
            replay[k]["predicted"],
            parent["curves"][k]["predicted"],
            rtol=1e-12,
            atol=1e-9,
        )
    identity = {
        "protocol": "t2-saturating-meal-capacity-v1",
        "source": archived["artifact_sha256"],
        "source_model": rec["artifact_sha256"],
        "events": list(grid.EVENTS),
        "row_digest": content_sha256(rows),
        "code": sha256(Path(__file__).read_bytes()).hexdigest(),
        "engine_code": sha256(Path(model.__file__).read_bytes()).hexdigest(),
        "evaluations_per_search_per_seed": budget,
        "budget_per_arm_per_seed": 2 * budget,
        "seeds": list(SEEDS),
        "curvature_bounds": [0, B_MAX],
        "used_for_model_selection": False,
        "measured_glucose_supplied": True,
    }
    vec = [
        native.vector(v["parameters"])
        for v in [
            parent,
            archived["best"],
            next(v for v in archived["candidates"] if v["mode"] == "archived_positive"),
        ]
    ]

    def assess(v):
        m, _, _ = audit(native, v)
        f, c, x = audit(fine, v)
        checks = {"native": previous.verdict(m), "fine": previous.verdict(f)}
        return v | {
            "native": m,
            "fine": f,
            "curves": c,
            "fine_maxima": x,
            "checks": checks,
            "joint_pass": all(
                all(v.values()) for e in checks.values() for v in e.values()
            ),
            "native_score": v["objective"],
        }

    records = {}
    for arm in ARMS:
        fits = []
        for seed in SEEDS:
            fit = grid.study.primary.prior.cached(
                root / "capacity-fits" / identity["code"][:12] / f"{arm}-{seed}.json",
                identity | {"arm": arm, "seed": seed},
                lambda arm=arm, seed=seed: search(native, vec, arm, seed, budget),
            )["value"]
            fits.append(assess(fit) | {"seed": seed, "criterion": "continuous_shape"})
            focused = grid.study.primary.prior.cached(
                root
                / "capacity-fits"
                / identity["code"][:12]
                / f"{arm}-preserve-{seed}.json",
                identity
                | {"arm": arm, "seed": seed, "criterion": "suppress_extra_peak"},
                lambda arm=arm, seed=seed: suppress(native, vec[0], arm, seed, budget),
            )["value"]
            fits.append(assess(focused) | {"seed": seed})

        def ranked(fit):
            curves = np.array([fit["curves"][i]["predicted"] for i in grid.EVENTS])
            extra = extra_prominence(fine, curves)
            rmse = float(np.sqrt(np.mean((curves - fine.y) ** 2)))
            return (
                not fit["joint_pass"],
                extra is None,
                rmse if fit["joint_pass"] or extra is None else extra,
                rmse,
            )

        best = min(fits, key=ranked)
        records[arm] = {
            "best": best,
            "fits": fits,
            "joint_passes": sum(f["joint_pass"] for f in fits),
            "passing_search_evaluations": sum(f["passing_evaluations"] for f in fits),
            "evaluations": sum(f["evaluations"] for f in fits),
        }
    return sealed_write(
        root / "capacity.json",
        identity | {"arms": records, "starting_vector": assess(initial)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--budget", type=int, default=10000)
    args = parser.parse_args()
    result = run(args.output, budget=args.budget)
    for a, v in result["arms"].items():
        print(a, v["joint_passes"], v["best"]["b"], v["best"]["objective"])
