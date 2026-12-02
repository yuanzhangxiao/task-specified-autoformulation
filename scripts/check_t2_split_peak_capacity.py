"""Profile two insulin gains against two split meals with measured plasma glucose."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from autoformalism.fitting.public_fitting import content_sha256
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts import check_t2_peak_revision_glucose_input as conditional
from scripts import run_t2_meal_peak_revision as study

EVENTS = ("train_009", "train_010")
TAU_I = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 180.0)
TAU_S = (1.0, *TAU_I)
# Linear peak constraints are only sufficient search aids. The reported peak
# counts, timings and heights are measured from the complete trajectories.
SHIFTS = (None, -6.0, 0.0, 6.0)
DEFAULT = study.DEFAULT.parent / "t2-conditional-insulin-fit-v1"
lag = study.engine.base.ode._lag


def backgrounds(ep: dict, z0: float) -> list:
    """Vary the effective constant and EGP gain using the same physical bounds."""
    p = ep["parameters"]
    grid = [(p["i_offset"] + p["i_glucose"] * z0, p["i_egp"])]
    grid.extend(product((-6.0, -2.0, -0.6, 0.0, 2.0), (-4.0, -1.0, 0.0, 1.0)))
    return grid


def insulin_basis(ep, f, gp, tau_i, tau_s, effective, egp):
    """Return offset, meal and excess-glucose curves on the recorded grid."""
    if np.any(f.g0 != f.g0[0]):
        raise ValueError("Shared effective offset requires equal initial glucose")
    ref = ep["reference"]
    p = ep["parameters"]
    _, gs = ref["normalizers"]["Gp"]
    im, ins = ref["normalizers"]["I"]
    zero = np.zeros_like(f.i0)
    threshold = np.maximum(f.g0, ref["fasting_glucose"])[:, None]
    fast = ref["basal_level"] * np.exp(
        -np.maximum((ref["fasting_glucose"] - gp) / gs, 0)
    )
    h0 = im + ins * (effective + egp * f.egp + p["i_infusion"] * f.infusion)
    b = lag(np.maximum(fast, h0), f.i0, tau_i, f.dt)
    m = lag(f.meal, zero, np.exp(p["log_tau_meal"]), f.dt)
    g = lag(np.maximum(0, (gp - threshold) / gs), zero, tau_s, f.dt)
    columns = np.stack(
        (ins * lag(m, zero, tau_i, f.dt), ins * lag(g, zero, tau_i, f.dt)), axis=-1
    )
    return b[:, :: f.substeps], columns[:, :: f.substeps]


def landmark_rows(time: np.ndarray, observed: np.ndarray, peaks: list, shift: float):
    """Require the shifted peaks to exceed their shoulders and separating trough."""
    times = np.asarray(time)
    if len(peaks) != 2 or not peaks[0] < peaks[1]:
        raise ValueError("Require two ordered prominent peaks")
    first, last = (int(np.argmin(abs(times - p))) for p in peaks)
    valley = first + int(np.argmin(observed[first : last + 1]))
    rows = []
    for peak in peaks:
        center = int(np.argmin(abs(times - peak - shift)))
        for delta in (-10, 10):
            shoulder = int(np.argmin(abs(times - (peak + shift + delta))))
            rows.append((center, shoulder, 0.05))
        rows.append((center, valley, 10.0))
    return rows


def minimax(
    y: np.ndarray,
    b: np.ndarray,
    x: np.ndarray,
    tolerance: np.ndarray,
    effective: float,
    z0: float,
    spec: dict,
    anchors: list,
):
    """Minimize the largest scaled sample error over the bounded shared gains."""
    # i_offset = effective - i_glucose*z0, so its two bounds remain linear.
    _, off_lo, off_hi = spec["i_offset"]
    gains = [spec[k][1:] for k in ("i_meal", "i_glucose")]
    times = x.reshape((-1, 2))
    limits = np.broadcast_to(tolerance[:, None], y.shape).ravel()
    rhs = (y - b).ravel()
    A = [np.c_[times, -limits], np.c_[-times, -limits], [[0, -z0, 0], [0, z0, 0]]]
    B = [rhs, -rhs, [off_hi - effective, effective - off_lo]]
    for event, a, other, margin in anchors:
        A.append([np.r_[x[event, other] - x[event, a], 0.0]])
        B.append([b[event, a] - b[event, other] - margin])
    sol = linprog(
        [0, 0, 1],
        A_ub=np.vstack(A),
        b_ub=np.concatenate(B),
        bounds=[*gains, (0, None)],
        method="highs",
    )
    if sol.status == 2:
        return None
    if not sol.success:
        raise ValueError(f"Unexpected bounded LP status {sol.status}")
    return sol.x


def contents(y, truth, t, rows, tolerance):
    """Measure full peak lists, size errors, level errors and waveform error."""
    results = {}
    for row, (pred, obs, tol) in zip(
        rows, zip(y, truth, tolerance, strict=True), strict=True
    ):
        ev = row["trajectory_id"]
        meal = row["inputs"][study.engine.base.ode.MEAL]
        gp = np.asarray(row["targets"]["Gp"], dtype=float)
        a, p = (conditional.features(t, meal, gp, v) for v in (obs, pred))
        peaks = a["peak_times_min"]
        predicted = p["peak_times_min"]
        match = len(peaks) == len(predicted) and all(
            abs(left - right) <= 10
            for left, right in zip(peaks, predicted, strict=True)
        )
        size = bool(
            match
            and all(
                abs(np.interp(left, t, obs) - np.interp(right, t, pred)) <= tol
                for left, right in zip(peaks, predicted, strict=True)
            )
        )
        results[ev] = {
            "observed": peaks,
            "forecast": predicted,
            "timing": match,
            "both_heights": size,
            "height_tolerance": float(tol),
            "max_abs_error": float(np.max(abs(pred - obs))),
            "rmse": float(np.sqrt(np.mean((pred - obs) ** 2))),
        }
    return results


def _rank(record):
    metrics = list(record["events"].values())
    return (
        -sum(m["timing"] for m in metrics),
        -sum(m["both_heights"] for m in metrics),
        max(m["max_abs_error"] / m["height_tolerance"] for m in metrics),
    )


def _profile(tau_i, tau_s_grid, fit, rows, f, gp, t, obs):
    ref, p = fit["reference"], fit["parameters"]
    gm, gs = ref["normalizers"]["Gp"]
    z0 = (f.g0[0] - gm) / gs
    spec = study.engine.base.parameter_spec("secretion")
    tolerance = np.maximum(5, 0.10 * (obs.max(axis=1) - obs[:, 0]))
    peaks = [conditional.shapes.peaks(t, y, 0) for y in obs]
    fixed = {
        shift: [
            (ev, *r)
            for ev, (y, ps) in enumerate(zip(obs, peaks, strict=True))
            for r in landmark_rows(t, y, ps, shift)
        ]
        if shift is not None
        else []
        for shift in SHIFTS
    }
    best, by_curve, valid, total, n_joint, n_heights = None, None, 0, 0, 0, 0
    for tau_s, (effective, egp) in product(tau_s_grid, backgrounds(fit, z0)):
        b, x = insulin_basis(fit, f, gp, tau_i, tau_s, effective, egp)
        for shift, anchors in fixed.items():
            total += 1
            sol = minimax(obs, b, x, tolerance, effective, z0, spec, anchors)
            if sol is None:
                continue
            valid += 1
            m, g, _ = sol
            y = b + x @ sol[:2]
            results = contents(y, obs, t, rows, tolerance)
            rec = {
                "events": results,
                "shift": shift,
                "parameters": p
                | {
                    "i_meal": float(m),
                    "i_glucose": float(g),
                    "i_offset": float(effective - z0 * g),
                    "i_egp": float(egp),
                    "log_tau_insulin": float(np.log(tau_i)),
                    "log_tau_delay": float(np.log(tau_s)),
                },
            }
            rank = _rank(rec)
            n_joint += int(rank[0] == -2)
            n_heights += int(rank[1] == -2)
            if best is None or rank < _rank(best):
                best = rec
            if by_curve is None or rank[2] < _rank(by_curve)[2]:
                by_curve = rec
    return {
        "best": best,
        "best_curve": by_curve,
        "attempts": total,
        "feasible": valid,
        "both_timings": n_joint,
        "both_heights": n_heights,
    }


def run(root: Path, source: Path = study.DEFAULT):
    """Audit two original fitting schedules with one shared, domain-bounded vector."""
    fitpath = source / "fits/fold0/secretion_routed.json"
    rec = sealed_read(fitpath)
    ep = rec["value"]
    split = sealed_read(source / "decisions/fold0.json")
    choices = sealed_read(source / "choices.json")
    if (
        choices["decisions"]["fold0"] != split["artifact_sha256"]
        or split["endpoints"]["secretion_routed"] != rec["artifact_sha256"]
        or ep["mode"] != "routed"
        or ep["family"] != "secretion"
        or not set(EVENTS) <= set(split["fit_ids"])
        or sorted(ep["fit_ids"]) != split["fit_ids"]
    ):
        raise ValueError("Changed fitting-cohort endpoint")
    cohort = study.primary.prior.base.load_rows()
    rows = [cohort[i] for i in EVENTS]
    identity = {
        "source": rec["artifact_sha256"],
        "choices": choices["artifact_sha256"],
        "rows": content_sha256(rows),
        "code": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    ref = ep["reference"]
    f = study.engine.base._forcing(ref, rows, ref["substeps"])
    t = np.asarray(rows[0]["time"])
    dense = np.linspace(t[0], t[-1], f.meal.shape[1])
    gp = np.array([np.interp(dense, t, r["targets"]["Gp"]) for r in rows])
    obs = np.array([r["targets"]["I"] for r in rows])
    tol = np.maximum(5, 0.1 * (obs.max(axis=1) - obs[:, 0]))
    tau_is = sorted({*TAU_I, float(np.exp(ep["parameters"]["log_tau_insulin"]))})
    tau_ss = sorted({*TAU_S, float(np.exp(ep["parameters"]["log_tau_delay"]))})
    shards = [
        study.primary.prior.cached(
            root / "capacity-profiles" / f"tau-{i:02d}.json",
            identity | {"tau_i": tau_i},
            lambda tau_i=tau_i: _profile(tau_i, tau_ss, ep, rows, f, gp, t, obs),
        )["value"]
        for i, tau_i in enumerate(tau_is)
    ]
    out = {}
    for key, score in (("best", _rank), ("best_curve", lambda r: _rank(r)[2])):
        result = min((r[key] for r in shards if r[key] is not None), key=score)
        ep2 = ep | {"parameters": result["parameters"]}
        study.engine.prior.prior._parameters(ep2)
        native = conditional.conditional_insulin(ep2, f, gp)[:, :: f.substeps]
        check = contents(native, obs, t, rows, tol)
        for ev, saved in result["events"].items():
            for k in ("observed", "forecast", "timing", "both_heights"):
                if check[ev][k] != saved[k]:
                    raise ValueError(
                        "Exact insulin equation disagrees with LP forecast"
                    )
            for k in ("rmse", "max_abs_error"):
                np.testing.assert_allclose(
                    check[ev][k], saved[k], rtol=1e-10, atol=1e-8
                )
        out[key] = result
    return sealed_write(
        root / "capacity.json",
        identity
        | out
        | {
            "events": list(EVENTS),
            "tau_i": tau_is,
            "tau_s": tau_ss,
            "shifts": list(SHIFTS),
            "backgrounds": len(
                backgrounds(
                    ep,
                    (f.g0[0] - ref["normalizers"]["Gp"][0])
                    / ref["normalizers"]["Gp"][1],
                )
            ),
            "counts": {
                k: sum(r[k] for r in shards)
                for k in ("attempts", "feasible", "both_timings", "both_heights")
            },
            "purpose": "Two fitting meals, one shared insulin equation.",
            "used_for_selection": False,
            "other_events_scored": False,
            "refitted": True,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--source", type=Path, default=study.DEFAULT)
    args = parser.parse_args()
    print(run(args.root, args.source)["counts"])
