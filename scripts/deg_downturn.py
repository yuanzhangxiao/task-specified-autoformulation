"""Adult incidence under two-type competition. Development fits precede US scoring."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import cumulative_simpson
from scipy.optimize import least_squares

from scripts import lifespan_seer as seer

COUNTS = Path("output/incidence-public-20261214/counts.tsv")
SEER = Path("output/incidence-lifespan-20261214/us/table-2.7.html")
OUT = Path("output/deg-study/c")
POWERS = {
    "fixed": (0,),
    "monotone": (0,),
    "turnover": (2, 4, 8),
    "detection": (2, 4, 8),
    "reversal": (2, 4, 8),
}
TAILS = (95, 90, 100)
STARTS = 8
STEPS = 4


def read_counts(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Translate age indices to 12 closed bands starting at 25 and one open band."""
    with path.open() as stream:
        rows = sorted(
            csv.DictReader(stream, delimiter="\t"), key=lambda r: int(r["age"])
        )
    if [int(row["age"]) for row in rows] != list(range(1, 19)):
        raise ValueError("Expected one row per CI5 age group")
    cases, exposure = np.array(
        [(float(r["cases"]), float(r["py"])) for r in rows[5:]]
    ).T
    check_counts(cases, exposure)
    return cases, exposure


def check_counts(cases: np.ndarray, exposure: np.ndarray) -> None:
    """Require positive counts and exposure in all 13 groups."""
    for a in (cases, exposure):
        if a.shape != (13,) or not np.isfinite(a).all() or np.any(a <= 0):
            raise ValueError("Need 13 finite positive values")
    if np.any(cases != np.floor(cases)):
        raise ValueError("Expected integer counts")


def average(grid_rates: np.ndarray, tail: int, steps: int) -> np.ndarray:
    """Simpson integration on equally spaced ages 0 to 100, exposure uniform by band."""
    if tail not in TAILS or steps <= 0 or steps % 2:
        raise ValueError("Need endpoint 90, 95 or 100 and even steps per year")
    if grid_rates.shape != (100 * steps + 1,):
        raise ValueError("Expected rates from 0 through 100")
    y = grid_rates[25 * steps : tail * steps + 1]
    # Equal-width 5-year means, then collapse all open-band pieces into one.
    pieces = (y[:-1:2] + 4 * y[1::2] + y[2::2]).reshape(-1, 5 * steps // 2)
    means = pieces.mean(axis=1) / 6
    return np.r_[means[:12], means[12:].mean()]


def bounds(model: str, power: int) -> dict[str, tuple[float, float]]:
    """A fixed inventory. The incidence scale is profiled out of every fit."""
    if type(power) is not int or power not in POWERS.get(model, ()):
        raise ValueError("Unsupported model or power")
    limits = {"log10_u": (-5.0, 0.0), "sigma": (0.1, 45.0)}
    if model != "fixed":
        limits.update(k=(1.0, 30.0), theta=(0.05, 0.55))
    if model == "reversal":
        limits["d"] = (0.0, 120.0)
    elif power:
        limits["c"] = (0.0, 5.0)
    return limits


def trajectory(
    model: str, power: int, params: dict, steps: int = STEPS
) -> dict[str, np.ndarray]:
    """Integrate odds z=p/(1-p) exactly up to smooth quadrature error."""
    bounds(model, power)
    t = np.linspace(0, 1, steps * 100 + 1)
    u = 10.0 ** params["log10_u"]
    s = np.full_like(t, params["sigma"])
    if model != "fixed":
        s *= np.tanh(params["k"] * (t - params["theta"]))
    if model == "reversal":
        s -= params["d"] * t**power
    r = np.ones_like(t)
    detect = np.ones_like(t)
    if model == "turnover":
        r = np.exp(-params["c"] * t**power)
    elif model == "detection":
        detect = np.exp(-params["c"] * t**power)
    # z' = ru + r(u+s)z. Integrating factors avoid an explicit Euler step.
    h = 1 / (100 * steps)
    growth = np.exp(cumulative_simpson(r * (u + s), dx=h, initial=0))
    z = growth * cumulative_simpson(r * u / growth, dx=h, initial=0)
    p = z / (1 + z)
    return {
        "mutant": p,
        "normal": 1 / (1 + z),
        "selection": s,
        "turnover": r,
        "detection": detect,
        "rate": params.get("C", 1.0) * p * r * detect,
    }


def residual(cases: np.ndarray, fitted_cases: np.ndarray) -> np.ndarray:
    """Signed square roots of Poisson deviances, stable at equality."""
    ratio = fitted_cases / cases
    h = ratio - 1
    loss = np.where(
        np.abs(h) < 1e-4,
        h**2 * (0.5 - h / 3 + h**2 / 4),
        h - np.log(ratio),
    )
    return np.sign(h) * np.sqrt(2 * cases * loss)


def initial(limits: dict, start: int) -> np.ndarray:
    """A fixed reference start followed by deterministic, shared draws."""
    if type(start) is not int or start < 0:
        raise ValueError("Invalid start")
    if start == 0:
        return np.array([-2.0, 12.0, 6.0, 0.22, 20 if "d" in limits else 1])[
            : len(limits)
        ]
    lo, hi = np.array(list(limits.values())).T
    return np.random.default_rng(start).uniform(lo, hi)


def fit_start(
    model: str,
    power: int,
    tail: int,
    cases: np.ndarray,
    exposure: np.ndarray,
    start: int,
    *,
    adult_shift: bool = False,
) -> dict:
    """One bounded local search using European cases and person-years alone."""
    check_counts(cases, exposure)
    limits = bounds(model, power)
    if adult_shift:
        if model == "fixed":
            raise ValueError("Fixed selection has no shift")
        limits["theta"] = (0.35, 0.55)
    lo, hi = np.array(list(limits.values())).T

    def profile(x: np.ndarray) -> tuple[float, np.ndarray]:
        params = dict(zip(limits, x, strict=True))
        unit = average(trajectory(model, power, params)["rate"], tail, STEPS)
        scale = 1e5 * cases.sum() / (unit @ exposure)
        return scale, unit * scale

    def objective(x: np.ndarray) -> np.ndarray:
        return residual(cases, profile(x)[1] * exposure / 1e5)

    result = least_squares(
        objective,
        np.clip(initial(limits, start), lo, hi),
        bounds=(lo, hi),
        x_scale=hi - lo,
        max_nfev=300,
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-10,
    )
    scale, pred = profile(result.x)
    sv = np.linalg.svd(result.jac * (hi - lo), compute_uv=False)
    position = (result.x - lo) / (hi - lo)
    active = [
        name
        for name, pos in zip(limits, position, strict=True)
        if min(pos, 1 - pos) < 1e-4
    ]
    return {
        "model": model,
        "power": power,
        "tail": tail,
        "start": start,
        "params": dict(zip(limits, result.x, strict=True), C=scale),
        "predicted": pred.tolist(),
        "deviance": 2 * result.cost,
        "eu_mape": 100 * np.mean(np.abs(pred * exposure / (1e5 * cases) - 1)),
        "delta85": pred[-1] - pred[-2],
        "active_bounds": active,
        "scaled_singular_values": sv.tolist(),
        "nfev": result.nfev,
        "status": result.status,
    }


def diagnostics(fit: dict) -> dict:
    """Replay on a fourfold finer grid, keeping states separate from rates."""
    steps = 4 * STEPS
    tr = trajectory(fit["model"], fit["power"], fit["params"], steps)
    rates = tr["rate"]
    if not all(np.isfinite(y).all() for y in tr.values()) or min(rates) < 0:
        raise ArithmeticError("Invalid trajectory")
    pred = average(rates, fit["tail"], steps)
    discrepancy = np.max(np.abs(pred / fit["predicted"] - 1))
    if discrepancy > 1e-5:
        raise ArithmeticError("Fine-grid rate check failed")
    peak = 25 + np.argmax(rates[25 * steps : fit["tail"] * steps + 1]) / steps
    return {
        "max_relative_replay_error": discrepancy,
        "peak_age_in_window": peak,
        "peak_group": seer.AGE[6:][int(np.argmax(pred))],
        "tail_predictions_without_refit": {
            str(tail): average(rates, tail, steps)[-1] for tail in TAILS
        },
        "states": {
            str(age): {k: y[age * steps] for k, y in tr.items()}
            for age in (25, 40, 60, 70, 80, 85, 90, 95)
        },
    }


def save(path: Path, obj: dict) -> None:
    """Atomically lock a result, accepting identical content on resume."""
    seer.persist(
        path, json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


def fit_all(counts: Path, out: Path) -> dict:
    """Search each grammar cell at each endpoint, resuming at completed starts."""
    out.mkdir(exist_ok=True, parents=True)
    manifest = {
        "counts_sha256": hashlib.sha256(counts.read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "starts": STARTS,
        "powers": POWERS,
        "tails": TAILS,
    }
    save(out / "design.json", manifest)
    cases, exposure = read_counts(counts)

    def search(model: str, power: int, tail: int, adult_shift: bool) -> dict:
        runs = out / ("adult-starts" if adult_shift else "starts")
        runs.mkdir(exist_ok=True)
        attempts = []
        for i in range(STARTS):
            path = runs / f"{tail}-{model}-{power}-{i}.json"
            if not path.exists():
                fit = fit_start(
                    model, power, tail, cases, exposure, i, adult_shift=adult_shift
                )
                save(path, fit)
            record = json.loads(path.read_text())
            key = (tail, model, power, i)
            if tuple(record[k] for k in ("tail", "model", "power", "start")) != key:
                raise ValueError("Checkpoint mismatch")
            attempts.append(record)
        best = min(attempts, key=lambda a: a["deviance"])
        return {
            **best,
            **diagnostics(best),
            "starts_converged": sum(a["status"] > 0 for a in attempts),
        }

    fits = [
        search(model, power, tail, False)
        for tail in TAILS
        for model, powers in POWERS.items()
        for power in powers
    ]
    # A separate European-only sensitivity prompted by early crossover in the pilot.
    shifted = [
        search(model, power, 95, True)
        for model, powers in POWERS.items()
        if model != "fixed"
        for power in powers
    ]
    save(out / "adult-shift.json", {"min_theta": 0.35, "fits": shifted})
    for fit in fits:
        group = [
            f for f in fits if (f["model"], f["tail"]) == (fit["model"], fit["tail"])
        ]
        fit["selected"] = fit is min(group, key=lambda f: f["deviance"])
    locked = {
        "ages": seer.AGE[6:],
        "eu": (1e5 * cases / exposure).tolist(),
        "fits": fits,
    }
    save(out / "frozen.json", locked)
    return locked


def score_us(out: Path, snapshot: Path) -> dict:
    """Assess frozen predictions without any use of the fitting engine."""
    locked = json.loads((out / "frozen.json").read_text())
    us = seer.observed(snapshot)[6:]
    if locked["ages"] != seer.AGE[6:] or len(us) != len(locked["ages"]):
        raise ValueError("Misaligned populations")
    for fit in locked["fits"]:
        err = 100 * np.abs(np.array(fit["predicted"]) / us - 1)
        fit["us_mape"] = err.mean()
        fit["us_mape_25_84"] = err[:-1].mean()
    result = {**locked, "us": us, "us_sha256": seer.SNAPSHOT}
    save(out / "summary.json", result)
    return result


def main() -> None:
    """Run the bounded inventory with optional later transfer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=Path, default=COUNTS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seer", type=Path, default=SEER)
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    locked = fit_all(args.counts, args.out)
    if not args.fit_only:
        score_us(args.out, args.seer)
    print(f"Locked {len(locked['fits'])} adult curves in {args.out}")


if __name__ == "__main__":
    main()
