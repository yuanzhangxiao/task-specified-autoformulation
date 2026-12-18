"""Bounded development fits of coupled cellular and lesion equations."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from scripts import deg_downturn as incidence
from scripts import deg_hybrid_family as af
from scripts.deg_blood import save, sha

ROOT = af.ROOT / "europe"
STARTS = {
    "logbase": (-4.75, -6.0, -8.0, -3.0),
    "loggain": (-0.45, -2.0, 1.0, -4.0),
    "power": (5.4, 3.0, 9.0, 2.0),
    "center": (50.0, 35.0, 65.0, 75.0),
    "width": (14.0, 9.0, 23.0, 12.0),
}


def plan() -> dict:
    """Exclude external outcomes and bind the calibration protocol."""
    paths = [
        af.PROMPT,
        Path(__file__),
        incidence.COUNTS,
        af.search.ROOT / "locked.json",
    ]
    paths.extend(
        Path(m.__file__)
        for m in (af, af.search, af.cell, af.cell.af, af.ages, incidence)
    )
    return {
        "inputs": {p.name: sha(p) for p in paths},
        "prompt": af.PROMPT.read_text(),
        "proposer": "Codex investigator in session",
        "schema": af.Proposal.model_json_schema(),
        "formula_schema": af.cell.af.Formula.model_json_schema(),
        "starts": STARTS,
        "bounds": af.LIMITS,
        "candidates": [s.model_dump() for s in af.proposals()],
        "versions": {n: version(n) for n in ("scipy", "numpy", "casadi")},
    }


def profile(spec: af.Proposal, x: np.ndarray, y: np.ndarray, py: np.ndarray) -> tuple:
    """Match total cases on the calibration groups only."""
    if (
        len(y) not in (8, 12)
        or y.shape != py.shape
        or not np.all(np.isfinite(y + py))
        or min(y.min(), py.min()) <= 0
    ):
        raise ValueError("Only positive closed bands through 64 or 84")
    p = spec.expand(x)
    flow, _ = af.conditional(spec, p)
    r = af.ages.group(af.mix(p) @ flow)
    exposure = py @ r[: len(y)]
    if not np.isfinite(exposure) or exposure <= 0:
        raise ArithmeticError("Empty exposure")
    beta = y.sum() / exposure
    return r * beta * 1e5, float(beta), p


def start(spec: af.Proposal, y: np.ndarray, py: np.ndarray, i: int) -> dict:
    """Optimize a single start by count deviance, without a shape constraint."""

    def residual(x: np.ndarray) -> np.ndarray:
        rate = profile(spec, x, y, py)[0][: len(y)]
        return incidence.residual(y, np.maximum(1e-10, rate * py / 1e5))

    bounds = np.array([af.LIMITS[k] for k in spec.free]).T
    init = [STARTS[k][i] for k in spec.free]
    fit = least_squares(residual, init, bounds=bounds, x_scale="jac", max_nfev=220)
    rates, beta, params = profile(spec, fit.x, y, py)
    return {
        "start": i,
        "converged": bool(fit.success),
        "nfev": fit.nfev,
        "deviance": float(2 * fit.cost),
        "beta": beta,
        "params": params,
        "edges": [k for k, q in zip(spec.free, fit.active_mask, strict=True) if q],
        "predictions": rates.tolist(),
    }


def fit(spec: af.Proposal) -> dict:
    """One deterministic checkpoint per proposal, calibration horizon and start."""
    folder = ROOT / spec.tag
    cases, years = incidence.read_counts(incidence.COUNTS)
    result = {
        "spec": spec.model_dump(),
        "arm": spec.arm,
        "tag": spec.tag,
        "k": 1 + len(spec.free),
    }
    if spec.emergence == "sweep" and spec.timing == "fixed":
        # At midpoint 50 selection is negative throughout the first four bands.
        result["excluded"] = "No lesions by age 45 and positive observed diagnoses"
        save(folder / "summary.json", result)
        return result
    for n in (12, 8):
        rows = []
        for i in range(4):
            path = folder / f"through-{5 * n + 24}-start-{i}.json"
            if not path.exists():
                save(path, start(spec, cases[:n], years[:n], i))
            rows.append(json.loads(path.read_text()))
        eligible = [
            row for row in rows if row["converged"] and min(row["predictions"]) > 0
        ]
        if not eligible:
            result["excluded"] = f"No feasible converged fit through {5 * n + 24}"
            break
        best = min(eligible, key=lambda r: r["deviance"])
        predict = np.array(best["predictions"])
        if n == 8:
            result["early"] = best
            result["validation"] = float(
                np.mean(abs(predict[8:12] * years[8:12] / (1e5 * cases[8:12]) - 1))
                * 100
            )
            continue
        result["closed"] = best
        result["criterion"] = best["deviance"] + 2 * result["k"]
        result["fit_error"] = float(
            np.mean(abs(predict[:12] * years[:12] / (1e5 * cases[:12]) - 1)) * 100
        )
        # Save every literal joint AF realization and the exact fitted scale.
        g, f = af.build(spec, best["params"], best["beta"])
        save(folder / "joint.json", {"graph": g, "formula": f})
        mutant = af.ages.group(
            af.mix(best["params"]) @ np.diff(af.library()[1]["mutant"][:, ::8], axis=1)
        )
        result["mutant"] = mutant.tolist()
        result["turn"] = bool(
            np.argmax(predict) == 11
            and predict[-1] < predict[-2]
            and mutant[-1] > mutant[-2]
        )
    save(folder / "summary.json", result)
    print(
        spec.tag, round(result.get("criterion", 0), 2), result.get("turn"), flush=True
    )
    return result


def select(results: list[dict]) -> dict:
    """Rank by closed-band fit and separately by the required projected shape."""
    chosen = {}
    for arm in ("control", "emergence", "conversion", "both"):
        rows = sorted(
            [r for r in results if r["arm"] == arm and "excluded" not in r],
            key=lambda r: (r["criterion"], r["tag"]),
        )
        turn = [r for r in rows if r["turn"]]
        chosen[arm] = {
            "unconstrained": rows[0]["tag"],
            "downturn": turn[0]["tag"] if turn else None,
            "eligible": len(turn),
            "evaluated": len(rows),
        }
    return chosen


def lock(workers: int) -> dict:
    """Finalize before scoring, with no access to new registry tables."""
    save(ROOT / "plan.json", plan())
    af.frozen()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(fit, af.proposals(), chunksize=1))
    payload = {
        "plan": sha(ROOT / "plan.json"),
        "fits": {r["tag"]: r for r in records},
        "chosen": select(records),
    }
    save(ROOT / "locked.json", payload)
    return payload


def locked() -> dict:
    """Recheck the deterministic selection and each matching summary."""
    save(ROOT / "plan.json", plan())
    result = json.loads((ROOT / "locked.json").read_text())
    if result["plan"] != sha(ROOT / "plan.json") or result["chosen"] != select(
        list(result["fits"].values())
    ):
        raise ValueError("Inconsistent selection")
    for spec in af.proposals():
        record = result["fits"][spec.tag]
        if json.loads((ROOT / spec.tag / "summary.json").read_text()) != record:
            raise ValueError("Changed fit")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    print(lock(parser.parse_args().workers)["chosen"])
