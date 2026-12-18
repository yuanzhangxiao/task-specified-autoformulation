"""European sensitivity to identical cellular timing across lesion hypotheses."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from scripts import deg_hybrid_check as check
from scripts import deg_hybrid_fit as fit
from scripts.deg_blood import save, sha

af = fit.af
ROOT = af.ROOT / "common"


def refit(
    spec: af.Proposal,
    timing: np.ndarray,
    cases: np.ndarray,
    years: np.ndarray,
    index: int,
) -> dict:
    """Vary only the link parameters using the same deterministic start grid."""
    if spec.timing != "mixture" or timing.shape != (2,) or len(cases) != 12:
        raise ValueError("Expected fixed mixture coordinates and 12 age groups")
    names = spec.free[:-2]

    def solve(x: np.ndarray) -> tuple:
        return fit.profile(spec, np.r_[x, timing], cases, years)

    def residual(x: np.ndarray) -> np.ndarray:
        r = solve(x)[0]
        return fit.incidence.residual(cases, np.maximum(1e-10, r[:12] * years / 1e5))

    optimum = least_squares(
        residual,
        [fit.STARTS[k][index] for k in names],
        bounds=np.array([af.LIMITS[k] for k in names]).T,
        x_scale="jac",
        max_nfev=220,
    )
    r, beta, p = solve(optimum.x)
    return {
        "converged": bool(optimum.success),
        "beta": beta,
        "params": p,
        "deviance": float(2 * optimum.cost),
        "error": float(np.mean(abs(r[:12] * years / (1e5 * cases) - 1)) * 100),
        "predictions": r.tolist(),
    }


def run() -> dict:
    """Reuse timing from a previous European fit, never from the new registry."""
    models = check.forecasts()
    rows = fit.locked()["fits"]
    old = json.loads(check.PREVIOUS.read_text())["fits"][af.previous.PRIMARY]["closed"]
    timing = np.array([old["center"], old["width"]])
    cases, years = fit.incidence.read_counts(fit.incidence.COUNTS)
    save(
        ROOT / "plan.json",
        {
            "lock": sha(check.LOCK),
            "script": sha(Path(__file__)),
            "timing": timing.tolist(),
        },
    )
    result = {}
    for name in models:
        if name not in rows or rows[name]["arm"] == "control":
            continue
        spec = af.Proposal(**(rows[name]["spec"] | {"timing": "mixture"}))
        if spec.tag in result:
            continue
        fits = []
        for i in range(4):
            path = ROOT / spec.tag / f"start-{i}.json"
            if not path.exists():
                save(path, refit(spec, timing, cases[:12], years[:12], i))
            row = json.loads(path.read_text())
            if row["converged"]:
                fits.append(row)
        result[spec.tag] = min(fits, key=lambda z: z["deviance"])
    save(ROOT / "summary.json", result)
    return result


if __name__ == "__main__":
    for key, z in run().items():
        print(key, round(z["error"], 2), np.round(z["predictions"][-3:]))
