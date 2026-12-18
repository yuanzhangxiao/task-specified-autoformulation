"""Post-fit feasibility, bridge equivalence, and paired forecast diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from scripts import deg_bridges as fit
from scripts import deg_shapes as cell
from scripts.deg_blood import save, sha


def bound(basis: np.ndarray, observed: np.ndarray) -> dict:
    """Certify minimum possible worst proportional error for nonnegative weights."""
    if (
        basis.ndim != 2
        or basis.shape[1] != len(observed)
        or not np.isfinite(basis).all()
        or basis.min() < -1e-10
        or not np.isfinite(observed).all()
        or observed.min() <= 0
    ):
        raise ValueError("Invalid positive mixture problem")
    rows = np.maximum(basis, 0).T / observed[:, None]
    column_scales = np.maximum(rows.max(axis=0), 1e-15)
    rows /= column_scales
    n, k = rows.shape
    upper = np.column_stack((np.vstack([rows, -rows]), -np.ones(2 * n)))
    target = np.r_[np.ones(n), -np.ones(n)]
    objective = np.r_[np.zeros(k), 1.0]
    result = linprog(
        objective,
        A_ub=upper,
        b_ub=target,
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not result.success:
        raise ArithmeticError("No optimal solution")
    dual = result.ineqlin.marginals
    gap = float(result.fun - target @ dual)
    if (
        abs(gap) > 1e-7
        or (upper.T @ dual - objective).max() > 1e-8
        or dual.max() > 1e-8
        or (upper @ result.x - target).max() > 1e-7
    ):
        raise ArithmeticError("Primal-dual disagreement")
    return {
        "max_error_pct": 100 * result.fun,
        "weights": (result.x[:-1] / column_scales).tolist(),
        "gap": gap,
        "dual": dual.tolist(),
    }


def intervals(records: dict) -> dict:
    """Resample entire registry predictions, conditional on the fixed forecasts."""
    rows = list(records["rows"].values())
    actual = np.array([r["observed"] for r in rows])
    err = {
        k: 100 * abs(np.array([r["forecast"][k] for r in rows]) / actual - 1)
        for k in rows[0]["forecast"]
    }
    samples = np.random.default_rng(900154).integers(len(rows), size=(20000, len(rows)))
    out = {}
    for name, value in err.items():
        diff = err["band13-mixture"] - value
        low, high = np.quantile(diff[samples].mean(1), [0.025, 0.975])
        out[name] = {"mean": diff.mean(), "lo": low, "hi": high}
    return out


def check(root: Path, source: str) -> dict:
    """Test a fixed schedule against all nonnegative driver-state risk weights."""
    panel, flows = cell.load_panel(root, source)
    shapes = fit.opportunities(panel, flows)
    locked = json.loads((root / source / "locked.json").read_text())
    y = np.array(locked["observed"])
    record = locked["fits"]["band13-mixture"]
    w = cell.mix(*record["parameters"])
    q = cell.group(np.stack([shapes[f"stock{i}"] for i in range(1, 5)], axis=1))
    exact = np.concatenate((1 - q[:, :1], -np.diff(q, axis=1), q[:, 3:]), axis=1)
    costs = [bound(x, y) for x in exact]
    best = int(np.argmin([v["max_error_pct"] for v in costs]))
    tails = np.einsum("t,tka->ka", w, q)
    estimated = record["scale"] * (tails[0] - tails[3])
    np.testing.assert_allclose(estimated, record["predicted"])
    out = {
        "per_center": costs,
        "best_center": int(cell.T[best]),
        "best": costs[best]["max_error_pct"],
        "late_fractions": tails[:, -2:].tolist(),
        "min_late_change": float(np.diff(tails[:, -2:], axis=1).min()),
        "mixed_bound": bound(np.einsum("t,tka->ka", w, exact), y),
        "implied_T_mean": float(w @ cell.T),
        "implied_T_sd": float(np.sqrt(w @ (cell.T - w @ cell.T) ** 2)),
        "child_ages_extrapolated": np.asarray(record["annual"])[:25]
        .reshape(5, 5)
        .mean(1)
        .tolist(),
    }
    if flows is not None:
        draws = flows[:, :, :, 1, 1:].sum(-1)
        expected = cell.group(shapes["hit234"])
        realized = cell.group(draws.mean(1))
        out["weighted_observed_hits"] = (w @ realized).tolist()
        out["weighted_expected_hits"] = (w @ expected).tolist()
        out["weighted_mutant_proxy"] = (w @ cell.group(shapes["band13"])).tolist()
    return out


def run(root: Path) -> None:
    """Guard the inputs and save the post-hoc report as a single checkpoint."""
    forecast = root / "forecast/scores.json"
    files = [
        forecast,
        root / "forecasts.json",
        root / "geographic.json",
        Path(__file__),
    ]
    for f in ("d2", "weekly"):
        files.append(root / f / "locked.json")
    save(root / "limits-inputs.json", {str(k): sha(k) for k in files})
    data = {name: check(root, name) for name in ("weekly", "d2")}
    data["paired"] = intervals(json.loads(forecast.read_text()))
    save(root / "limits.json", data)


if __name__ == "__main__":
    run(fit.ROOT)
