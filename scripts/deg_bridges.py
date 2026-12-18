"""Fit diagnosis links to European adult groups, freezing curves before transfer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.special import expit

from scripts import deg_downturn as incidence
from scripts import deg_events as events
from scripts import deg_shapes as cells
from scripts.deg_blood import save, sha

ROOT = events.ROOT
TIMES = np.arange(100) + 0.5
STARTS = ((50, 14), (30, 8), (65, 24), (80, 10))
TARGET = "band13"
HIT = "hit234"
DEV = 12


def measures(forecast: np.ndarray, actual: np.ndarray) -> dict:
    """Report signed late contrast as well as absolute relative errors."""
    if len(actual) != len(forecast) or np.any(actual <= 0):
        raise ValueError("Misaligned or nonpositive rates")
    err = 100 * (forecast / actual - 1)
    return {
        "mape": float(abs(err).mean()),
        "final_pct": float(err[-1]),
        "final_change": float(forecast[-1] - forecast[-2]),
        "observed_change": float(actual[-1] - actual[-2]),
        "peak_index": int(forecast.argmax()),
    }


def opportunities(counts: np.ndarray, flows: np.ndarray | None) -> dict:
    """Assemble fixed choices. Passages concern pooled burden, never single clones."""
    shapes = cells.shapes(counts, flows)
    for group in ("23", "234", "34"):
        shapes["hit" + group] = sum(shapes["hit" + j] for j in group)
    for j in range(1, 5):
        reached = counts[..., j] * 2 > counts[..., 0]
        ever = np.maximum.accumulate(reached, axis=-1).mean(axis=1)
        shapes[f"pass{j}"] = np.diff(ever, axis=-1)
    return shapes


def kernels(shapes: dict) -> dict:
    """Sensitivity models with lag, attenuation, or one progression per tissue."""
    models = dict(shapes)
    for name in (TARGET, "stock1", "hit4"):
        base = shapes[name]
        for lag in (5, 10):
            models[f"{name}-lag{lag}"] = np.pad(base[:, :-lag], ((0, 0), (lag, 0)))
    return models


def design(name: str, mode: str, shapes: dict):
    """Return a function of fitted parameters giving the annual curve."""
    if mode == "scale":
        return lambda x: shapes[name][cells.MID]
    if mode == "spread":
        return lambda x: cells.mix(50, x[0]) @ shapes[name]
    if mode == "mixture":
        return lambda x: cells.mix(*x) @ shapes[name]
    if mode == "bell":
        # Age-density comparators with no cell states, same parameter count.
        if name == "normal":
            return lambda x: np.exp(-0.5 * ((TIMES - x[0]) / x[1]) ** 2)
        if name == "logistic":
            return lambda x: expit((TIMES - x[0]) / x[1]) * expit((x[0] - TIMES) / x[1])
    if mode == "attenuate":
        return lambda x: (cells.mix(*x[:2]) @ shapes[name]) * np.exp(
            -x[2] * (TIMES / 100) ** 4
        )
    if mode == "first":
        # Each tissue unit sees the conditional mean stock and can fire once.
        # This subdensity is per original unit, not an individual survivor hazard.
        stock = shapes[name]
        before = np.cumsum(stock, axis=1) - stock
        return lambda x: cells.mix(*x[:2]) @ (
            np.exp(-x[2] * before) * -np.expm1(-x[2] * stock)
        )
    raise ValueError("Unknown model")


def specs():
    """Bounds and deterministic starting points for each bridge."""
    base = [(0.0, 90.0), (2.0, 45.0)]
    return {
        "scale": ([], [()]),
        "spread": (base[1:], [(v,) for v in (4, 15, 30)]),
        "mixture": (base, STARTS),
        "bell": ([(30, 110), (2, 60)], [(75, 14), (90, 22)]),
        "attenuate": ([*base, (0, 6)], [(*s, 0.6) for s in STARTS]),
        "first": ([*base, (0.0001, 0.5)], [(*s, 0.055) for s in STARTS]),
    }


def profile(
    unit: np.ndarray, cases: np.ndarray, exposure: np.ndarray, n: int
) -> tuple[float, np.ndarray]:
    """Use the closed training bands alone, including for the absolute level."""
    if n not in (8, DEV, 13) or unit.shape != (13,):
        raise ValueError("Expected 13 ordered adult bands")
    normalizer = unit[:n] @ exposure[:n]
    if normalizer <= 0.0:
        raise ValueError("Zero mass over calibration ages")
    scale = 1e5 * cases[:n].sum() / normalizer
    return float(scale), scale * unit


def fit(
    name: str, mode: str, shapes: dict, cases: np.ndarray, exposure: np.ndarray, n: int
) -> dict:
    """Fit only a development prefix. Score the diagnostic tails separately."""
    incidence.check_counts(cases, exposure)
    curve = design(name, mode, shapes)
    limits, starts = specs()[mode]
    failed = {"name": name, "mode": mode, "n": n, "infeasible": True}
    if mode != "bell" and np.any(cells.group(shapes[name]).max(0)[:n] <= 0):
        return failed
    if mode == "scale" and np.any(cells.group(curve(()))[:n] <= 0):
        return failed

    def loss(x):
        unit = cells.group(curve(x))
        _, rate = profile(unit, cases, exposure, n)
        return incidence.residual(
            cases[:n], np.maximum(1e-10, rate[:n] * exposure[:n] / 1e5)
        )

    results = []
    for start in starts:
        if limits:
            optimum = least_squares(
                loss,
                start,
                bounds=np.array(limits).T,
                max_nfev=300,
                x_scale="jac",
                ftol=1e-10,
                xtol=1e-10,
            )
            if not optimum.success:
                continue
            args = optimum.x
        else:
            args = np.empty(0)
        results.append((float(np.sum(loss(args) ** 2)), args))
    if not results:
        return failed
    dev, x = min(results, key=lambda item: item[0])
    unit = curve(x)
    scale, rates = profile(cells.group(unit), cases, exposure, n)
    obs = cases / exposure * 1e5
    if np.any(rates[:n] <= 0):
        return failed
    return {
        "name": name,
        "mode": mode,
        "n": n,
        "infeasible": False,
        "parameters": x.tolist(),
        "scale": scale,
        "deviance": dev,
        "fitted_mape": float(100 * np.mean(abs(rates[:n] / obs[:n] - 1))),
        "predicted": rates.tolist(),
        "annual": (unit * scale).tolist(),
        "europe": measures(rates, obs),
        "tail_range": [float(scale * cells.group(unit, b)[-1]) for b in (90, 95, 100)],
        "boundary": [
            i
            for i, (v, (lo, hi)) in enumerate(zip(x, limits, strict=True))
            if min(v - lo, hi - v) < 1e-4
        ],
    }


def inventory(shapes: dict) -> list[tuple[str, str]]:
    tasks = []
    for name in shapes:
        if "-lag" not in name:
            tasks.extend((name, m) for m in ("scale", "spread"))
        tasks.append((name, "mixture"))
    tasks.extend((n, "first") for n in ("stock1", "stock2", "stock3", "stock4"))
    tasks.extend((n, "attenuate") for n in ("stock1", "stock2", TARGET))
    tasks.extend((n, "bell") for n in ("normal", "logistic"))
    return tasks


def freeze(root: Path, counts: Path, source: str) -> dict:
    """Lock candidates, fitted curves, and sensitivity checks before transfer."""
    folder = root / source
    panel, flows = cells.load_panel(root, source)
    shapes = kernels(opportunities(panel, flows))
    tasks = inventory(shapes)
    tracking = (
        [root / "panel.npz"]
        if source == "weekly"
        else [root / "d2" / f"t{t}.npz" for t in events.CENTERS]
    )
    save(
        folder / "plan.json",
        {
            "protocol": "diagnosis-bridge-v1",
            "cases": sha(counts),
            "tracking": [sha(p) for p in tracking],
            "code": [
                sha(Path(s)) for s in (__file__, cells.__file__, incidence.__file__)
            ],
            "libraries": [np.__version__, scipy.__version__],
            "tasks": tasks,
            "primary": [TARGET, "mixture"],
            "comparator": [HIT, "mixture"],
            "development_groups": DEV,
            "external_score": "country MAPE, unscaled, final change",
            "secondary": "one scale at 25-64, held 65+ shape; Scotland unscaled 90-99",
        },
    )
    y, e = incidence.read_counts(counts)
    fits = {}
    for name, mode in tasks:
        key = f"{name}-{mode}"
        path = folder / "fits" / f"{key}.json"
        if not path.exists():
            record = fit(name, mode, shapes, y, e, DEV)
            if not record["infeasible"]:
                record["early"] = fit(name, mode, shapes, y, e, 8)
                record["all"] = fit(name, mode, shapes, y, e, 13)
            save(path, record)
        fits[key] = json.loads(path.read_text())
    locked = {
        "fits": fits,
        "observed": (y / e * 1e5).tolist(),
        "plan": sha(folder / "plan.json"),
    }
    save(folder / "locked.json", locked)
    return locked


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--counts", type=Path, default=incidence.COUNTS)
    args = cli.parse_args()
    for source in ("d2", "weekly"):
        locked = freeze(args.root, args.counts, source)
        print(source, len(locked["fits"]), "fits")
        print(locked["fits"]["band13-mixture"]["europe"])
