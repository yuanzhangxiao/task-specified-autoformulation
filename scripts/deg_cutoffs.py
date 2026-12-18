"""Post-hoc sensitivity of D2 incidence links to the last eligible driver class."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
from scipy.optimize import least_squares

from scripts import deg_downturn as rates
from scripts import deg_events as events
from scripts import deg_finite as finite
from scripts import deg_library as library
from scripts import deg_shapes as shapes
from scripts import deg_simulation as sim
from scripts.deg_blood import save, sha

ROOT = Path("output/deg-study/cutoffs")
LIMIT = 48
LINKS = (*range(2, 11), "all", "soft")
STARTS = ((50, 14), (20, 5), (60, 6), (30, 25), (75, 30))


def extended(center: int, original: np.ndarray) -> np.ndarray:
    """Observe more columns in this CLI process. Restore the original recorder."""
    labels = ["total", *(f"ge{i}" for i in range(1, LIMIT + 1))]
    with patch.object(finite, "NAMES", labels):
        counts = library.cohort(center, shapes.SCHEME, len(original))
    if not np.array_equal(counts[..., :5], original) or original.dtype != counts.dtype:
        raise ValueError("Frozen D2 replay mismatch")
    if (counts[..., 0] <= 0).any() or (np.diff(counts) > 0).any():
        raise ValueError("Invalid nested counts")
    if counts[..., -1].any():
        raise ValueError("Observed driver count exceeds recording range")
    return (counts[..., 1:] / counts[..., :1]).mean(axis=0)


def panel(root: Path, source: Path) -> np.ndarray:
    """Recover exact driver fractions using a checkpoint at each selection timing."""
    original, _ = shapes.load_panel(source, "d2")
    if original.shape != (len(shapes.T), library.REPLICATES, 101, 5):
        raise ValueError("Unexpected panel")
    save(
        root / "manifest.json",
        {
            "sources": {
                path.name: sha(path)
                for path in (
                    Path(__file__),
                    Path(shapes.__file__),
                    Path(rates.__file__),
                    Path(library.__file__),
                    Path(finite.__file__),
                    Path(sim.__file__),
                    source / "d2/manifest.json",
                )
            },
            "d2": {k.name: sha(k) for k in (source / "d2").glob("t*.npz")},
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    )
    rows = []
    for c, target in zip(events.CENTERS, original, strict=True):
        path = root / f"t{c}.npz"
        if not path.exists():
            events.archive(path, tails=extended(c, target))
        if sha(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            raise ValueError("Corrupt checkpoint")
        with np.load(path, allow_pickle=False) as data:
            rows.append(data["tails"])
    # Group population mean fractions by exact count. At LIMIT the tail is empty.
    q = shapes.midpoint(np.stack(rows))
    return shapes.group((-np.diff(q, axis=-1)).transpose(0, 2, 1))


def weights(link: int | str, n: int, decay: float | None = None) -> np.ndarray:
    """Age-independent weights from one driver to n drivers, inclusive."""
    if link == "soft" and decay is not None and 0 <= decay <= 1:
        return decay ** np.arange(n)
    if link == "all":
        return np.ones(n)
    if isinstance(link, int) and 2 <= link <= n + 1:
        return (np.arange(1, n + 1) < link).astype(float)
    raise ValueError("Unknown or invalid stage weights")


def fit(
    groups: np.ndarray,
    cases: np.ndarray,
    exposure: np.ndarray,
    link: int | str,
    *,
    fixed: bool,
) -> dict:
    """Use only ages 25-84, then extrapolate with unchanged parameters."""
    if cases.shape != (12,) or exposure.shape != (12,) or groups.shape[-1] != 13:
        raise ValueError("Use 12 closed groups for fitting")
    bounds = [(2.0, 45.0)] if fixed else [(0.0, 90.0), (2.0, 45.0)]
    if link == "soft":
        bounds.append((0.0, 1.0))

    def profile(x: np.ndarray) -> tuple[float, np.ndarray]:
        center, width = (50.0, x[0]) if fixed else x[:2]
        w = weights(link, groups.shape[1], x[-1])
        shape = shapes.mix(center, width) @ np.einsum("tka,k->ta", groups, w)
        scale = 1e5 * cases.sum() / (exposure @ shape[:12])
        return scale, scale * shape

    def objective(x: np.ndarray) -> np.ndarray:
        expected = profile(x)[1][:12] * exposure / 1e5
        return rates.residual(cases, np.maximum(1e-30, expected))

    results = []
    for center, width in STARTS:
        for decay in (0.3, 0.85) if link == "soft" else (None,):
            x = [width] if fixed else [center, width]
            if decay is not None:
                x.append(decay)
            answer = least_squares(objective, x, bounds=np.asarray(bounds).T)
            if answer.success:
                results.append(answer)
    if not results:
        raise ArithmeticError("All starts failed")
    best = min(results, key=lambda res: res.cost)
    scale, prediction = profile(best.x)
    return {
        "link": link,
        "fixed": fixed,
        "center": 50.0 if fixed else best.x[0],
        "width": best.x[0 if fixed else 1],
        "decay": best.x[-1] if link == "soft" else None,
        "scale": scale,
        "deviance": 2 * best.cost,
        "predicted": prediction.tolist(),
    }


def run(root: Path, source: Path, table: Path) -> dict:
    """Freeze all sensitivities before evaluating the previously seen open group."""
    groups = panel(root, source)
    cases, exposure = rates.read_counts(table)
    save(root / "dataset.json", {"table": sha(table)})
    fits = []
    for fixed in (False, True):
        for link in LINKS:
            checkpoint = root / f"fit-{fixed}-{link}.json"
            if not checkpoint.exists():
                save(
                    checkpoint,
                    fit(groups, cases[:12], exposure[:12], link, fixed=fixed),
                )
            fits.append(json.loads(checkpoint.read_text()))
    save(root / "locked.json", {"fits": fits})
    observed = 1e5 * cases / exposure
    for row in fits:
        error = np.abs(np.asarray(row["predicted"]) / observed - 1) * 100
        row["mape_fitted"] = error[:12].mean()
        row["mape_all"] = error.mean()
    result = {"observed": observed.tolist(), "fits": fits}
    save(root / "results.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=events.ROOT)
    parser.add_argument("--table", type=Path, default=rates.COUNTS)
    args = parser.parse_args()
    for row in run(args.root, args.source, args.table)["fits"]:
        print(
            row["link"],
            row["fixed"],
            row["center"],
            row["width"],
            row["decay"],
            row["deviance"],
            row["mape_fitted"],
            row["mape_all"],
            row["predicted"][-2:],
        )
