"""Post-hoc simulation uncertainty for all new D2 comparisons simultaneously."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from scripts import deg_finite_study as study
from scripts import deg_reduction as ode
from scripts import deg_simulation as sim

SEED = 526401
DRAWS = 5000


def errors(y: np.ndarray, rng: np.random.Generator, draws: int) -> np.ndarray:
    """Resample independent histories as units, leaving each trajectory intact."""
    n = len(y)
    w = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return np.einsum("ij,jk->ik", w / n, (y - y.mean(axis=0)).reshape(n, -1))


def precision(
    ref: np.ndarray, pred: np.ndarray, draws: int = DRAWS, seed: int = SEED
) -> dict:
    """Pointwise Welch interval and simultaneous absolute-error bootstrap band."""
    if draws < 1 or min(ref.shape[1], pred.shape[1]) < 2:
        raise ValueError("Need multiple simulated histories and resampling draws")
    gap = pred.mean(axis=1) - ref.mean(axis=1)
    idx = np.unravel_index(np.argmax(np.abs(gap)), gap.shape)
    i, age, k = idx
    r, p = (y[i, :, age, k] for y in (ref, pred))
    var = np.array([x.var(ddof=1) / len(x) for x in (r, p)])
    se = np.sqrt(var.sum())
    welch = None
    if se > 0:
        df = se**4 / (var**2 / np.array([len(r) - 1, len(p) - 1])).sum()
        welch = (gap[idx] + t.ppf([0.025, 0.975], df) * se).tolist()

    rng = np.random.default_rng(seed)
    maximum = np.zeros(draws)
    for a, b in zip(ref, pred, strict=True):
        e = errors(b, rng, draws) - errors(a, rng, draws)
        maximum = np.maximum(maximum, np.max(abs(e), axis=1))
    width = np.quantile(maximum, 0.95, method="inverted_cdf")
    return {
        "seed": seed,
        "draws": draws,
        "comparisons": gap.size,
        "extreme_index": [int(i), int(age), int(k)],
        "ref_mean": r.mean(),
        "pred_mean": p.mean(),
        "gap": gap[idx],
        "mcse": np.sqrt(var).tolist(),
        "mcse_gap": se,
        "welch_pointwise95": welch,
        "bootstrap_simultaneous95": [gap[idx] - width, gap[idx] + width],
        "half_width": width,
    }


def run(root: Path) -> dict:
    """Protect the existing lock and reuse only the saved fresh test panels."""
    study.select(root, test=True)
    metrics = root / "metrics.json"
    summary = json.loads(metrics.read_text())
    reference = root / "reference/fresh.csv"
    saved = root / "fresh.npz"
    key = study.digest(root / "locked.json")
    if (
        summary["d2_lock"] != key
        or summary["reference_sha256"] != study.digest(reference)
        or json.loads((root / "fresh.json").read_text())
        != {"locked": key, "sha256": study.digest(saved)}
    ):
        raise ValueError("Changed fresh panels")
    y = np.loadtxt(reference, delimiter=",", skiprows=1, usecols=range(3, 8), dtype=int)
    y = y.reshape(len(study.FRESH), study.FRESH_N, 101, 5)
    ref = ode.fractions(
        {s.name: v for s, v in zip(study.FRESH, y, strict=True)}, study.FRESH
    )
    with np.load(saved, allow_pickle=False) as archive:
        pred = ode.fractions(archive, study.FRESH)
    result = precision(ref, pred)
    if abs(result["gap"]) != summary["fresh"]["max_absolute_error"]:
        raise ValueError("Fresh discrepancy changed")
    report = result | {
        "source": study.digest(Path(__file__)),
        "metrics": study.digest(metrics),
    }
    sim.lock(root / "precision.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=study.ROOT)
    print(json.dumps(run(cli.parse_args().root), indent=2))
