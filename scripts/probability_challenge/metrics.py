"""Independent scoring. A block, never an individual time or claim, is resampled."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.stats import rankdata

SEED = 20261225
DRAWS = 20000
METHODS = ("central", "spherical", "previous", "historical", "uniform", "with_training")
# Order is N, C, H. These counts are from the development study, never from this panel.
_COUNTS = np.array([[69, 26, 28], [2, 46, 15], [1, 0, 29]], dtype=float) + 0.5
HISTORICAL = _COUNTS / _COUNTS.sum(axis=1, keepdims=True)


def brier(p, j: int) -> float:
    """Sum over three classes. Fix only floating point drift in the old weights."""
    a = np.asarray(p, dtype=float)
    if (
        a.shape != (3,)
        or not 0 <= j < 3
        or (a < 0).any()
        or abs(a.sum() - 1) > 1e-8
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected three probabilities and one class")
    return float(np.sum((a / a.sum() - np.eye(3)[j]) ** 2))


def auc(p: np.ndarray, truth: np.ndarray) -> float | None:
    """Concordance on one random positive and one random negative with half ties."""
    positives = np.asarray(truth, dtype=bool)
    n = int(positives.sum())
    if n in (0, len(positives)):
        return None
    return float((rankdata(p)[positives].sum() - n * (n + 1) / 2) / (n * (len(p) - n)))


def binary(p, y) -> dict:
    """Describe reliability without choosing a decision threshold on these data."""
    pred = np.asarray(p, dtype=float)
    truth = np.asarray(y, dtype=float)
    if (
        len(pred) != len(truth)
        or pred.ndim != 1
        or truth.ndim != 1
        or not np.isin(truth, [0, 1]).all()
        or not ((pred >= 0) & (pred <= 1)).all()
    ):
        raise ValueError("Invalid binary predictions or outcomes")
    if not len(pred):
        return {"n": 0}
    groups = np.minimum((pred * 10).astype(int), 9)
    bins = []
    for i in np.unique(groups):
        take = groups == i
        bins.append(
            {
                "tenth": int(i),
                "n": int(take.sum()),
                "mean": float(pred[take].mean()),
                "rate": float(truth[take].mean()),
                "positives": int(truth[take].sum()),
            }
        )
    return {
        "n": len(pred),
        "mean": float(pred.mean()),
        "rate": float(truth.mean()),
        "brier": float(np.mean((truth - pred) ** 2)),
        "auc": auc(pred, truth),
        "bins": bins,
        "high": int((pred >= 0.95).sum()),
        "wrong_high": int(((pred >= 0.95) & (truth == 0)).sum()),
        "low": int((pred <= 0.05).sum()),
        "wrong_low": int(((pred <= 0.05) & (truth == 1)).sum()),
    }


def contrast(rows: list[dict], comparator: str, draws: int = DRAWS) -> dict:
    """Bootstrap all design blocks, retaining missing comparator rows in each draw."""
    data = defaultdict(dict)
    n = 0
    for r in rows:
        key = r["family"], r["regime"]
        block = data[key].setdefault(r["block"], {})
        if r["class"] in block:
            raise ValueError("Duplicate class within a block")
        b = r["brier_" + comparator]
        block[r["class"]] = (0.0, 0) if b is None else (r["brier_central"] - b, 1)
        n += int(b is not None)
    if not n:
        return {"n": 0}
    rng = np.random.default_rng(SEED)
    boot = np.zeros((draws, 2))
    total = 0.0
    used = 0
    for key in sorted(data):
        group = data[key]
        sums = []
        for name in sorted(group):
            block = group[name]
            if set(block) != set("NCH"):
                raise ValueError("Incomplete design block")
            sums.append(np.sum([block[c] for c in "NCH"], axis=0))
            used += int(sums[-1][1] > 0)
        total += np.sum(sums, axis=0)[0]
        size = len(group)
        weights = rng.multinomial(size, np.full(size, 1 / size), size=draws)
        boot += weights @ np.asarray(sums)
    valid = boot[:, 1] > 0
    if not valid.any():
        raise ValueError("No resample supports this comparison")
    q = np.quantile(boot[valid, 0] / boot[valid, 1], [0.0125, 0.9875])
    return {
        "n": n,
        "contributing_blocks": used,
        "diff": float(total / n),
        "interval": q.tolist(),
        "draws": draws,
        "without_comparisons": int((~valid).sum()),
    }
