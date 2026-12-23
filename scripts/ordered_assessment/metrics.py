"""Denominators and paired uncertainty for one vote per underlying system."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import sqrt

import numpy as np
from scipy.stats import beta

from . import bank


def truth(rows):
    return np.asarray([bank.CLASSES.index(r["label"]) for r in rows])


def depth(rows, method):
    values = np.asarray([r["decisions"][method] for r in rows])
    if values.dtype.kind not in "iu" or not np.isin(values, [0, 1, 2]).all():
        raise ValueError("Invalid ordered comparison")
    return values


def rate(positive, where=None) -> dict:
    count = np.asarray(positive, dtype=bool)
    if where is not None:
        count = count[np.asarray(where, dtype=bool)]
    n, k = len(count), int(count.sum())
    return {"k": k, "n": n, "rate": k / n if n else None}


def interval(k: int, n: int):
    """Pointwise exact binomial interval, only for iid replicates within a cell."""
    if not 0 <= k <= n or n <= 0:
        raise ValueError("Require nonempty binomial observations")
    return [
        float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
        float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0,
    ]


def actions(y, d):
    """Five readings of one decision. A loss of truth differs from inaction."""
    if y.shape != d.shape or not len(y):
        raise ValueError("No paired observations")
    t = np.bincount(3 * y + d, minlength=9).reshape(3, 3)
    return {
        "count": len(y),
        "matrix": t.tolist(),
        "false": rate(d > y),
        "false_n": rate(d >= 1, y == 0),
        "false_c": rate(d == 2, y == 1),
        "wrong_memory": rate(d == 2, y < 2),
        "ban_power": rate(d >= 1, y > 0),
        "effect_included": rate((d >= 1) & (d <= y), y > 0),
        "memory_power": rate(d == 2, y == 2),
        "memory_given_call": rate(y == 2, d == 2),
        "only_influence": rate(d == 1),
        "silent": rate(d == 0),
        "single": rate(d == 2),
        "utility": float(np.mean(np.minimum(d, y))),
        "size": float(3 - d.mean()),
        "wordings": {
            "reference": {
                "effect_supported": rate(d >= 1),
                "false_support": rate(d >= 1, y == 0),
            },
            "incomplete": {
                "response_suggested": rate(d >= 1),
                "history_suggested": rate(d == 2),
            },
            "incorrect": {
                "challenge_if_false": rate(d >= 1, y >= 1),
                "challenge_if_true": rate(d >= 1, y == 0),
            },
            "over_restrictive": {
                "challenge_if_history": rate(d == 2, y == 2),
                "challenge_if_independent": rate(d == 2, y == 0),
                "challenge_if_current": rate(d == 2, y == 1),
            },
            "ambiguous": {
                "select_history": rate(d == 2),
                "retain_both": rate(d < 2),
                "resolved_correctly": rate(d == 2, y == 2),
                "falsely_resolved": rate(d == 2, y < 2),
            },
        },
    }


def paired(y, d, control, blocks, strata=None):
    """Weight each record equally and cluster the uncertainty by independent unit.

    Use a separate mean for each fixed stratum. For equal cluster sizes
    this is the ordinary standard error of the paired block-mean differences.
    """
    if not (len(y) == len(blocks) == len(d) == len(control) and len(y)):
        raise ValueError("Pairs do not align")
    strata = strata if strata is not None else ["all"] * len(blocks)
    groups = defaultdict(lambda: defaultdict(list))
    seen = {}
    values = np.minimum(y, d) - np.minimum(y, control)
    for v, u, s in zip(values, blocks, strata, strict=True):
        if seen.setdefault(u, s) != s:
            raise ValueError("A single independent system spans strata")
        groups[s][u].append(int(v))
    n = len(seen)
    var = 0.0
    minimum = 2
    for row in groups.values():
        avg = sum(sum(v) for v in row.values()) / sum(map(len, row.values()))
        z = np.asarray([sum(v) - avg * len(v) for v in row.values()])
        minimum = min(minimum, len(z))
        if len(z) > 1:
            var += float(np.var(z, ddof=1)) * len(z) / len(y) ** 2
    return {
        "independent": n,
        "reward_difference": float(values.mean()),
        "se": sqrt(var) if minimum > 1 else None,
        "gain": int((values > 0).sum()),
        "loss": int((values < 0).sum()),
        "different": int((d != control).sum()),
        "saved": int(((d <= y) & (control > y)).sum()),
        "lost": int(((d > y) & (control <= y)).sum()),
    }


def reliability(p, y, bins):
    """Return the reliability diagram and the descriptive binned absolute gap."""
    index = np.minimum(bins - 1, (p * bins).astype(int))
    counts = np.bincount(index, minlength=bins)
    means = np.bincount(index, weights=p, minlength=bins)
    hits = np.bincount(index, weights=y, minlength=bins)
    return {
        "bins": [
            [int(n), float(a / n) if n else None, int(h)]
            for n, a, h in zip(counts, means, hits, strict=True)
        ],
        "gap": float(np.abs(hits - means).sum() / len(y)),
    }


def probs(y, table, cfg):
    """Use a sum of class losses, with no rescaling by the number of classes."""
    if not len(y):
        return None
    if (
        table.shape != (len(y), 3)
        or not np.isfinite(table).all()
        or np.min(table) < 0
        or np.max(table) > 1 + 1e-9
        or not np.allclose(table.sum(axis=1), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError("Invalid probabilities")
    q = cfg["confidence"]
    truth = np.eye(3)[y]
    error = (table - truth) ** 2
    correct = table[np.arange(len(y)), y]
    top = table.max(axis=1)
    conf = table.argmax(axis=1)
    high = top >= q
    curves = {}
    for j, k in enumerate(bank.CLASSES):
        part = reliability(table[:, j], truth[:, j], cfg["calibration_bins"])
        part.update(
            binary_brier=float(error[:, j].mean()),
            confident_false=rate(y != j, table[:, j] >= q),
            confident_omission=rate(y == j, table[:, j] <= 1 - q),
        )
        curves[k] = part
    curves["top"] = reliability(top, conf == y, cfg["calibration_bins"])
    return {
        "n": len(y),
        "brier": float(error.sum(axis=1).mean()),
        "top_accuracy": rate(conf == y),
        "confident_wrong": rate(conf != y, high),
        "true_below_one_percent": rate(correct < 0.01),
        "curves": curves,
    }


def summary(rows, primary, methods, *, cfg=None, stratify=False):
    y = truth(rows)
    d = depth(rows, primary)
    result = {"primary": actions(y, d), "controls": {}}
    for k in methods:
        c = depth(rows, k)
        result["controls"][k] = {
            "outcome": actions(y, c),
            "pair": paired(
                y, d, c, [r["block"] for r in rows], y if stratify else None
            ),
        }
    if cfg:

        def table(key):
            return np.asarray([(r[key] + [0.0])[:3] for r in rows])

        forecast, pred = table("fit"), table("raw")
        withheld = np.array([bool(r["withhold"]) for r in rows])
        warning = np.array([r["warning"] for r in rows])
        good = ~withheld
        result["diagnostics"] = {
            "disclosure": rate(good),
            "warn": rate(warning),
            "either": rate((d > y) | warning),
            "unavailable": dict(Counter(s for r in rows for s in r["withhold"])),
            "combinations": dict(
                Counter(",".join(r["withhold"]) or "issued" for r in rows)
            ),
            "raw": probs(y, pred, cfg),
            "raw_a": probs(y, forecast, cfg),
            "disclosed": probs(y[good], pred[good], cfg),
            "disclosed_a": probs(y[good], forecast[good], cfg),
            "after_warning": actions(y[warning], d[warning]) if warning.any() else None,
        }
    return result
