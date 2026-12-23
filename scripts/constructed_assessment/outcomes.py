"""Predeclared comparisons. Only this reporting layer sees the behavior truth."""

from __future__ import annotations

from collections import Counter
from math import isfinite

import numpy as np
from scipy.stats import binom, norm

from scripts.ordered_assessment import metrics


def contrast(y, d, c, blocks):
    """Two sided 97.5% interval with paired differences clustered by system."""
    result = metrics.paired(y, d, c, blocks)
    se = result["se"]
    if se is None or not isfinite(se):
        return result | {"interval": None}
    margin = float(norm.ppf(1 - 0.025 / 2)) * se
    difference = result["reward_difference"]
    return result | {"interval": [difference - margin, difference + margin]}


def error_audit(y, d, blocks, alpha: float) -> dict:
    """Check for excess exclusions separately under each falsifiable null."""
    checks = {}
    for i, h in enumerate("NC"):
        indices = np.flatnonzero(y == i)
        n = len(indices)
        if not n or len({blocks[j] for j in indices}) != n:
            return {"tested": False, "excess": None}
        k = int((d[indices] > i).sum())
        checks[h] = {"k": k, "n": n, "tail": float(binom.sf(k - 1, n, alpha))}
    return {
        "tested": True,
        "excess": any(r["tail"] < 0.025 for r in checks.values()),
        **checks,
    }


def compare(rows: list[dict], cfg: dict):
    """Do not pick a method from the score table or pool its decisions with others."""
    y = metrics.truth(rows)
    primary = cfg["primary"]
    d = metrics.depth(rows, primary)
    blocks = [r["block"] for r in rows]
    audit = error_audit(y, d, blocks, cfg["alpha"])
    vs = {}
    for name in cfg["paired_controls"]:
        comparison = contrast(y, d, metrics.depth(rows, name), blocks)
        ci = comparison["interval"]
        supported = (
            ci is not None
            and ci[0] > 0
            and comparison["se"] > 0
            and audit["excess"] is False
        )
        vs[name] = comparison | {"positive": bool(supported)}
    methods = {}
    for name in cfg["methods"]:
        arm = metrics.depth(rows, name)
        scores = metrics.actions(y, arm)
        methods[name] = scores | {"units": int(np.minimum(y, arm).sum())}
    return {
        "methods": methods,
        "primary_contrasts": vs,
        "error_audit": audit,
        "blocks": len(set(blocks)),
        "count": len(blocks),
    }


def diagnostic(records: list[dict], name: str, threshold: float):
    """Describe conditional forecasts and warnings with explicit denominators."""
    p = [row["probabilities"][name] for row in records]
    available = np.array([x["raw"] is not None for x in p])
    sent = np.array([not x["withhold"] for x in p])
    warnings = np.array(["family_or_noise_warning" in x["withhold"] for x in p])
    clear = ~warnings
    labels = metrics.truth(records)
    depths = metrics.depth(records, name)

    def probabilities(field, mask):
        if not any(mask):
            return None
        table = np.array([x[field] for x, yes in zip(p, mask, strict=True) if yes])
        return metrics.probs(
            labels[mask], table, {"confidence": threshold, "calibration_bins": 10}
        )

    def findings(mask):
        return metrics.actions(labels[mask], depths[mask]) if mask.any() else None

    prediction = [r["mse_sd2"] for r in p if "mse_sd2" in r]
    return {
        "count": len(records),
        "available": int(available.sum()),
        "issued": int(sent.sum()),
        "warnings": int(warnings.sum()),
        "withheld_reasons": dict(
            Counter(reason for x in p for reason in x["withhold"])
        ),
        "raw_a": probabilities("fit", available),
        "raw_ab": probabilities("raw", available),
        "disclosed_a": probabilities("fit", sent),
        "disclosed_ab": probabilities("raw", sent),
        "warned": findings(warnings),
        "unwarned": findings(clear),
        "median_mse_sd2": float(np.median(prediction)) if prediction else None,
        "mean_mse_sd2": float(np.mean(prediction)) if prediction else None,
    }
