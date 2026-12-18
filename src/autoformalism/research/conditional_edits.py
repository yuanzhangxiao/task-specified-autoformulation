"""Ask what one nested equation change adds beyond retuning its parent."""

from __future__ import annotations

import numpy as np

from autoformalism.research import equation_sensitivity as es


def incremental(
    metrics: list[es.Objective],
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    slacks: np.ndarray | None = None,
) -> dict:
    """Solve nested local problems in identical units. Last column is new.

    Each residual row has the form [error, old sensitivities..., new gain].
    Conditioning on the feasible old directions matters even when a new gain
    has a large gradient. The extra column can be redundant or obstructed.
    """
    lo, hi = map(np.asarray, (lower, upper))
    n = len(lo)
    extra = np.empty((0, n + 1)) if slacks is None else np.asarray(slacks)
    if (
        not n
        or lo.shape != (n,)
        or hi.shape != lo.shape
        or not np.all((lo <= 0) & (hi >= 0) & (lo < hi))
        or extra.ndim != 2
        or extra.shape[1] != n + 1
        or not np.isfinite(extra).all()
        or np.any(extra[:, 0] < 0)
        or not any(m.target for m in metrics)
        or len({m.name for m in metrics}) != len(metrics)
        or any(
            m.tangent.ndim != 2
            or m.tangent.shape[1] != n + 1
            or not len(m.tangent)
            or not np.isfinite(m.tangent).all()
            for m in metrics
        )
    ):
        raise ValueError("Invalid comparison at the neutral gain")
    grams = np.stack([m.gram() for m in metrics])
    if not np.isfinite(grams).all():
        raise ValueError("Non-finite local model")
    targets = np.array([m.target for m in metrics], dtype=bool)
    loss = float(grams[targets, 0, 0].mean())
    scale = np.maximum(1.0, np.sqrt(np.diag(grams.mean(axis=0))[1:]) / 0.01)
    old, new = (
        es._trial(grams, targets, scale, lo, hi, extra, list(range(k)))
        for k in (n - 1, n)
    )
    result = {
        "parent": old,
        "child": new,
        "loss": loss,
        "edges": es._edges(grams, targets, metrics, [n]),
        "threshold": max(2e-8, 1e-4 * loss),
    }
    if old["status"] != "ready" or new["status"] != "ready":
        return result | {"status": "unresolved"}
    gain = new["reduction"] - old["reduction"]
    if gain < -1e-10 * max(loss, 1):
        return result | {
            "status": "unresolved",
            "reason": "Nested solve lost parent step",
        }
    return result | {
        "increment": max(0.0, gain),
        "status": "nominated" if gain > result["threshold"] else "below_threshold",
    }


def choose(scores: list[dict]) -> dict:
    """Nominate a single strongest qualifying probe before any nonlinear fits."""
    if len({s["id"] for s in scores}) != len(scores):
        raise ValueError("Repeated edit")
    usable = [s for s in scores if s["status"] in ("nominated", "below_threshold")]
    if any(
        not np.isfinite(s["increment"])
        or s["increment"] < 0
        or not np.isfinite(s["threshold"])
        or s["threshold"] <= 0
        or (s["increment"] > s["threshold"]) != (s["status"] == "nominated")
        for s in usable
    ):
        raise ValueError("Invalid local score")
    if not usable:
        return {"status": "unresolved" if scores else "no_eligible_edit", "edit": None}
    best = min(usable, key=lambda s: (-s["increment"], s["id"]))
    return {
        "status": best["status"],
        "edit": best["id"] if best["status"] == "nominated" else None,
        "strongest": best["id"],
        "increment": best["increment"],
        "threshold": best["threshold"],
    }
