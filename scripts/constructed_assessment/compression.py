"""Training-only audit of the contribution of the retained graph shortlist.

This descriptive check replays the same finite search. It computes no new B
forecasts, posterior probabilities, exclusion decisions or model rankings.
"""

from __future__ import annotations

from math import comb

import numpy as np
from scipy.special import logsumexp

from scripts.graph_release import construct

from . import construction, task


def retained(scores: dict[str, list[float]], reserve: float) -> dict:
    """Pointwise price of truncation under the all-eligible working mixture.

    For the same maximum length k in each active class, omitted u mass on C
    and v on H can reduce the ideal grid rule's expected value by at most
    (1-reserve)*(u+2v) + 1.5*reserve*(u+v). The diffuse reserve is identical
    across shortlists. This is an expectation over the assumed mixture.
    """
    if not 0 <= reserve <= 1 or set(scores) != {"C", "H"} or not any(scores.values()):
        raise ValueError("Need a valid active dictionary")
    length = max(map(len, scores.values()))
    tail = {}
    for name, values in scores.items():
        a = np.array(values, dtype=float)
        if a.ndim != 1 or not np.isfinite(a).all() or (np.diff(a) > 0).any():
            raise ValueError("Need decreasing finite graph scores")
        # Stable tail sums through exact enumeration rather than subtraction from 1.
        pad = np.pad(a, (0, length + 1 - len(a)), constant_values=-np.inf)
        tail[name] = np.logaddexp.accumulate(pad[::-1])[::-1]
    total = logsumexp([tail["C"][0], tail["H"][0]])
    u, v = (np.exp(tail[name] - total) for name in ("C", "H"))
    loss = (1 - reserve) * (u + 2 * v) + 1.5 * reserve * (u + v)

    def point(k):
        k = min(k, length)
        return {"omitted": float(u[k] + v[k]), "bound": float(loss[k])}

    return {
        "available": sum(map(len, scores.values())),
        "one": point(1),
        "three": point(3),
        "needed": {
            str(goal): int(np.flatnonzero(loss <= goal)[0])
            for goal in (0.1, 0.05, 0.01)
        },
    }


def audit(public: dict, issued: dict, cfg: dict) -> dict:
    """Check precisely the supports and scores seen by the original search."""
    if not all(issued["work"]["graph"].get("valid", {}).get(h, 0) for h in ("C", "H")):
        return {"status": "incomplete_menu"}
    t = task.prepare(public, cfg)
    terms = task.library(t, True)
    x = task.features(t, terms, train=True)
    picks, _ = task.nominate(t, terms, x, cfg["width"])
    reduced = [terms[i] for i in picks]
    all_possible = sum(comb(len(reduced), k) for k in range(cfg["terms"] + 1))
    cuts = construct.compile_evidence(t.rule, t.rows)
    pool, work = construction._search(
        t, reduced, x[:, picks], cfg | {"representatives": all_possible}, cuts
    )
    for key in ("work", "fit_counts", "valid", "frontier", "search"):
        if work[key] != issued["work"]["graph"][key]:
            raise ValueError("Training search drifted")
    if work["search"] not in {"exhausted", "certified"} or work["frontier"] is not None:
        return {"status": "incomplete_search"}
    for h, entries in pool.items():
        expected = [m["detail"] for m in issued["menus"]["graph"] if m["label"] == h]
        for item, want in zip(entries[: cfg["representatives"]], expected, strict=True):
            if item.score != want["log_fit"] - want["log_penalty"] or want["terms"] != [
                reduced[j].key() for j in item.picks
            ]:
                raise ValueError("Different graph ordering or weights")
    return {
        "status": "checked",
        **retained({h: [g.score for g in pool[h]] for h in ("C", "H")}, cfg["reserve"]),
    }


def summary(entries: list[dict]) -> dict:
    eligible = [x for x in entries if x["status"] == "checked"]
    if not eligible:
        return {"n": 0}

    def quartiles(x):
        return np.quantile(x, [0.25, 0.5, 0.75]).tolist()

    return {
        "n": len(eligible),
        "active": sum(x["available"] for x in eligible),
        "one": quartiles([x["one"]["bound"] for x in eligible]),
        "three": quartiles([x["three"]["bound"] for x in eligible]),
        "omitted": quartiles([x["three"]["omitted"] for x in eligible]),
        "k_at_most_three": sum(x["three"]["bound"] <= 0.1 for x in eligible),
        "slots": {
            key: quartiles([x["needed"][key] for x in eligible])
            for key in eligible[0]["needed"]
        },
    }
