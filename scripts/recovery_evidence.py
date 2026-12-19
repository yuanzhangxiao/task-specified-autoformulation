"""Assess frozen alternative ODE predictions on omitted training events only."""

from __future__ import annotations

from collections import Counter
from itertools import product

import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import chi2

from autoformalism.staged_topology import content_hash
from scripts import recovery_census as census
from scripts.diagnosis_archive import _distances
from scripts.search_certificate import (
    bounded_scan,
    decision_scan,
    omission_limit,
    probability_bounds,
    retain_cells,
)
from scripts.specification_contrast import whiten
from scripts.specification_diagnosis import diagnose

# Shared illustrative assumptions from the prior training analysis. No
# specification changes can be authorized by an uncalibrated discrepancy law.
GRID = list(product((0.25, 0.1, 0.5), (0.05, 0.2), ("pattern", "candidate")))
TOLERANCE = 0.01
RISK = 0.05


def forecast(case: dict, pools: list[dict], signals: list[dict]) -> dict:
    """Predict both points of each paired comparison without assessment targets."""
    metadata, forecasts = [], []
    reference = pools[0]["bank"]
    for root, pool in zip(case["roots"], pools, strict=True):
        bank = pool["bank"]
        if any(bank[k] != reference[k] for k in ("targets", "claims", "untested")):
            raise ValueError("Mismatched tasks")
        variants = []
        for v, r in zip(bank["variants"], pool["recovery"], strict=True):
            valid = r["spec"] is not None
            if valid != (r["status"] in ("refit", "partial")):
                raise ValueError("Inconsistent refit record")
            j = len(variants)
            variants.append(v)
            if valid:
                if (
                    census.relabel(r["spec"], bank["claims"], bank["targets"])
                    != r["truth"]
                ):
                    raise ValueError("Changed recovered labels")
                variants.append({"id": content_hash(r["spec"]), "spec": r["spec"]})
            # Keep the initial forecast explicitly for every failed or unchanged
            # attempt. Bound the unresolved slot separately before making claims.
            for at, truth, after in [
                (j, v["truth"], False),
                (j + int(valid), r.get("truth", v["truth"]), True),
            ]:
                metadata.append(
                    {
                        "origin": root["names"],
                        "id": v["id"],
                        "truth": truth,
                        "after": after,
                        "new_point": bool(valid and after),
                        "active_id": variants[at]["id"],
                        "status": r["status"],
                        "calls": r["calls"] if after else 0,
                        "edits": v["edits"],
                        "_index": at,
                    }
                )
        replay = census.joint._predict(
            root["model"], bank | {"variants": variants}, signals
        )
        for entry in metadata[len(forecasts) :]:
            idx = entry.pop("_index")
            check = replay["diagnostics"][idx]
            if check["id"] != entry["active_id"] or check["sampled_domain_warnings"]:
                raise ValueError("Unresolved numerical forecast or domain")
            entry["grid_gap"] = check["grid_gap"]
            forecasts.append(replay["predictions"][idx])
    first = case["roots"][0]["model"]
    return {
        "targets": reference["targets"],
        "claims": reference["claims"],
        "untested": reference["untested"],
        "scales": first["fit"]["scales"],
        "diagnostic_only": bool(first.get("diagnostic_only")),
        "rows": metadata,
        "predictions": forecasts,
    }


def _law(times: list, errors: list, sd: float, length: float) -> np.ndarray:
    """Event log likelihoods without common constants. Condition on starts."""
    blocks = []
    for t, err in zip(times, errors, strict=True):
        n, m, c = err.shape
        x = whiten(t[1:], err.reshape(n, m * c), sd, length * (t[-1] - t[0]))
        blocks.append(-0.5 * (x.reshape(n, m, c) ** 2).sum(axis=(0, 1)))
    return np.stack(blocks, axis=1)


def _prior(truth: np.ndarray, method: str) -> np.ndarray:
    """Each pair has two equally weighted slots. Preserve their total weight."""
    if method == "candidate":
        return np.full(len(truth), -np.log(len(truth)))
    if method != "pattern":
        raise ValueError("Unknown prior")
    _, index, count = np.unique(truth, axis=0, return_counts=True, return_inverse=True)
    return -np.log(len(count) * count[index])


def _sensitivity(blocks, truth, prior, previous, after, open_fit, dimension):
    """Record finite-pool effects and bounds on unresolved refits separately."""
    ll = blocks.sum(axis=1)
    if np.any(ll > 0) or not np.isfinite(ll).all():
        raise ValueError("Invalid Gaussian log likelihood")
    labels = np.column_stack([truth.all(axis=1), truth])
    w = softmax(prior + ll)
    p = w @ labels
    scan = bounded_scan(prior, blocks[:, 0], ll.__getitem__, TOLERANCE)
    tv = float(abs(w - scan["weights"]).sum() / 2)
    if tv > scan["error_bound"] + 1e-10:
        raise ValueError("Search certificate failed")
    direct = decision_scan(labels[:, 0], prior, blocks[:, 0], ll.__getitem__, RISK)
    if direct["challenge"] is not None and direct["challenge"] != bool(p[0] <= RISK):
        raise ValueError("Review differs from exhaustive assessment")
    # All refits could in principle have likelihood 1 in these units. In
    # hindsight ask how many would have been needed to certify accuracy.
    slots = np.flatnonzero(after)
    order = slots[np.argsort(-prior[slots], kind="stable")]
    log_mass = prior + ll
    z = logsumexp(log_mass[~after])
    remain = np.logaddexp.accumulate(prior[order][::-1])[::-1]
    required = len(order)
    for k, idx in enumerate(order):
        if remain[k] - z <= np.log(TOLERANCE / (1 - TOLERANCE)):
            required = k
            break
        z = np.logaddexp(z, log_mass[idx])

    def conditional(mask):
        return (softmax(log_mass[mask]) @ labels[mask]).tolist()

    # If further optimization may change an unsettled forecast, do not
    # assume its point likelihood or its claim labels. Maximize adversarially.
    lo = np.where(open_fit, -np.inf, ll)
    hi = np.where(open_fit, 0.0, ll)
    # One normalized predictive mixture fixed by the frozen points.
    # Permit even a zero-prior compliant witness to prevent an exclusion.
    log_q = logsumexp(log_mass)
    rejected = ~(labels & retain_cells(log_q, ll, RISK)[:, None]).any(axis=0)
    robust = ~(
        (labels | open_fit[:, None]) & retain_cells(log_q, hi, RISK)[:, None]
    ).any(axis=0)
    bands = []
    for label in labels.T:
        low = probability_bounds(label & ~open_fit, prior, lo, hi)[0]
        high = probability_bounds(label | open_fit, prior, lo, hi)[1]
        bands.append([low, high])
    # For ANY true member, a very low best residual has probability <=
    # m * central chi-square CDF by the union bound, even with duplicate rows.
    best = -2.0 * ll.max()
    small = min(1.0, len(ll) * chi2.cdf(best, dimension))
    large = chi2.sf(best, dimension)
    return {
        "start": conditional(previous & ~after),
        "with_refits": conditional(previous),
        "all": p.tolist(),
        "unsettled_bounds": bands,
        "extra_mass_limit": [omission_limit(float(min(1.0, x)), RISK) for x in p],
        "too_small_bound": float(small),
        "too_large_bound": float(large),
        "scale_warning": bool(min(small, large) < RISK / 2),
        "decision": direct,
        "excluded": rejected.tolist(),
        "excluded_with_unsettled": robust.tolist(),
        "evaluated": len(scan["indices"]),
        "scan_bound": scan["error_bound"],
        "actual_tv": tv,
        "required_refits": required,
    }


def assess(pred: dict, rows: list[dict]) -> dict:
    """Recompute every decision from the same fixed forecasts and claim labels."""
    metadata = pred["rows"]
    targets = pred["targets"]
    scales = np.array([pred["scales"][n] for n in targets])
    forecasts = [np.asarray(block) for block in zip(*pred["predictions"], strict=True)]
    values = [np.column_stack([r["targets"][n] for n in targets]) for r in rows]
    times = [np.asarray(r["time"], float) for r in rows]
    distance = _distances(forecasts, values, scales)
    error = distance[:-1, -1]
    truth = np.array([r["truth"] for r in metadata])
    previous = np.array(["previous" in r["origin"] for r in metadata])
    after = np.array([r["after"] for r in metadata])
    if (
        not np.array_equal(np.arange(len(metadata)) % 2 == 1, after)
        or not previous.any()
    ):
        raise ValueError("Expected paired forecasts and a previous reference")
    open_fit = after & np.array(
        [r["status"] in ("unresolved", "partial") for r in metadata]
    )
    expanded = ~previous
    stages = {
        "start": previous & ~after,
        "with_refits": previous,
        "all": np.ones_like(after),
    }
    floors = {}
    for key, m in stages.items():

        def best(mask, members=m):
            indices = np.flatnonzero(members & mask)
            return float(error[indices].min()) if len(indices) else None

        floors[key] = [
            {"yes": best(x), "no": best(~x)}
            for x in np.column_stack([truth.all(axis=1), truth]).T
        ]
    path = []
    for tol in np.unique(np.r_[0.0, error]):
        result = diagnose(error <= tol, truth, previous, distance[:-1, :-1])
        if not path or path[-1]["action"] != result["action"]:
            path.append({"tolerance": float(tol), **result})
    err = [
        ((p[:, 1:] - y[None, 1:]) / scales).transpose(1, 2, 0)
        for p, y in zip(forecasts, values, strict=True)
    ]
    dimension = sum(m.shape[0] * m.shape[1] for m in err)
    grid = []
    for sd, length in dict.fromkeys((s, frac) for s, frac, _ in GRID):
        blocks = _law(times, err, sd, length)
        for method in [m for s, frac, m in GRID if (s, frac) == (sd, length)]:
            prior = _prior(truth, method)
            grid.append(
                {
                    "sd": sd,
                    "correlation": length,
                    "prior": method,
                    **_sensitivity(
                        blocks, truth, prior, previous, after, open_fit, dimension
                    ),
                }
            )
    partial = Counter(r["status"] for r in metadata[1::2])
    return {
        **{k: v for k, v in pred.items() if k not in ("predictions", "rows")},
        "status": "assessed",
        "events": [e["trajectory_id"] for e in rows],
        "records": [
            r | {"error": float(d)} for r, d in zip(metadata, error, strict=True)
        ],
        "variants": int(after.sum()),
        "additional": int((expanded & after).sum()),
        "statuses": dict(partial),
        "calls": sum(r["calls"] for r in metadata),
        "dimension": dimension,
        "floors": floors,
        "path": path,
        "grid": grid,
    }


def audit(fold: dict) -> list[dict]:
    """Robustness of each typed question, conditional on these solver slots.

    Keep the scale check, numerical coverage, and design limits distinct.
    Never authorize changes to a public mechanism from this sensitivity study.
    """
    if fold["status"] != "assessed":
        return []
    grid = fold["grid"]
    checks = []
    for j in range(len(fold["claims"]) + 1):
        lo = min(g["unsettled_bounds"][j][0] for g in grid)
        hi = max(g["unsettled_bounds"][j][1] for g in grid)
        point = [g["all"][j] for g in grid]
        expanded = fold["floors"]["all"][j]
        # Intervals concern only solutions of the given search. Visibility of
        # both answers and a noise check are independent prerequisites.
        missing = any(z is None for z in expanded.values())
        flags = []
        if missing:
            flags.append("missing comparison")
        if any(g["scale_warning"] for g in grid):
            flags.append("check discrepancy law")
        if hi - lo > TOLERANCE:
            flags.append("uncertainty exceeds tolerance")
        if any(
            g["unsettled_bounds"][j][1] - g["unsettled_bounds"][j][0] > TOLERANCE
            for g in grid
        ):
            flags.append("unsettled fits")
        checks.append(
            {
                "point_range": [min(point), max(point)],
                "robust_range": [lo, hi],
                "excluded_at_points": not missing
                and all(g["excluded"][j] for g in grid),
                "excluded_with_unsettled": not missing
                and all(g["excluded_with_unsettled"][j] for g in grid),
                "point_review": max(point) <= RISK and not missing,
                "review_with_unsettled": hi <= RISK and not missing,
                "outside_limit": omission_limit(hi, RISK) if not missing else None,
                "max_refit_change": max(
                    abs(g["with_refits"][j] - g["start"][j]) for g in grid
                ),
                "max_expansion_change": max(
                    abs(g["all"][j] - g["with_refits"][j]) for g in grid
                ),
                "flags": flags,
            }
        )
    return checks
