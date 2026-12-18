"""Diagnose claims and equation families by projecting ONE accepted model set."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr, ndtri
from scipy.stats import chi2


@dataclass(frozen=True)
class Region:
    """One row per observation vector. Columns follow the fixed candidate order."""

    retained: np.ndarray
    relative_p: np.ndarray
    residual_p: np.ndarray
    distances: np.ndarray
    rank: int


def gaussian_region(
    means: np.ndarray,
    observations: np.ndarray,
    *,
    draws: int,
    seed: int,
    relative_alpha: float = 0.04,
    residual_alpha: float = 0.01,
    radii: np.ndarray | None = None,
) -> Region:
    """Invert Monte Carlo likelihood-ratio tests in whitened coordinates.

    Optional radii must bound within-cell displacement in whitened Euclidean
    norm. Every point in a cell must have the same claim and family labels.
    Never estimate radii or choose alternatives from these observations.
    """
    mu, y = (np.asarray(x, float) for x in (means, observations))
    if (
        any(x.ndim != 2 or not x.size or not np.isfinite(x).all() for x in (mu, y))
        or mu.shape[1] != y.shape[1]
        or type(draws) is not int
        or draws < 1
        or not (0 < relative_alpha < relative_alpha + residual_alpha < 1)
    ):
        raise ValueError("Need aligned finite matrices, positive draws and error rates")
    m, n = mu.shape
    r = np.zeros(m) if radii is None else np.asarray(radii, float)
    if r.shape != (m,) or not np.isfinite(r).all() or np.any(r < 0):
        raise ValueError("Need one finite nonnegative bound per candidate")

    # Shared random numbers preserve exchangeability under each simple null.
    # Include self in the maximum, so an exact tie for best has p=1.
    distances = cdist(mu, mu)
    z = np.random.default_rng(seed).standard_normal((draws, n))
    scores = -cdist(y, mu, "sqeuclidean")
    if not all(np.isfinite(v).all() for v in (distances**2, scores)):
        raise ValueError("Nonfinite likelihood comparison")
    p = np.empty_like(scores)
    # Catch both shared discrepancies and extrapolation along the span.
    _, s, basis = np.linalg.svd(mu - mu[0], full_matrices=False)
    rank = int((s > s[0] * max(m, n) * np.finfo(float).eps).sum())
    q = basis[:rank]
    absolute = np.ones_like(p)
    for j, d in enumerate(distances):
        simulated = (2 * (z @ (mu - mu[j]).T) - d**2).max(axis=1)
        statistic = (scores - scores[:, [j]] - 2 * r[j] * d).max(axis=1)
        if not np.isfinite(simulated).all() or not np.isfinite(statistic).all():
            raise ValueError("Nonfinite likelihood comparison")
        smaller = np.searchsorted(np.sort(simulated), statistic, side="left")
        p[:, j] = (1 + draws - smaller) / (1 + draws)
        residual = y - mu[j]
        along = residual @ q.T
        if rank:
            lower = np.maximum(np.linalg.norm(along, axis=1) - r[j], 0)
            absolute[:, j] = chi2.sf(lower**2, rank)
        if rank < n:
            length = np.linalg.norm(residual - along @ q, axis=1)
            lower = np.maximum(length - r[j], 0)
            outside = chi2.sf(lower**2, n - rank)
            absolute[:, j] = np.minimum(absolute[:, j], outside)
    if 0 < rank < n:
        absolute = np.minimum(1, 2 * absolute)
    kept = (p > relative_alpha) & (absolute > residual_alpha)
    return Region(kept, p, absolute, distances, rank)


def _axis(
    keep: np.ndarray,
    labels: np.ndarray,
    distances: np.ndarray,
    alpha: float | None,
    power: float,
) -> dict:
    """Compare survivors with the closest rival, including rejected rivals."""
    if labels.all() or not labels.any():
        return {"status": "missing comparison"}
    if not keep.any():
        return {"status": "empty"}
    yes, no = np.flatnonzero(keep & labels), np.flatnonzero(keep & ~labels)
    status = "mixed"
    if not yes.size:
        status = "excluded"
        yes = np.flatnonzero(labels)
    if not no.size:
        status = "only supporting models"
        no = np.flatnonzero(~labels)
    if status != "mixed" and alpha is None:
        return {"status": status}
    gaps = distances[np.ix_(yes, no)]
    i, j = np.unravel_index(np.argmin(gaps), gaps.shape)
    d = float(gaps[i, j])
    result = {
        "status": status,
        "pair": [int(yes[i]), int(no[j])],
        "distance": d,
        "design": "identical predictions" if d == 0 else "no power certificate",
    }
    if alpha is not None:
        # Simple vs simple normal power caps any uniform composite guarantee.
        result["max_power"] = float(ndtr(d + ndtri(alpha)))
        if d and result["max_power"] < power:
            result["design"] = "insufficient power"
    return result


def _defer(result: dict) -> bool:
    return result.get("design") in {"identical predictions", "insufficient power"}


def diagnose(
    retained: np.ndarray,
    satisfies: np.ndarray,
    original: np.ndarray,
    distances: np.ndarray,
    *,
    gaussian_alpha: float | None = None,
    desired_power: float = 0.8,
) -> dict:
    """Attribute incompatibility within a fixed comparison, allowing both causes.

    satisfies[j,i] includes the polarity of requirement i. Original membership
    and the requirements are separate predicates. Pass gaussian_alpha only
    for known whitened Gaussian distances between represented point forecasts.
    """
    keep, claims, family = map(np.asarray, (retained, satisfies, original))
    d = np.asarray(distances, float)
    m = keep.size
    if (
        not m
        or keep.shape != (m,)
        or family.shape != (m,)
        or claims.ndim != 2
        or not claims.size
        or len(claims) != m
        or any(x.dtype != bool for x in (keep, claims, family))
        or d.shape != (m, m)
        or not np.isfinite(d).all()
        or (d < 0).any()
        or np.any(d.diagonal())
        or not np.array_equal(d, d.T)
        or (gaussian_alpha is not None and not 0 < gaussian_alpha < desired_power < 1)
    ):
        raise ValueError("Expected aligned Boolean masks and pairwise distances")

    def axis(labels: np.ndarray) -> dict:
        return _axis(keep, labels, d, gaussian_alpha, desired_power)

    all_met = claims.all(axis=1)
    spec, base = axis(all_met), axis(family)
    reject_s, reject_f = (x["status"] == "excluded" for x in (spec, base))
    if not keep.any():
        action = "check wider family and observation assumptions"
    elif reject_s and reject_f:
        action = "review both"
    elif reject_s:
        action = "review specification"
    elif reject_f:
        action = "expand family"
    elif not (all_met & family).any():
        action = "missing joint support"
    elif not (keep & all_met & family).any():
        action = "either revision"
    elif "missing comparison" in (spec["status"], base["status"]):
        action = "missing comparison"
    elif "mixed" in (spec["status"], base["status"]):
        action = "retain alternatives"
    else:
        action = "keep original"
    # A statistical exclusion is still recorded. Withhold a challenge if
    # some surviving explanation has a hard-to-separate compliant rival.
    issues = {"specification": spec, "family": base}
    challenges = [k for k, v in issues.items() if v["status"] == "excluded"]
    defer = [k for k, v in issues.items() if _defer(v)]
    review = [k for k in challenges if k not in defer]
    guarded = action
    if defer and (challenges or action == "keep original"):
        guarded = {
            (): "seek distinguishing data",
            ("family",): "expand family",
            ("specification",): "review specification",
            ("specification", "family"): "review both",
        }[tuple(review)]
    return {
        "action": guarded,
        "before_power_check": action,
        "recommend_review": review,
        "need_better_data": defer,
        "survivors": np.flatnonzero(keep).tolist(),
        "specification": spec,
        "family": base,
        "claims": [axis(c) for c in claims.T],
    }
