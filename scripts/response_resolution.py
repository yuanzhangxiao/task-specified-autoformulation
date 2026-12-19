"""Nested Bayesian evidence from event levels, time windows and complete paths."""

from __future__ import annotations

from math import comb

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, softmax

from scripts import discrepancy_calibration as dc

BINS = (1, 2, 4, 8, 16, 32)
STAGES = ("level", "means", "2", "4", "8", "16", "32", "full")
CHOICES = ("means", "4", "8", "16", "32", "full")


def window_matrix(time: np.ndarray, bins: int) -> np.ndarray:
    """Average post-initial readings in equal-duration bins, weighting by step.

    Assign each interval to its right endpoint. Omit empty bins. Dyadic
    refinement preserves the coarser averages as linear combinations even
    with irregular sampling. An observed initial value never enters a score.
    """
    t = np.asarray(time, dtype=float)
    if (
        type(bins) is not int
        or bins < 1
        or t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Expected increasing times and a positive bin count")
    step = np.diff(t)
    endpoint = (t[1:] - t[0]) / (t[-1] - t[0])
    # Stabilize assignments at equal fractions under changes of time unit.
    # Round once in duration units so a dyadic boundary belongs to the
    # same parent at all resolutions.
    ids = np.maximum(0, np.ceil(np.round(endpoint, 12) * bins).astype(int) - 1)
    _, index = np.unique(ids, return_inverse=True)
    weights = np.zeros((index.max() + 1, len(step)))
    weights[index, np.arange(len(step))] = step
    return weights / weights.sum(axis=1, keepdims=True)


def _density(x: np.ndarray, cov: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Retain the Gaussian determinant, which changes across error laws."""
    n = len(x)
    factor = np.linalg.cholesky(cov)
    z = solve_triangular(factor, x.reshape(n, -1), lower=True)
    q = np.square(z).sum(axis=0).reshape(x.shape[1:])
    return (
        -0.5 * n * np.log(2 * np.pi)
        - np.log(factor.diagonal()).sum()
        - n * np.log(scales)
        - 0.5 * q[..., None] / np.square(scales)
    )


def likelihoods(
    times: list[np.ndarray], errors: list[np.ndarray], laws: tuple[dc.Law, ...]
) -> dict[str, np.ndarray]:
    """Nested summaries for a shared law and zero measurement variance.

    Return event by output by forecast by law arrays. The overall mean 'level'
    is a single joint measurement across events. It is never reused as an
    independent observation when scoring the individual event means.
    """
    if (
        not times
        or not laws
        or len(times) != len(errors)
        or any(law.sd <= 0 or not np.isfinite(law.sd) for law in laws)
    ):
        raise ValueError("Need aligned events and positive discrepancy scales")
    shape = errors[0].shape[1:]
    if (
        len(shape) != 2
        or min(shape) < 1
        or any(
            x.shape != (len(t) - 1, *shape) or not np.isfinite(x).all()
            for t, x in zip(times, errors, strict=True)
        )
    ):
        raise ValueError("Inconsistent post-initial errors")
    out = {
        name: np.empty((1 if name == "level" else len(times), *shape, len(laws)))
        for name in STAGES
    }
    scales = np.array([v.sd for v in laws])
    groups = {}
    for i, law in enumerate(laws):
        groups.setdefault(dc.Law(law.kernel, law.length, 1.0), []).append(i)
    means = []
    variance = dict.fromkeys(groups, 0.0)
    for j, (t, x) in enumerate(zip(times, errors, strict=True)):
        maps = {str(n) if n > 1 else "means": window_matrix(t, n) for n in BINS}
        arrays = {k: np.einsum("ij,jab->iab", a, x) for k, a in maps.items()}
        means.append(arrays["means"])
        for base, idx in groups.items():
            cov = dc.covariance(t, base, 0.0)
            variance[base] += float((maps["means"] @ cov @ maps["means"].T).item())
            for k, a in maps.items():
                out[k][j][..., idx] = _density(arrays[k], a @ cov @ a.T, scales[idx])
            out["full"][j][..., idx] = _density(x, cov, scales[idx])
    avg = np.mean(means, axis=0)
    for base, idx in groups.items():
        v = np.array([[variance[base] / len(times) ** 2]])
        out["level"][0][..., idx] = _density(avg, v, scales[idx])
    if not all(np.isfinite(a).all() for a in out.values()):
        raise ValueError("Nonfinite likelihood")
    return out


def _odds(mass: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.array(
        [
            logsumexp(mass[h]) - logsumexp(mass[~h])
            if h.any() and not h.all()
            else np.nan
            for h in labels.T
        ]
    )


def _list(a: np.ndarray) -> list:
    return [float(x) if np.isfinite(x) else None for x in a]


def summarize(blocks: dict, prior: np.ndarray, labels: np.ndarray) -> dict:
    """Read successive posteriors on one fixed roster, without double counting."""
    if (
        labels.dtype != bool
        or labels.ndim != 2
        or labels.shape[0] != len(prior)
        or not np.isfinite(prior).all()
        or abs(logsumexp(prior)) > 1e-10
    ):
        raise ValueError("Expected normalized model mass and boolean labels")
    result = {}
    previous = None
    for stage in ("prior", *STAGES):
        mass = (
            prior
            if stage == "prior"
            else dc._log_mass(prior, blocks[stage].sum(axis=0))
        )
        odds = _odds(mass, labels)
        result[stage] = {
            "log_odds": _list(odds),
            "probability": np.clip(softmax(mass) @ labels, 0.0, 1.0).tolist(),
            "increment": None if previous is None else _list(odds - previous),
        }
        previous = odds
    return result


def sensitivity(arms: dict, index: int, threshold: float = 0.95) -> str:
    """Compare eight windows and full paths under both priors. No automatic edits."""
    if not 0.5 < threshold < 1 or not arms:
        raise ValueError("Expected priors and a confidence threshold above half")
    stages = [arm["path"][name] for arm in arms.values() for name in ("8", "full")]
    if any(s["log_odds"][index] is None for s in stages):
        return "no rival"
    prob = [s["probability"][index] for s in stages]
    if min(prob) >= threshold:
        return "support"
    if max(prob) <= 1 - threshold:
        return "against"
    if min(prob) <= 1 - threshold and max(prob) >= threshold:
        return "reversal"
    return "unresolved"


def attribute(
    blocks: dict, prior: np.ndarray, labels: np.ndarray, *, axis: int
) -> list | None:
    """Allocate the 8-window to full log odds increment to events or outputs.

    Average the conditional increment in every possible order using subsets.
    Skip this optional breakdown above eight groups to bound diagnostic cost.
    """
    if axis not in (0, 1):
        raise ValueError("Group by event or output")
    start, end = blocks["8"], blocks["full"]
    n = len(start) if axis == 0 else start.shape[1]
    if n > 8:
        return None
    scores = []
    for mask in range(1 << n):
        include = (mask >> np.arange(n)) & 1
        dims = [1] * 4
        dims[axis] = n
        ll = np.where(include.reshape(dims), end, start)
        scores.append(_odds(dc._log_mass(prior, ll.sum(axis=0)), labels))
    result = np.zeros((n, labels.shape[1]))
    for j in range(n):
        for mask, score in enumerate(scores):
            if not mask & (1 << j):
                result[j] += (scores[mask | (1 << j)] - score) / (
                    n * comb(n - 1, mask.bit_count())
                )
    if not np.allclose(
        result.sum(axis=0), scores[-1] - scores[0], equal_nan=True, atol=1e-7
    ):
        raise ValueError("Inconsistent log odds attribution")
    return [_list(row) for row in result]


def _performance(
    time: np.ndarray,
    actual: np.ndarray,
    prediction: np.ndarray,
    scales: np.ndarray,
) -> dict:
    """Timing refers to the largest displacement from the initial reading."""
    step = window_matrix(time, 1)[0]
    obs = (actual[1:] - actual[0]) / scales
    fitted = (prediction[1:] - actual[0]) / scales
    residual = fitted - obs
    heights, estimates = abs(obs).max(axis=0), abs(fitted).max(axis=0)
    # Report timings on observed excursions only. Earliest maximum wins ties.
    # A flat forecast has no peak. Score its time separately as a missing peak.
    active = heights > 0
    identified = active & (estimates > 0)
    shift = abs(
        time[1:][abs(obs).argmax(axis=0)] - time[1:][abs(fitted).argmax(axis=0)]
    )
    return {
        "rmse": float(np.sqrt(step @ np.square(residual).mean(axis=1))),
        "level": float(abs(step @ residual).mean()),
        "peak_magnitude": float(abs(heights - estimates).mean()),
        "peak_time": float(shift[identified].mean() / (time[-1] - time[0]))
        if identified.any()
        else None,
        "missing_peak": int((active & ~identified).sum()),
        "terminal": float(abs(residual[-1]).mean()),
    }


def inner_choice(
    blocks: dict,
    prior: np.ndarray,
    errors: list[np.ndarray],
    times: list[np.ndarray],
    held: int,
) -> dict:
    """Choose a resolution on other events before scoring event held."""
    if not 0 <= held < len(times) or len(times) != len(errors):
        raise ValueError("Invalid validation partition")
    others = [j for j in range(len(errors)) if j != held]
    if len(others) < 2:
        return {"stage": None, "reason": "Insufficient events for a second split"}
    losses = {}
    for stage in CHOICES:
        rmses = []
        for j in others:
            learn = [k for k in others if k != j]
            weights = softmax(dc._log_mass(prior, blocks[stage][learn].sum(axis=0)))
            mse = np.square(errors[j] @ weights).mean(axis=1)
            rmses.append(np.sqrt(window_matrix(times[j], 1)[0] @ mse))
        losses[stage] = float(np.mean(rmses))
    return {"stage": min(losses, key=losses.get), "inner_rmse": losses}


def leave_out(blocks: dict, prior: np.ndarray, rows: list[dict], pred: dict) -> dict:
    """Predict a whole event from the others. Score the same targets in every arm."""
    if len(rows) < 2 or len(rows) != len(blocks["full"]):
        raise ValueError("Require a separate assessment event")
    targets = pred["targets"]
    scales = np.array([pred["scales"][k] for k in targets])
    result = {}
    for stage in CHOICES:
        scores = []
        for j, row in enumerate(rows):
            ll = np.delete(blocks[stage], j, axis=0)
            mass = dc._log_mass(prior, ll.sum(axis=0))
            weights = softmax(mass)
            forecasts = np.array([v[j] for v in pred["predictions"]])
            prediction = np.einsum("m,mtk->tk", weights, forecasts)
            actual = np.column_stack([row["targets"][k] for k in targets])
            # Target density is always eight window averages. Never include
            # this event at a finer or coarser resolution in the update.
            updated = dc._log_mass(prior, ll.sum(axis=0) + blocks["8"][j])
            scores.append(
                {
                    **_performance(np.asarray(row["time"]), actual, prediction, scales),
                    "window_log_score": float(logsumexp(updated) - logsumexp(mass)),
                    "highest_weight": float(weights.max()),
                }
            )
        result[stage] = scores
    return result
