"""Assess related claims from one joint distribution over competing models."""

import numpy as np
from scipy.special import logsumexp


def log_posterior(log_mass: np.ndarray) -> np.ndarray:
    """Normalize one or more vectors of log masses along the model axis."""
    m = np.asarray(log_mass, float)
    if not m.ndim or not m.shape[-1] or not np.isfinite(m.max(axis=-1)).all():
        raise ValueError("Each experiment needs finite model support")
    centered = m - m.max(axis=-1, keepdims=True)
    return centered - logsumexp(centered, axis=-1, keepdims=True)


def probabilities(log_weights: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Sum normalized model probabilities over each claim's satisfying set."""
    w, h = np.asarray(log_weights, float), np.asarray(truth)
    if (
        not w.ndim
        or h.ndim != 2
        or h.dtype != bool
        or w.shape[-1] != len(h)
        or not np.allclose(logsumexp(w, axis=-1), 0, atol=1e-9)
    ):
        raise ValueError("Expected normalized log weights and aligned Boolean claims")
    return np.clip(np.exp(w) @ h.astype(float), 0, 1)


def _compare(prior, log_like, mask, groups):
    """Compare two mixtures, including design-induced observational equivalence."""
    if len(prior):
        prior = prior / prior.sum()
    groups = np.unique(groups, return_inverse=True)[1].ravel()
    base = float(prior[mask].sum())
    if not mask.any() or mask.all():
        return {
            "status": "missing competitor",
            "prior": base,
            "posterior": None,
            "log_bf": None,
        }

    def distribution(subset):
        w = prior[subset] / prior[subset].sum()
        return np.bincount(groups[subset], weights=w, minlength=len(groups)), float(
            logsumexp(np.log(w) + log_like[subset])
        )

    yes, a = distribution(mask)
    no, b = distribution(~mask)
    same = bool(np.allclose(yes, no, rtol=1e-12, atol=0))
    weights = log_posterior(np.log(prior) + log_like)
    return {
        "prior": base,
        "posterior": float(np.exp(weights[mask]).sum().clip(0, 1)),
        "log_bf": 0.0 if same else a - b,
        "status": "same predictions" if same else "compared",
    }


def joint(truth: np.ndarray, log_like: np.ndarray, groups: np.ndarray) -> dict:
    """Weight each attainable claim vector equally and split within it."""
    h = np.asarray(truth)
    ll = np.asarray(log_like, float)
    if (
        h.ndim != 2
        or h.dtype != bool
        or not h.size
        or ll.shape != (len(h),)
        or not np.isfinite(ll).all()
        or np.shape(groups) != ll.shape
    ):
        raise ValueError("Invalid joint hypothesis table")
    _, index, counts = np.unique(h, axis=0, return_inverse=True, return_counts=True)
    prior = 1 / (len(counts) * counts[index.ravel()])
    groups = np.unique(groups, return_inverse=True)[1].ravel()
    weights = log_posterior(np.log(prior) + ll)
    conditional = []
    for i in range(h.shape[1]):
        keep = np.delete(h, i, axis=1).all(axis=1)
        conditional.append(_compare(prior[keep], ll[keep], h[keep, i], groups[keep]))
    return {
        "comparisons": [_compare(prior, ll, mask, groups) for mask in h.T],
        "given_others": conditional,
        "all": _compare(prior, ll, h.all(axis=1), groups),
        "patterns": len(counts),
        "distinct_predictions": len(set(groups)),
        "prior": prior.tolist(),
        "log_weights": weights.tolist(),
    }


def assess(
    times: list,
    measured: list,
    predictions: list,
    scales: np.ndarray,
    truth: np.ndarray,
    sd: float,
    length: float,
    spread: float,
) -> dict:
    """Score a finite bank on common observations with per-output calibration.

    Arrays for each event have shape time by target (by forecast). Condition on
    the first row. Remove a shared offset per output after whitening, then
    integrate over an independent positive readout gain per output.
    """
    from scipy.stats import chi2

    from scripts.specification_contrast import log_bf, whiten

    if not times or len(scales) == 0 or np.any(np.asarray(scales) <= 0):
        raise ValueError("Expected events and positive output scales")
    log_like = np.zeros(len(truth))
    residual = np.zeros(len(truth))
    df = np.zeros(len(truth))
    for j, scale in enumerate(scales):
        chunks, raw = [], []
        for t, y, m in zip(times, measured, predictions, strict=True):
            t = np.asarray(t)
            if (
                t.ndim != 1
                or len(t) < 3
                or not np.all(np.diff(t) > 0)
                or np.shape(y) != (len(t), len(scales))
                or np.shape(m) != (*y.shape, len(truth))
            ):
                raise ValueError("Misaligned outcome and locked forecasts")
            cols = np.column_stack((np.ones(len(t)), y[:, j], m[:, j, :]))
            raw.append(cols[1:, 1:])
            chunks.append(whiten(t[1:], cols[1:], scale * sd, (t[-1] - t[0]) * length))
        data = np.vstack(chunks)
        const, out = data[:, 0], data[:, 1:]
        out = out - np.outer(const, (const @ out) / (const @ const))
        out[:, np.ptp(np.vstack(raw), axis=0) == 0] = 0
        obs, means = out[:, 0], out[:, 1:]
        score = obs @ means
        energy = np.sum(means**2, axis=0)
        log_like += log_bf(score, energy, sd=spread, positive=True)
        # Even the unbounded least-squares calibration must fit for a model
        # to be plausible. Use this as an upper-tail warning only.
        live = energy > 0
        fitted_gain = np.divide(score, energy, out=np.zeros_like(score), where=live)
        residual += np.sum((obs[:, None] - means * fitted_gain) ** 2, axis=0)
        df += len(obs) - 1 - live.astype(int)

    if np.any(df <= 0):
        raise ValueError("Too few outcomes after removing the shared calibration")
    # Compare the same post-initial predictions up to one constant offset
    # per output, shared across events. This is a sufficient equality check.
    all_values = np.vstack([x[1:] for x in predictions])
    bank = (all_values - all_values[0]).reshape(-1, len(truth)).T
    # One value per unique byte vector. Normalize signed zeros first.
    ids = {}
    groups = [ids.setdefault((row + 0.0).tobytes(), len(ids)) for row in bank]
    return joint(truth, log_like, groups) | {
        "sd": sd,
        "length": length,
        "gain_spread": spread,
        "max_tail": float(chi2.sf(residual, df).max()),
        "best_residual_ratio": float(np.min(residual / df)),
    }


def separating_basis(
    null: np.ndarray, rival: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """From whitened forecast rows find directions added beyond the null span.

    The affine hull accounts for arbitrary common coefficients. Use only
    prespecified predictions here, never measured outcomes.
    """
    if (
        null.ndim != 2
        or rival.ndim != 2
        or not null.size
        or not rival.size
        or null.shape[1] != rival.shape[1]
    ):
        raise ValueError("Need nonempty, aligned null and alternative predictions")
    anchor = null[0]
    base, extra = null - anchor, rival - anchor
    ref = np.vstack((base, extra))
    if not np.isfinite(ref).all():
        raise ValueError("Nonfinite forecast")
    tol = np.finfo(float).eps * max(ref.shape) * np.linalg.norm(ref)

    def span(rows):
        _, values, vectors = np.linalg.svd(rows, full_matrices=False)
        return vectors[values > tol].T

    q = span(base)
    return anchor, span(extra - (extra @ q) @ q.T)
