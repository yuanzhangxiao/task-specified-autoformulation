"""Composite Gaussian forecast checks with unknown AR(1) noise.

The predictor integrates a proper finite noise prior using the joint density.
The *test* permits a continuous nuisance class, including values absent from
the predictor. Conditioning on one noisy outcome per event avoids assuming a
stationary initial distribution in the test.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import log

import numpy as np
from scipy.special import logsumexp

from .bayes import Branch, normalize

NOISE = tuple(
    (rho, sd)
    for rho in (-0.8, -0.4, 0.0, 0.4, 0.8, 0.95)
    for sd in (0.5, 1.0, 2.0, 4.0)
)


def _layout(y, branch: Branch, lengths: tuple[int, ...]):
    if (
        not lengths
        or min(lengths) < 2
        or any(type(t) is not int for t in lengths)
        or sum(lengths) != len(branch.mu)
    ):
        raise ValueError("Need at least two noisy samples per trajectory")
    obs = np.asarray(y, float)
    if (
        obs.ndim not in {1, 2}
        or obs.shape[-1] != sum(lengths)
        or not np.isfinite(obs).all()
    ):
        raise ValueError("Invalid noise model observations")
    start = np.cumsum((0, *lengths[:-1]))
    follow = np.setdiff1d(np.arange(sum(lengths)), start)
    return obs - branch.mu, start, follow


def _project(d, design):
    if design.shape[1] == 0:
        return d
    q, _ = np.linalg.qr(design, mode="reduced")
    return d - (d @ q) @ q.T


def upper(y, branch: Branch, lengths: tuple[int, ...]) -> np.ndarray:
    """Upper log likelihood of all gains, AR coefficients and innovation SDs.

    Condition on each event's first post-start observation. Relax the coefficient
    shared across present and lagged design into two unrelated coefficient vectors.
    Common normalizing constants are omitted, as in predictive().
    """
    d, _, ix = _layout(y, branch, lengths)
    z = branch.loadings
    if branch.envelope is not None:
        z = np.column_stack((z, branch.envelope))
    x = np.column_stack((z[ix], z[ix - 1]))
    r = _project(d[..., ix], x)
    v = _project(d[..., ix - 1], x)
    norm = np.sum(v * v, axis=-1)
    a = np.divide((r * v).sum(axis=-1), norm, out=np.zeros_like(norm), where=norm > 0)
    residual = r - np.clip(a, -1.0, 1.0)[..., None] * v
    n = len(ix)
    rss = (residual**2).sum(axis=-1)
    # If the density can blow up as the scale goes to zero, abstain.
    floor = 1e-22 * (1.0 + np.sum(d**2, axis=-1))
    with np.errstate(divide="ignore"):
        return -0.5 * n * (1.0 + np.log(np.where(rss > floor, rss / n, 0.0)))


def _integrate(residual, loadings):
    """Gaussian integral with independent standard-normal parameter coordinates."""
    v, s, _ = np.linalg.svd(loadings, full_matrices=False)
    projection = residual @ v
    return -0.5 * (
        np.sum((residual - projection @ v.T) ** 2, axis=-1)
        + np.sum(projection**2 / (1.0 + s**2), axis=-1)
        + np.log1p(s**2).sum()
    )


def predictive(
    y,
    branch: Branch,
    lengths: tuple[int, ...],
    noise: tuple[tuple[float, float], ...] = NOISE,
) -> tuple[np.ndarray, np.ndarray]:
    """Marginal log densities of the full observations and the conditioning rows."""
    d, start, ix = _layout(y, branch, lengths)
    z = branch.loadings
    if not noise or any(not -1 < rho < 1 or not 0 < sd < np.inf for rho, sd in noise):
        raise ValueError("Invalid predictive covariance grid")
    initial = []
    joint = []
    for rho, sd in noise:
        sd_step = sd * np.sqrt(1.0 - rho * rho)
        first = d[..., start] / sd
        phi = z[start] / sd
        init_log_volume = len(start) * log(sd)
        initial.append(_integrate(first, phi) - init_log_volume)
        obs = np.concatenate(
            (first, (d[..., ix] - rho * d[..., ix - 1]) / sd_step), axis=-1
        )
        design = np.vstack((phi, (z[ix] - rho * z[ix - 1]) / sd_step))
        joint.append(_integrate(obs, design) - init_log_volume - len(ix) * log(sd_step))
    return tuple(logsumexp(rows, axis=0) - log(len(noise)) for rows in (joint, initial))


@dataclass(frozen=True)
class Report:
    log_posterior: np.ndarray
    log_predictive: np.ndarray
    upper: np.ndarray
    rejected: np.ndarray
    outside_posterior: np.ndarray


def assess(
    y,
    bank: tuple[Branch, ...],
    lengths: tuple[int, ...],
    log_prior: np.ndarray,
    *,
    alpha: float = 0.05,
    outside: Branch | None = None,
    reserve: float = 0.0,
    noise: tuple[tuple[float, float], ...] = NOISE,
) -> Report:
    """Use one conditional predictive density against all continuous profiles."""
    if (
        not 0 < alpha < 1
        or not 0 <= reserve < 1
        or (outside is None) != (reserve == 0)
        or len({b.name for b in bank}) != len(bank)
        or not bank
        or np.shape(log_prior)[-1] != len(bank)
    ):
        raise ValueError("Invalid assessment")
    lp = normalize(log_prior)
    full0, anchor0 = zip(*(predictive(y, b, lengths, noise) for b in bank), strict=True)
    full = lp + np.stack(full0, axis=-1)
    anchor = lp + np.stack(anchor0, axis=-1)
    joint = logsumexp(full, axis=-1)
    given = logsumexp(anchor, axis=-1)
    extra = np.zeros_like(joint)
    if outside is not None:
        q, first = predictive(y, outside, lengths, noise)
        joint = np.logaddexp(joint + log(1.0 - reserve), q + log(reserve))
        given = np.logaddexp(given + log(1.0 - reserve), first + log(reserve))
        extra = np.exp(q + log(reserve) - joint)
    prediction = joint - given
    cap = np.stack([upper(y, b, lengths) for b in bank], axis=-1)
    if not np.isfinite(prediction).all() or np.isnan(cap).any():
        raise ValueError("Invalid likelihood arithmetic")
    rejected = (prediction[..., None] - cap) > -log(alpha) + 1e-9
    return Report(normalize(full), prediction, cap, rejected, extra)
