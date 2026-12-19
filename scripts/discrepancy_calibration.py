"""Separate a known observation law from uncertainty in frozen ODE forecasts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr, softmax


@dataclass(frozen=True)
class Law:
    """Discrepancy SD in fitting-scale units and length as a duration fraction."""

    kernel: str
    length: float
    sd: float


def covariance(time: np.ndarray, law: Law, noise_sd: float) -> np.ndarray:
    """Post-initial covariance, conditional on exact supplied initial readings."""
    t = np.asarray(time, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or not (np.diff(t) > 0).all()
        or not np.isfinite([law.length, law.sd, noise_sd]).all()
        or law.length <= 0
        or min(law.sd, noise_sd) < 0
        or max(law.sd, noise_sd) == 0
    ):
        raise ValueError("Invalid times, length or error scales")
    r = np.abs(t[1:, None] - t[None, 1:]) / ((t[-1] - t[0]) * law.length)
    if law.kernel == "matern32":
        r *= np.sqrt(3.0)
        kernel = (1 + r) * np.exp(-r)
    elif law.kernel == "exp":
        kernel = np.exp(-r)
    else:
        raise ValueError("Unknown kernel")
    return law.sd**2 * kernel + noise_sd**2 * np.eye(len(r))


def log_laws(
    time: np.ndarray, residuals: np.ndarray, *, noise_sd: float, laws: tuple[Law, ...]
) -> np.ndarray:
    """Normalized log densities. Replace time axis by last law axis."""
    x = np.asarray(residuals, dtype=float)
    if (
        not laws
        or not x.size
        or not x.ndim
        or x.shape[0] != len(time) - 1
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite post-initial residuals and nonempty laws")
    n = x.shape[0]
    cache = {}
    output = []
    for law in laws:
        # When measurement error is zero, all SDs reuse a correlation solve.
        if noise_sd == 0:
            if not np.isfinite(law.sd) or law.sd <= 0:
                raise ValueError("Positive discrepancy scale needed for a density")
            base, sd = Law(law.kernel, law.length, 1.0), law.sd
        else:
            base, sd = law, 1.0
        if base not in cache:
            factor = np.linalg.cholesky(covariance(time, base, noise_sd))
            w = solve_triangular(factor, x.reshape(n, -1), lower=True)
            cache[base] = (np.square(w).sum(axis=0), np.log(factor.diagonal()).sum())
        q, log_det = cache[base]
        output.append(
            -0.5 * (n * np.log(2 * np.pi) + q / sd**2) - log_det - n * np.log(sd)
        )
    y = np.stack(output, axis=-1).reshape(*x.shape[1:], len(laws))
    if not np.isfinite(y).all():
        raise ValueError("Unresolved Gaussian density")
    return y


@dataclass(frozen=True)
class Family:
    """One shared law per output. Integrate amplitude changes within each event."""

    laws: tuple[Law, ...]
    amplitudes: tuple[tuple[float, float], ...] = ((1.0, 1.0),)

    def __post_init__(self):
        a = np.asarray(self.amplitudes, float)
        if (
            not self.laws
            or not self.amplitudes
            or a.ndim != 2
            or a.shape[1] != 2
            or not np.isfinite(a).all()
            or a.min() <= 0
            or abs(a[:, 1].sum() - 1) > 1e-12
        ):
            raise ValueError("Expected a nonempty grid and positive amplitude prior")

    def components(self) -> tuple[Law, ...]:
        return tuple(
            Law(x.kernel, x.length, x.sd * f)
            for x in self.laws
            for f, _ in self.amplitudes
        )


def families() -> dict[str, Family]:
    """Specify all alternatives in normalized coordinates before scoring."""
    grid = tuple(
        Law(k, length, 2.0**p)
        for k in ("exp", "matern32")
        for length in (0.0125, 0.05, 0.2, 0.8)
        for p in range(-12, 3)
    )
    return {
        **{
            f"fixed_{s}_{length}": Family((Law("exp", length, s),))
            for s in (0.25, 0.1, 0.5)
            for length in (0.05, 0.2)
        },
        "shared": Family(grid),
        "varying": Family(grid, ((0.25, 0.2), (1.0, 0.6), (4.0, 0.2))),
    }


def event_likelihood(
    time: np.ndarray, error: np.ndarray, family: Family, noise_sd: float
) -> np.ndarray:
    """Integrate one amplitude per output and event, retaining model and law axes."""
    if error.ndim != 3:
        raise ValueError("Need residuals by time, output, model")
    ll = log_laws(time, error, noise_sd=noise_sd, laws=family.components())
    prob = np.array([w for _, w in family.amplitudes])
    return logsumexp(ll.reshape(*ll.shape[:-1], -1, len(prob)) + np.log(prob), axis=-1)


def posterior(
    log_prior: np.ndarray, ll: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Integrate independent uniform law priors conditional on one shared model."""
    if (
        ll.ndim != 4
        or not ll.size
        or log_prior.shape != (ll.shape[2],)
        or not np.isfinite(ll).all()
        or not np.isfinite(log_prior).all()
        or abs(logsumexp(log_prior)) > 1e-10
    ):
        raise ValueError("Invalid prior or event by output by model by law array")
    given = ll.sum(axis=0)
    model = _log_mass(log_prior, given)
    return softmax(model), softmax(given, axis=-1), float(logsumexp(model))


def _log_mass(prior: np.ndarray, given: np.ndarray) -> np.ndarray:
    return prior + (logsumexp(given, axis=-1) - np.log(given.shape[-1])).sum(axis=0)


def _odds(prior: np.ndarray, ll: np.ndarray, labels: np.ndarray) -> list[float | None]:
    """Keep log odds even for probabilities smaller than floating precision."""
    mass = _log_mass(prior, ll.sum(axis=0))
    return [
        float(logsumexp(mass[group]) - logsumexp(mass[~group]))
        if group.any() and not group.all()
        else None
        for group in labels.T
    ]


def _weights(mass: np.ndarray, amplitude: np.ndarray, scales: np.ndarray):
    """Collapse mixture components with identical marginal SDs."""
    sd, index = np.unique(scales, return_inverse=True)
    weights = np.zeros((len(mass), len(sd)))
    for j, w in enumerate(amplitude):
        np.add.at(weights.T, index[j :: len(amplitude)], mass.T * w)
    return sd, weights


def _mean_interval(shifts: np.ndarray, sd: np.ndarray, weight: np.ndarray) -> dict:
    """Central 90% interval for the sample mean, centered at the observation."""

    def cdf(x):
        return float(np.sum(weight * ndtr((x - shifts[:, None]) / sd)))

    low = float(shifts.min() - 4 * sd.max())
    high = float(shifts.max() + 4 * sd.max())
    a, b = [brentq(lambda x, p=p: cdf(x) - p, low, high) for p in (0.05, 0.95)]
    return {
        "mean_pit": cdf(0.0),
        "mean_covered": bool(a <= 0 <= b),
        "mean_width": b - a,
        "mean_interval_score": b - a + 20 * max(a, -b, 0.0),
    }


def _diagnostics(
    time: np.ndarray,
    errors: np.ndarray,
    family: Family,
    noise_sd: float,
    weights: np.ndarray,
    conditional: np.ndarray,
) -> list[dict]:
    """Check probability integral transforms using only other events for weights."""
    components = family.components()
    amp = np.array([w for _, w in family.amplitudes])
    point = np.hypot([law.sd for law in components], noise_sd)
    cor = {}
    means = []
    for law in components:
        unit = Law(law.kernel, law.length, 1.0)
        if unit not in cor:
            cor[unit] = float(covariance(time, unit, 0.0).mean())
        means.append(np.sqrt(cor[unit] * law.sd**2 + noise_sd**2 / len(errors)))
    out = []
    for i, x in enumerate(errors.transpose(1, 0, 2)):
        # x = predicted minus actual, so the observed quantity is zero here.
        mass = weights[:, None] * conditional[i]
        sd, w = _weights(mass, amp, point)
        pit = np.einsum("tms,ms->t", ndtr(-x[:, :, None] / sd), w)
        mean_sd, mw = _weights(mass, amp, np.array(means))
        out.append(
            {
                "point_coverage": float(np.mean((pit >= 0.05) & (pit <= 0.95))),
                "mean_discrepancy_sd": float(
                    (mass.sum(axis=0)[:, None] * amp).ravel()
                    @ np.array([law.sd for law in components])
                ),
                **_mean_interval(x.mean(axis=0), mean_sd, mw),
            }
        )
    return out


def assess(
    times: list[np.ndarray],
    errors: list[np.ndarray],
    labels: np.ndarray,
    priors: dict[str, np.ndarray],
    family: Family,
    *,
    noise_sd: float,
) -> dict:
    """Separate leave-one-event-out scores from the single full posterior."""
    if (
        len(times) < 2
        or not priors
        or labels.ndim != 2
        or labels.dtype != bool
        or any(e.ndim != 3 or e.shape[2] != len(labels) for e in errors)
    ):
        raise ValueError("Need two or more aligned events, labels and model priors")
    ll = np.stack(
        [
            event_likelihood(t, e, family, noise_sd)
            for t, e in zip(times, errors, strict=True)
        ]
    )
    claims = np.column_stack((labels.all(axis=1), labels))
    results = {}
    for name, prior in priors.items():
        w, _, total = posterior(prior, ll)
        checks = []
        for j, (t, e) in enumerate(zip(times, errors, strict=True)):
            others = np.delete(ll, j, axis=0)
            model, conditional, base = posterior(prior, others)
            diagnostics = _diagnostics(t, e, family, noise_sd, model, conditional)
            checks.append(
                {
                    "log_score": (total - base) / (e.shape[0] * e.shape[1]),
                    "outputs": diagnostics,
                    "before": np.clip(model @ claims, 0.0, 1.0).tolist(),
                }
            )
        results[name] = {
            "all_once": np.clip(w @ claims, 0.0, 1.0).tolist(),
            "log_odds": _odds(prior, ll, labels),
            "checks": checks,
        }
    return results


def resolution_check(
    times: list[np.ndarray],
    errors: list[np.ndarray],
    labels: np.ndarray,
    prior: np.ndarray,
    family: Family,
    *,
    noise_sd: float,
    stride: int,
) -> dict:
    """Drop interior times only. Retain the full event span and the same fits."""
    if type(stride) is not int or stride < 1:
        raise ValueError("Expected positive integer stride")
    blocks = []
    for t, x in zip(times, errors, strict=True):
        if len(t) != len(x) + 1:
            raise ValueError("Unaligned time grid")
        index = np.r_[np.arange(0, len(t) - 1, stride), len(t) - 1]
        blocks.append(event_likelihood(t[index], x[index[1:] - 1], family, noise_sd))
    ll = np.stack(blocks)
    w, _, _ = posterior(prior, ll)
    return {
        "all_once": np.clip(
            w @ np.column_stack((labels.all(axis=1), labels)), 0.0, 1.0
        ).tolist(),
        "log_odds": _odds(prior, ll, labels),
    }
