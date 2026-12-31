"""Independent prefix projection and noise example, separate from the fitter.

Grid equality and linearly interpolated forcing, fixed designs, exact starts
and common latent preparation are assumptions. Match every measured start.
Only the optional Gaussian calculation uses a noise model. It acts on a
fixed design, never on post-selection adaptive matches.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from math import exp, fsum, isfinite, log, log1p

from scipy.stats import chi2


@dataclass(frozen=True)
class Block:
    """A same-visible-history class, split by the remaining supplied histories."""

    y: tuple[float, ...]
    weights: tuple[float, ...]
    full: tuple[int, ...]

    def __post_init__(self):
        if (
            not self.y
            or len(self.y) != len(self.weights)
            or len(self.y) != len(self.full)
            or not all(isfinite(x) for x in self.y)
            or not all(isfinite(w) and w > 0 for w in self.weights)
        ):
            raise ValueError("Unusable prefix block")

    def between(self, weights: tuple[float, ...]) -> tuple[float, int]:
        """Squared variation between full histories, removing replicate scatter."""
        cells = defaultdict(list)
        for i, k in enumerate(self.full):
            cells[k].append(i)
        offset = self.y[0]
        centered = [y - offset for y in self.y]
        mean = fsum(w * y for w, y in zip(weights, centered, strict=True)) / fsum(
            weights
        )
        ss = []
        for indices in cells.values():
            size = fsum(weights[i] for i in indices)
            delta = fsum(weights[i] * (centered[i] - mean) for i in indices)
            ss.append(delta**2 / size)
        return fsum(ss) if len(cells) > 1 else 0.0, len(cells) - 1

    def total(self) -> float:
        """Best squared loss under a common prediction at this knot."""
        offset = self.y[0]
        obs = [v - offset for v in self.y]
        avg = fsum(w * v for w, v in zip(self.weights, obs, strict=True)) / fsum(
            self.weights
        )
        return fsum(w * (v - avg) ** 2 for w, v in zip(self.weights, obs, strict=True))


def blocks(
    rows: list[dict], target: str, visible: set[str], available: set[str]
) -> list[Block]:
    """Partition by exact numeric prefixes. Caller supplies approved varying roles.

    Lines ending at the comparison time matter. A piecewise constant, left-held
    rule would require its own convention. Fixed covariates always match.
    """
    if not rows or not visible <= available:
        raise ValueError("Invalid supplied scope")
    groups = defaultdict(list)
    names = sorted(rows[0]["targets"])
    for row in rows:
        t = row["time"]
        y = row["targets"]
        signals = row["inputs"] | row["auxiliaries"]
        fixed = tuple(sorted(row["covariates"].items()))
        if (
            sorted(y) != names
            or target not in y
            or not available <= signals.keys()
            or len(t) < 2
            or any(left >= right for left, right in pairwise(t))
            or any(
                len(v) != len(t) or not all(map(isfinite, v))
                for v in (*y.values(), *signals.values())
            )
            or not all(map(isfinite, t))
            or not all(isfinite(v) for _, v in fixed)
        ):
            raise ValueError("Need complete finite dense observations and forcing")
        key = fixed, tuple(y[k][0] for k in names)
        prefix = tuple(zip(t, *(signals[k] for k in sorted(visible)), strict=True))
        omitted = tuple(tuple(signals[k]) for k in sorted(available - visible))
        weight = 1 / (len(rows) * len(names) * (len(t) - 1))
        for j in range(1, len(t)):
            other = tuple(v[: j + 1] for v in omitted)
            groups[key, prefix[: j + 1]].append((y[target][j], weight, other))
    result = []
    for group in groups.values():
        if len(group) > 1:
            obs, weights, rest = zip(*group, strict=True)
            labels = {v: i for i, v in enumerate(sorted(set(rest)))}
            result.append(Block(obs, weights, tuple(labels[v] for v in rest)))
    return result


def projection(groups: list[Block], scale: float) -> dict:
    """NMSE contribution, including and excluding discrepancies between replicas."""
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Need positive target SD")
    parts = [g.between(g.weights) for g in groups]
    return {
        "bound": fsum(g.total() for g in groups) / scale**2,
        "between": fsum(ss for ss, _ in parts) / scale**2,
        "df": sum(df for _, df in parts),
        "groups": len(groups),
        "peak_sd": max(((max(g.y) - min(g.y)) / scale for g in groups), default=0.0),
    }


def noise_example(
    groups: list[Block],
    sd: float,
    *,
    prior_scale: float = 1.0,
    prior_effect: float = 0.5,
) -> dict:
    """An illustration for iid known SD and one predeclared contrast space only.

    The alternative prior is isotropic Gaussian with SD prior_scale in noise
    units on orthonormal between-history contrasts. The common mean is removed.
    Neither number is a posterior probability of a named graph or mechanism.
    """
    if not (0 < sd < 1e150 and 0 < prior_scale < 1e100 and 0 < prior_effect < 1):
        raise ValueError("Need finite noise scale and a proper explicit prior")
    parts = [g.between((1.0,) * len(g.y)) for g in groups]
    df = sum(d for _, d in parts)
    if not df:
        return {"status": "no_independent_contrast", "df": 0}
    statistic = fsum(v for v, _ in parts) / sd / sd
    r = prior_scale**2
    log_bf = 0.5 * (statistic * (r / (1 + r)) - df * log1p(r))
    odds = log_bf + log(prior_effect) - log1p(-prior_effect)
    if not all(map(isfinite, (statistic, log_bf, odds))):
        raise ArithmeticError("Contrast outside numerical scope")
    a = exp(-abs(odds))
    return {
        "status": "illustration",
        "df": df,
        "statistic": statistic,
        "null_tail": float(chi2.sf(statistic, df)),
        "log_bf10": log_bf,
        "prior_scale": prior_scale,
        "prior_effect": prior_effect,
        "posterior_contrast": (1 if odds >= 0 else a) / (1 + a),
    }
