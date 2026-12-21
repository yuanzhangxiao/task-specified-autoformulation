"""Compare local corrections on complete training events at a frozen parent.

Only the coefficients of a first-order perturbation are left out by event.
The parent itself may already have seen every event. This is a decision about
where to spend computation, never an estimate of generalization error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RIDGE = 0.001
FLOOR = 1e-12
ACTIONS = ("keep", "refit", "starter", "ask")


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values))


def compare(old: np.ndarray, new: np.ndarray, floor: float) -> dict:
    """A paired one-standard-error heuristic. No sampling guarantee is implied."""
    gains = old - new
    gain = _mean(gains)
    spread = float(np.std(gains, ddof=1) / np.sqrt(len(gains)))
    return {
        "gain": gain,
        "paired_se": spread,
        "wins": int((gains > floor).sum()),
        "passes": bool((gains > floor).sum() >= 2 and gain > max(floor, spread)),
    }


@dataclass
class Panel:
    """Residuals and responses are normalized by output SD and sqrt(event size)."""

    residual: np.ndarray
    sizes: tuple[int, ...]
    refit: np.ndarray
    floor: float = FLOOR

    def __post_init__(self):
        n = sum(self.sizes)
        if (
            len(self.sizes) < 3
            or min(self.sizes) <= 0
            or self.residual.shape != (n,)
            or self.refit.ndim != 2
            or self.refit.shape[0] != n
            or not np.isfinite(self.residual).all()
            or not np.isfinite(self.refit).all()
            or not np.isfinite(self.floor)
            or self.floor < 0
        ):
            raise ValueError("Need three or more aligned finite events")
        self.bounds = np.cumsum((0, *self.sizes))
        self.original = np.add.reduceat(self.residual**2, self.bounds[:-1])
        self.floor = max(self.floor, FLOOR)

    def scores(self, directions: np.ndarray) -> np.ndarray:
        """Rescale columns on each fitting subset. Never solve for a held-out row."""
        x = np.column_stack((self.refit, directions))
        if not np.isfinite(x).all():
            raise ValueError("Invalid sensitivity")
        if x.shape[1] == 0:
            return self.original.copy()
        blocks = [
            (x[i:j], self.residual[i:j])
            for i, j in zip(self.bounds[:-1], self.bounds[1:], strict=True)
        ]
        gram = [a.T @ a for a, _ in blocks]
        rhs = [a.T @ y for a, y in blocks]
        losses = []
        for i, (a, y) in enumerate(blocks):
            # Sum the other blocks directly to avoid cancellation at an input
            # that occurs only in this event. A direction absent elsewhere
            # receives exactly zero weight.
            g = sum(m for j, m in enumerate(gram) if j != i)
            r = sum(m for j, m in enumerate(rhs) if j != i)
            norm = np.sqrt(np.diag(g))
            use = norm > 0
            d = norm[use]
            system = g[np.ix_(use, use)] / d[:, None] / d
            b = np.linalg.solve(system + RIDGE * np.eye(len(d)), r[use] / d)
            error = y - a[:, use] @ (b / d)
            losses.append(float(error @ error))
        if not np.isfinite(losses).all():
            raise ArithmeticError("Unresolved local prediction")
        return np.array(losses)

    def base(self) -> dict:
        return {
            "keep": self.original,
            "refit": self.scores(np.empty((self.residual.size, 0))),
        }

    def site(self, simple: np.ndarray, extra: np.ndarray) -> dict:
        """Nested alternatives at one site. The flexible correction is diagnostic."""
        if not simple.shape[1] or not extra.shape[1]:
            raise ValueError("Empty starter or flexible directions")
        return {
            "starter": self.scores(simple),
            "ask": self.scores(np.column_stack((simple, extra))),
        }


def decide(base: dict, sites: dict, floor: float = FLOOR) -> dict:
    """Expand only when the best flexible score beats every cheaper best score."""
    if set(base) != set(ACTIONS[:2]) or any(
        set(v) != set(ACTIONS[2:]) for v in sites.values()
    ):
        raise ValueError("Incomplete action comparison")
    n = len(base["keep"])
    if n < 3 or not np.isfinite(floor) or floor < 0:
        raise ValueError("Need multiple events and a finite tolerance")
    floor = max(floor, FLOOR)
    scores = {}
    history = {}
    chosen = "keep"
    for action in ACTIONS:
        if action in base:
            alternatives = {None: base[action]}
        elif sites:
            alternatives = {k: v[action] for k, v in sites.items()}
        else:
            continue
        values = np.asarray(list(alternatives.values()), dtype=float)
        if (
            values.shape != (len(alternatives), n)
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError("Bad event losses")
        best = int(np.argmin(values.mean(axis=1)))
        current = values[best]
        checks = {k: compare(v, current, floor) for k, v in scores.items()}
        if all(check["passes"] for check in checks.values()):
            chosen = action
        scores[action] = current
        tied = values.mean(axis=1) <= _mean(current) + floor
        history[action] = {
            "mean": _mean(current),
            "events": current.tolist(),
            "checks": checks,
            "sites": [
                s for s, same in zip(alternatives, tied, strict=True) if s and same
            ],
        }
    return {
        "action": chosen,
        "locations": history[chosen]["sites"],
        "comparisons": history,
        "floor": floor,
        "alternatives": {
            site: {action: _mean(scores) for action, scores in result.items()}
            for site, result in sites.items()
        },
    }
