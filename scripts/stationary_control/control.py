"""Find exact stationary controls and impose their restriction on scalar links."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from scripts.controlled_recovery.design import event
from scripts.feedback_paths.public import Brief
from scripts.process_evidence.coordinates import Link


def detect(brief: Brief, rows: list[dict], *, clean: bool) -> dict:
    """Inspect full events, including the start. Use no near-equality threshold."""
    events = [event(brief, row) for row in rows]
    fixed = [
        i
        for i, e in enumerate(events)
        if len(e.time) >= 2 and all(np.all(x == x[0]) for x in e.signals.values())
    ]
    findings = {}
    for role in brief.y:
        name = brief.keys[role]
        quiet = {i: events[i].targets[name] for i in fixed}
        flat = {i: float(y[0]) for i, y in quiet.items() if np.all(y == y[0])}
        levels = sorted(set(flat.values()))
        departing = [i for i, y in quiet.items() if i not in flat and y[0] in levels]
        if clean is not True:
            status = "clean_data_not_declared"
        elif brief.task.initialization != "common_hidden_preparation":
            status = "preparation_not_shared"
        elif not fixed:
            status = "no_fixed_input"
        elif not levels:
            status = "no_stationary_target"
        elif len(levels) != 1:
            status = "contradictory_levels"
        elif departing:
            status = "departure_from_stationary_level"
        else:
            status = "common_level"
        findings[role] = {
            "status": status,
            "stationary": list(flat),
            "levels": levels,
            "departing": departing,
        }
    return {"events": len(events), "fixed": fixed, "targets": findings}


def admissible(spec: Link, domain: str, y: float, upper: float) -> bool:
    """A domain check on the readout and the public target, including boundaries."""
    if not np.isfinite(y) or domain not in ("unspecified", "nonnegative", "positive"):
        return False
    if domain == "positive" or spec.link != "linear":
        if y <= 0:
            return False
    elif domain == "nonnegative" and y < 0:
        return False
    if spec.feedback == "quadratic" and (domain == "unspecified" or y < 0):
        return False
    return spec.link != "odds" or y < upper


def root(spec: Link, theta: np.ndarray, domain: str) -> float | None:
    """Unique attainable stationary value for a constant drive, in solver units."""
    p = spec.check(theta)
    t = float(p["rate"] / p["return"])
    if spec.feedback == "quadratic":
        if t < 0:
            return None
        value = np.sqrt(t)
    elif spec.feedback == "cubic":
        value = np.cbrt(t)
    elif spec.feedback == "mixed" and p["third"] and t:
        # b > 0 and d >= 0. Extend the bracket to avoid a/b rounding inwards.
        end = np.copysign(max(1.0, 2 * abs(t)), t)
        value = brentq(
            lambda y: spec.rate(y, p),
            min(0.0, end),
            max(0.0, end),
            xtol=np.nextafter(0.0, 1.0),
            maxiter=1200,
        )
    else:
        value = t
    upper = spec.maximum + p.get("margin", 0.0)
    if not admissible(spec, domain, value, upper):
        return None
    return float(value)


@dataclass(frozen=True)
class Stationary:
    """Eliminate the rate while respecting its native box and the link domain."""

    spec: Link
    level: float
    domain: str

    def __post_init__(self) -> None:
        x = self.level
        if abs(x) > 1 or not admissible(
            self.spec, self.domain, x, self.spec.maximum + 1.0e-9
        ):
            raise ValueError("Inadmissible stationary level or normalization")
        if x and (
            not self.spec.terms(x)[0] or (self.spec.feedback == "mixed" and not (x**3))
        ):
            raise ValueError("Stationary feedback underflow")

    def _section(self, b: float) -> tuple[float, float]:
        """Fraction of the native third-coefficient interval and its b derivative."""
        x = abs(self.level)
        lo, hi = self.spec.bounds()
        limit = hi[0] if self.level >= 0 else -lo[0]
        maximum = hi[self.spec.names.index("third")]
        if x == 0 or b * x + maximum * x**3 <= limit:
            return 1.0, 0.0
        # The active face has b |y*| + d |y*|^3 = rate_limit.
        fraction = (limit - b * x) / (maximum * x**3)
        return fraction, -1.0 / (maximum * x**2)

    def reduce(self, theta: np.ndarray) -> np.ndarray:
        """Project one original design seed without using a fitted endpoint."""
        p = self.spec.check(theta)
        q = np.asarray(theta, dtype=float)[1:].copy()
        if "third" in p:
            j = self.spec.names.index("third")
            scale, _ = self._section(q[0])
            cap = self.spec.bounds()[1, j]
            q[j - 1] = min(cap, p["third"] / scale) if scale else 0.0
        return q

    def expand(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return native coefficients and the full transformation Jacobian."""
        lo, hi = self.spec.bounds()
        q = np.asarray(q, dtype=float)
        if q.shape != lo[1:].shape or not ((q >= lo[1:]) & (q <= hi[1:])).all():
            raise ValueError("Reduced coefficients outside bounds")
        x = self.level
        theta = np.r_[0.0, q]
        jac = np.eye(len(theta))[:, 1:]
        f = self.spec.terms(x)[0]
        theta[0] = f * q[0]
        jac[0, 0] = f
        if self.spec.feedback == "mixed":
            j = self.spec.names.index("third")
            scale, slope = self._section(q[0])
            theta[j] *= scale
            jac[j, j - 1] = scale
            jac[j, 0] = slope * q[j - 1]
            a = theta[0] + theta[j] * x**3
            if not lo[0] <= a <= hi[0]:
                # Round inward on the third coefficient, never clip the rate.
                theta[j] = np.nextafter(theta[j], 0.0)
            theta[0] += theta[j] * x**3
            jac[0] += jac[j] * x**3
        self.spec.check(theta)
        return theta, jac
