"""Choose a location and decide whether an additional family is worth trying."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scripts.coupled_revision.influence import centers
from scripts.shape_screen import choice

from .geometry import Trace, compress

ABS = 1e-4
REL = 0.05
CENTERS = 48
# 1 - hill is redundant after centering and fitting a signed amplitude.
LIBRARY = ("T", "sin(T)", "tanh(T)", "asinh(T)", "T/(1+abs(T))", "T**2/(1+T**2)")


def margin(loss: float) -> float:
    """Match the scale of the established simplicity band."""
    return max(ABS, REL * loss)


def comparison(before: np.ndarray, after: np.ndarray) -> dict:
    """A resource decision. Searching over sites precludes inferential use."""
    a, b = np.asarray(before, float), np.asarray(after, float)
    if (
        min(a.shape, default=0) < 3
        or a.ndim != 1
        or a.shape != b.shape
        or min(a.min(), b.min()) < 0
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Need three aligned finite group errors")
    floor = margin(float(np.mean(a)))
    return choice.compare(a, b, floor) | {"floor": floor}


def compare_all(baselines: dict[str, np.ndarray], candidate: np.ndarray) -> dict:
    return {k: comparison(v, candidate) for k, v in baselines.items()}


def verdict(checks: dict) -> bool:
    return bool(checks) and all(v["passes"] for v in checks.values())


def _basis(x, y, single):
    """A diagnostic surface. It cannot be selected or forecast directly."""
    return np.column_stack(
        [
            x ** (k - j) * y**j
            for k in range(1, 6)
            for j in range(1 if single else k + 1)
        ]
    )


def leftover(residual: np.ndarray, jac: np.ndarray) -> np.ndarray:
    """Remove the unpenalized refit subspace, including dependent columns."""
    scale = np.linalg.norm(jac, axis=0)
    u, s, _ = np.linalg.svd(jac / np.where(scale > 0, scale, 1.0), full_matrices=False)
    q = u[:, s > s.max(initial=0.0) * 1e-10]
    return residual - q @ (q.T @ residual)


@dataclass
class Site:
    trace: Trace
    target: str
    axes: list[dict]
    levels: np.ndarray
    flexible: np.ndarray
    probes: np.ndarray

    def projection(self):
        """A shared coarse grid for ranking, with each design kept separate."""
        grid, index, radius = centers(self.levels, CENTERS)
        projection = self.trace.project(self.target, np.eye(len(grid))[index])
        r, j, group, w = compress(self.trace.panel, projection)
        return (grid[:, 0], grid[:, 1], r, j, group, w), radius

    def summary(self) -> dict:
        return {
            "target": self.target,
            "axes": self.axes,
            "events": self.flexible.tolist(),
            "mean": float(np.mean(self.flexible)),
        }

    def surface(self) -> dict:
        """Describe a possible rate correction after accounting for refit directions.

        A regularized least squares fit estimates the local dose surface only.
        No model identifier, trajectory label or specific observation is sent.
        """
        panel = self.trace.panel
        a = np.column_stack((panel.refit, self.probes))
        norms = np.linalg.norm(a, axis=0)
        scale = np.where(norms > 0, norms, 1.0)
        v = a / scale
        weights = (
            np.linalg.solve(
                v.T @ v + choice.RIDGE * np.eye(v.shape[1]), v.T @ panel.residual
            )
            / scale
        )
        grid, index, _ = centers(self.levels, 25)
        single = self.axes[0] == self.axes[1]
        pred = _basis(*grid.T, single) @ weights[len(panel.refit.T) :]
        amplitude = float(np.max(np.abs(pred)))
        scaled = pred / (amplitude or 1.0)
        support = np.bincount(index, minlength=len(grid))
        return {
            "columns": ["X", "Y", "relative_correction", "fraction_of_knots"],
            "rows": np.round(
                np.column_stack((grid, scaled, support / len(index))), 5
            ).tolist(),
            "single_coordinate": single,
        }


def locate(trace: Trace, edges: list[dict]) -> tuple[Site | None, dict]:
    """Test each incoming single and pair in its existing equation only."""
    panel = trace.panel
    base = panel.base()
    report = {"base": {k: v.tolist() for k, v in base.items()}, "locations": []}
    # A regularized refit can score poorly even on an exactly adjustable
    # residual. Additional copies of that same direction can reduce its
    # penalty. Require distinct unpenalized evidence as well.
    r = leftover(panel.residual, panel.refit)
    n = len(panel.sizes)
    report["outside_refit"] = float(r @ r / n)
    floor = margin(float(panel.original.mean()))
    if report["outside_refit"] <= floor:
        return None, report | {"selected": None, "reason": "within_refit_space"}
    best = None
    active = {(e["source"], e["target"]) for e in edges if e["active"]}
    names = trace.field.states + trace.field.supplied
    for target in trace.field.states:
        axes = [a for s in names if (s, target) in active if (a := trace.axis(s))]
        pairs = [(a, a) for a in axes] + list(combinations(axes, 2))
        for left, right in pairs:
            levels = np.column_stack([trace.levels(a) for a in (left, right)])
            probes = trace.project(target, _basis(*levels.T, left == right))
            flex = panel.scores(probes)
            site = Site(trace, target, [left, right], levels, flex, probes)
            checks = compare_all(base, flex)
            e = leftover(panel.residual, np.column_stack((panel.refit, probes)))
            gain = float((r @ r - e @ e) / n)
            report["locations"].append(
                site.summary() | {"checks": checks, "distinct_gain": gain}
            )
            if (
                gain > floor
                and verdict(checks)
                and (
                    best is None
                    or round(float(flex.mean()), 12)
                    < round(float(best.flexible.mean()), 12)
                )
            ):
                best = site
    report["selected"] = best.summary() if best else None
    return best, report


def escalation(
    site: Site,
    library: list[dict],
    retained: np.ndarray,
    *,
    stable: bool,
    negative_screen: bool = False,
) -> dict:
    """A flexible probe must beat even the screened library on the same designs."""
    alternatives = site.trace.panel.base() | {"retained_library_fit": retained}
    if library:
        leader = min(library, key=lambda item: item["mean"])
        alternatives["best_library_direction"] = np.array(leader["events"])
    checks = compare_all(alternatives, site.flexible)
    reason = "additional_shape_supported"
    if not stable:
        reason = "unresolved_optimization"
    elif not library and not negative_screen:
        reason = "unresolved_library_screen"
    elif float(retained.mean()) <= ABS:
        reason = "library_adequate"
    elif not verdict(checks):
        reason = "no_repeated_advantage"
    return {
        "ask": reason == "additional_shape_supported",
        "reason": reason,
        "negative_screen": negative_screen,
        "checks": checks,
        "retained_by_design": retained.tolist(),
        "flexible_by_design": site.flexible.tolist(),
    }
