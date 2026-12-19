"""Scope-specific lower bounds for continuing a fixed training NMSE search.

The caller owns eligibility and the competition partition. By default even a
losing region is kept. Never use a region decision for a larger search.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property
from math import fsum, isfinite
from statistics import fmean

import numpy as np

from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.structural_span import Family
from autoformalism.staged_topology import content_hash
from scripts import (
    analyze_revision_graph,
    flux_certificate,
    history_certificate,
    joint_affine_bound,
    nonlinear_rollout,
    shared_response_bound,
)

PAD = 1e-9


def _lower(x: float) -> float:
    if not isfinite(x) or x < 0:
        raise ArithmeticError("Invalid refit lower bound")
    return max(0.0, float(x) * (1 - PAD) - PAD)


@dataclass(frozen=True)
class Incumbent:
    """An already attained score, eligible for one declared competition."""

    objective: str
    competition: str
    start: str
    loss: float


def decide(
    bound: dict,
    incumbent: Incumbent | None,
    *,
    competition: str,
    nmse_only: bool = False,
) -> dict:
    """Return a decision for precisely the named scope, retaining possible ties."""
    result = {"scope_sha256": bound["scope_sha256"], "exclude": False}
    if nmse_only is not True:
        return result | {"reason": "other_goals"}
    if incumbent is None:
        return result | {"reason": "no_eligible_incumbent"}
    if (
        content_hash({k: bound[k] for k in ("start", "free", "box")})
        != bound["scope_sha256"]
    ):
        raise ValueError("Refit scope changed after screening")
    if (
        incumbent.objective != bound["objective"]
        or not competition
        or incumbent.competition != competition
    ):
        return result | {"reason": "incomparable"}
    low, high = bound["floor"], incumbent.loss
    if not all(isfinite(x) and x >= 0 for x in (low, high)):
        raise ValueError("Invalid decision input")
    # A positive gap is only an upper bound on possible improvement.
    exclude = low > high + PAD
    return result | {
        "incumbent": incumbent.start,
        "cutoff": high,
        "possible_gain_at_most": max(0.0, high - low),
        "exclude": exclude,
        "reason": "cannot_win_scope" if exclude else "unresolved",
    }


def _family(spec: dict, rows: list, scales: dict) -> dict:
    """Cover all shared coefficient values. Never add overlapping proofs."""
    terms = {}
    linked_initials = any(
        v.get("state_initials") for v in spec["graph"]["initializers"].values()
    )
    for y, s in scales.items():
        one = {y: s}
        proofs = {"flux": flux_certificate.prepare(spec, rows, one).bound()}
        # History and shared-response certificates currently assume independent
        # initializers. The reach graph and interval predictor support chains.
        if not linked_initials:
            proofs["history"] = history_certificate.bound(spec, rows, one)["lower"]
            proofs["shared"] = shared_response_bound.independent(
                shared_response_bound.prepare(spec, rows, one), len(rows)
            )
        terms[y] = {k: _lower(v) for k, v in proofs.items()}
    return {
        "by_target": terms,
        "joint": _lower(joint_affine_bound.loss_bound(spec, rows, scales)),
    }


def _interval(engine, box: dict, names: list[str]) -> dict[str, float]:
    """Distance from each observation to its enclosing RK4 interval."""
    endpoints = np.array([box[k] for k in engine.parameters]).reshape(-1, 2)
    a, b = engine.enclose(*endpoints.T)
    with np.errstate(over="ignore", invalid="ignore"):
        d = np.maximum(0, np.maximum(a - engine.observed, engine.observed - b))
        error = (d[:, :, 1:] / engine.scales[None, :, None]) ** 2
        loss = np.mean(error.sum(axis=2) / engine.counts[:, None], axis=0)
    return {
        y: _lower(v) if isfinite(v) else 0.0 for y, v in zip(names, loss, strict=True)
    }


class Screen:
    """Bind one start, scoring grid, training panel and fixed normalization."""

    def __init__(
        self, spec: dict, rows: list[dict], scales: dict[str, float], substeps: int
    ):
        self.spec, self.rows = deepcopy(spec), deepcopy(rows)
        train = solver._rows(self.rows, "train")
        self.names = sorted(scales)
        if (
            type(substeps) is not int
            or substeps <= 0
            or not scales
            or scales.keys() != train[0].targets.keys()
            or not all(isfinite(s) and s > 0 for s in scales.values())
        ):
            raise ValueError("Require positive scales for all outputs and a fixed grid")
        self.scales = {y: float(scales[y]) for y in self.names}
        self.steps = substeps
        self.objective = content_hash(
            ["post-initial-event-target-nmse-v1", rows, self.scales, substeps]
        )
        self.start = content_hash([self.objective, spec])
        family = Family(self.spec, self.names)
        g = self.spec["graph"]
        self.reach = analyze_revision_graph.declared_reach(family, g["sources"])
        self.predictor = solver._Rollout(g, self.spec["formula"], self.names, substeps)
        self.initial = self.spec["formula"]["parameters"]
        self.records = [self.predictor.record(r) for r in train]
        self.actual = [np.array([r.targets[y][1:] for y in self.names]) for r in train]
        self.losses = self.score(self.initial)
        self.loss = fmean(self.losses.values())

    def residuals(self, point: dict) -> np.ndarray:
        """Rows are targets. Squared row norms are event-averaged target NMSEs."""
        if point.keys() != self.initial.keys() or not all(
            map(isfinite, point.values())
        ):
            raise ValueError("Changed parameter layout or nonfinite parameter")
        x = np.array([point[k] for k in self.predictor.parameters], dtype=float)
        pred = self.predictor.run(self.records, x)
        scale = np.array(list(self.scales.values()))[:, None]
        return np.concatenate(
            [
                (y[:, 1:] - obs) / scale / np.sqrt(obs.shape[1] * len(self.records))
                for (y, _), obs in zip(pred, self.actual, strict=True)
            ],
            axis=1,
        )

    def score(self, point: dict) -> dict[str, float]:
        """Recompute each output contribution with the frozen discrete predictor."""
        losses = np.sum(self.residuals(point) ** 2, axis=1)
        if not np.isfinite(losses).all():
            raise ArithmeticError("Nonfinite training replay")
        return dict(zip(self.names, losses.tolist(), strict=True))

    def incumbent(self, competition: str, *, eligible: bool) -> Incumbent | None:
        """Only a replayed point accepted by the caller can set a cutoff."""
        if eligible is not True or not competition:
            return None
        return Incumbent(self.objective, competition, self.start, self.loss)

    @cached_property
    def proofs(self) -> dict:
        return _family(self.spec, self.rows, self.scales)

    @cached_property
    def enclosure(self):
        return nonlinear_rollout.prepare(
            self.spec, self.rows, self.scales, substeps=self.steps
        )

    def bound(self, free: list[str], *, box: dict | None = None) -> dict:
        """All unlisted coefficients stay fixed. A box must include the start."""
        if len(free) != len(set(free)) or set(free) - self.initial.keys():
            raise ValueError("Invalid free parameter names")
        unchanged = sorted(
            set(self.names) - set().union(*(self.reach[k] for k in free))
        )
        interval = {}
        if box is not None:
            if box.keys() != self.initial.keys():
                raise ValueError("Incomplete parameter box")
            for k, (lo, hi) in box.items():
                x = self.initial[k]
                if (
                    not isfinite(lo)
                    or not isfinite(hi)
                    or not lo <= x <= hi
                    or (k not in free and lo != hi)
                ):
                    raise ValueError("Box contradicts fixed values or start")
            box = {k: list(limits) for k, limits in box.items()}
            interval = _interval(self.enclosure, box, self.names)
        by_target = {}
        for y, terms in self.proofs["by_target"].items():
            frozen = _lower(self.losses[y]) if y in unchanged else 0.0
            by_target[y] = max(frozen, interval.get(y, 0.0), *terms.values())
            if by_target[y] > self.losses[y] + PAD:
                raise ArithmeticError("Target bound contradicts start")
        floor = max(self.proofs["joint"], fmean(by_target.values()))
        if floor > self.loss + PAD:
            raise ArithmeticError("Joint bound contradicts start")
        scope = {"start": self.start, "free": sorted(free), "box": box}
        return scope | {
            "scope_sha256": content_hash(scope),
            "objective": self.objective,
            "unchanged": unchanged,
            "graph_floor": fsum(self.losses[y] for y in unchanged) / len(self.names),
            "interval": interval,
            "by_target": by_target,
            "floor": floor,
        }
