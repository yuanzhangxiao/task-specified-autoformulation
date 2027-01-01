"""One design check for the candidate generator, fitter and export decision.

Use prefixes of applied forcing, never future observations as model arguments.
Only a missing *declared* root supports a structural conclusion. Activity on
the fitted panel, including cancellations, is a different numerical question.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from math import fsum, isfinite

import numpy as np
from scipy.special import ndtri

from scripts.discovery_llm import protocol
from scripts.independent_verifier.training import Training
from scripts.integration_audit.training import Histories, active, cone, edges
from scripts.protected_functions import diagnosis


@dataclass(frozen=True)
class Uncertainty:
    """An externally known absolute tolerance or marginal Gaussian SD by role.

    A single simultaneous box covers the full pre-specified measurement grid.
    No independence of the post-start readings is needed for the union bound.
    A noise law here permits diagnosis only, never an exact-data graph fit.
    """

    mode: str
    scale: dict[str, float]
    alpha: float = 0.05

    def radii(self, t: Training) -> dict[str, float]:
        if (
            self.mode not in {"bounded", "gaussian"}
            or set(self.scale) != set(t.brief.y)
            or not 0 < self.alpha < 1
            or any(not isfinite(v) or v < 0 for v in self.scale.values())
        ):
            raise ValueError("Need an error scale per target and a valid error budget")
        n = int(t.measured.sum()) * len(t.brief.y)
        z = -ndtri(self.alpha / (2 * n)) if self.mode == "gaussian" else 1.0
        if not isfinite(z) or any(not isfinite(z * v) for v in self.scale.values()):
            raise ValueError("Nonfinite simultaneous uncertainty")
        return {a: float(z * v) for a, v in self.scale.items()}


@dataclass(frozen=True)
class Pair:
    """Observed contrast with its first forced discrepancy and usable prefix."""

    a: int
    b: int
    target: str
    sources: tuple[str, ...]
    first: int
    stop: int
    gap_sd: float

    def key(self) -> tuple:
        return self.target, self.sources

    def address(self) -> tuple:
        return self.target, self.a, self.b


def minimal(groups):
    """The smallest necessary disjunctions imply all of their supersets."""
    found = set(groups)
    return sorted(g for g in found if not any(set(k) < set(g) for k in found))


def _common(left: dict, right: dict) -> int:
    if left["covariates"] != right["covariates"] or any(
        v[0] != right["targets"][k][0] for k, v in left["targets"].items()
    ):
        return 0
    a, b = left["time"], right["time"]
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
        min(len(a), len(b)),
    )


def _first_difference(a, b, stop):
    return next((i for i in range(stop) if a[i] != b[i]), stop)


class Evidence:
    """Intervention-independent necessary information in one training subset."""

    def __init__(self, t: Training, uncertainty: Uncertainty | None = None):
        task = t.brief.task
        if (
            task.parameters != "shared"
            or task.initialization != "common_hidden_preparation"
            or task.interpolation != "piecewise_linear"
            or not t.measured.all()
            or (t.noisy and uncertainty is None)
        ):
            raise ValueError("Unconfirmed forcing, starts, preparation or noise")
        self.t = t
        names = t.brief.keys
        self.roles = tuple(
            u for u in t.brief.u if names[u] not in t.rows[0]["covariates"]
        )
        self.scales = {y: t.data.info["sd"][names[y]] for y in t.brief.y}
        self.errors = uncertainty
        extra = uncertainty.radii(t) if uncertainty else dict.fromkeys(t.brief.y, 0.0)
        self.radius = {}
        for y, s in self.scales.items():
            size = max(abs(v) for r in t.rows for v in r["targets"][names[y]])
            self.radius[y] = float(
                max(1e-8 * s, 64 * np.finfo(float).eps * size) + extra[y]
            )
        self.comparable = 0
        self.pairs = list(self._pairs())
        self.history = None if uncertainty or t.noisy else Histories(t)
        self.groups = {
            y: minimal(p.sources for p in self.pairs if p.target == y)
            for y in t.brief.y
        }
        self._seen = {}

    def _pairs(self):
        """A differing signal never leaves a prefix's difference set.

        For a pair and an output the first separated sample implies all later
        necessary sets. Truncate the response just before another source differs.
        """
        names = self.t.brief.keys
        for i, j in combinations(range(len(self.t.rows)), 2):
            a, b = self.t.rows[i], self.t.rows[j]
            n = _common(a, b)
            if n < 2:
                continue
            self.comparable += 1
            u, v = (r["inputs"] | r["auxiliaries"] for r in (a, b))
            changes = {
                k: _first_difference(u[names[k]], v[names[k]], n) for k in self.roles
            }
            for y, scale in self.scales.items():
                key = names[y]
                gap = abs(np.asarray(a["targets"][key][:n]) - b["targets"][key][:n])
                hits = np.flatnonzero(gap > 2 * self.radius[y])
                if not len(hits):
                    continue
                k = int(hits[0])
                sources = tuple(s for s, onset in changes.items() if onset <= k)
                stop = min(
                    (onset for onset in changes.values() if onset > k), default=n
                )
                yield Pair(i, j, y, sources, k, stop, float(gap[:stop].max() / scale))

    def describe(self) -> dict:
        t = self.t
        result = {
            "training": protocol.digest(t.rows),
            "roles": t.brief.keys,
            "input_histories": list(self.roles),
            "time": t.brief.task.interpolation,
            "preparation": t.brief.task.initialization,
            "parameters": t.brief.task.parameters,
            "split": "train",
            "scope": "all exact observed starts and fixed covariates",
            "errors": asdict(self.errors) if self.errors else "clean",
            "radius": self.radius,
            "target_sd": self.scales,
            "comparable": self.comparable,
            "pairs": [asdict(p) for p in self.pairs],
            "clauses": self.groups,
            "information_conflict": self.impossible,
        }
        if self.history:
            result["earlier"] = self.history.catalogue.report()
        return result

    @property
    def impossible(self) -> bool:
        return any(not p.sources for p in self.pairs)

    def missing(self, connections) -> list[Pair]:
        roots = {y: cone(connections, y) for y in self.groups}
        return [p for p in self.pairs if roots[p.target].isdisjoint(p.sources)]

    def disclose(self, connections: set) -> dict:
        """A reachability pass can still mean no observable distinction was tested."""
        scope = tuple((y, frozenset(cone(connections, y))) for y in self.groups)
        if scope in self._seen:
            return self._seen[scope]
        missing = self.missing(connections)
        estimates = {}
        out = {}
        for y, roots in scope:
            visible = set(self.roles).intersection(roots)
            gaps = [p for p in missing if p.target == y]
            status = "no_witness" if not self.groups[y] else "compatible"
            if gaps:
                status = (
                    "information_conflict"
                    if any(not p.sources for p in gaps)
                    else "missing"
                )
            details = {
                "ancestors": sorted(roots),
                "visible": sorted(visible),
                "status": status,
                "missing": minimal(p.sources for p in gaps),
                "missed_pairs": len(gaps),
                "support_count": sum(p.target == y for p in self.pairs),
            }
            if self.history:
                report = self.history.project(y, frozenset(visible))
                earlier = self.history.support(y, set(roots))
                # A secondary implementation with independently interned prefixes.
                floor = diagnosis._floor(self.t, y, tuple(sorted(visible)))["bound"]
                if not np.isclose(floor, report["bound"], rtol=1e-10, atol=1e-12):
                    raise ArithmeticError("Inconsistent history projections")
                estimates[y] = floor
                details.update(
                    floor=floor,
                    half_gap_sd=report["peak_sd"] / 2,
                    earlier=earlier["status"],
                )
            out[y] = details
        floor = fsum(estimates.values()) if self.history else None
        report = {
            "by_target": out,
            "missing_pairs": len(missing),
            "floor": floor,
            "over_old_mean": None if floor is None else floor > 0.1,
        }
        self._seen[scope] = report
        return report

    def lost(self, before: set, after: set) -> list[tuple]:
        """Do not exchange one solved distinction for a larger one elsewhere."""
        missed = {p.address() for p in self.missing(before)}
        return [p.address() for p in self.missing(after) if p.address() not in missed]

    def bound(self, point: dict | None) -> dict:
        """Four fields avoid conflating eligibility, fit, mismatch and service."""
        if not point or "model" not in point:
            return {"decision": "outside_ode_scope"}
        graph = edges(point["model"])
        term = point.get("addition")
        if term and any((a["name"], term["target"]) not in graph for a in term["axes"]):
            raise ValueError("Unaccounted scalar dependency")
        result = point["result"]
        record = self.disclose(graph)
        if result.get("issues") or "edges" not in result:
            return {"declared": record, "decision": "numerical_recheck"}
        support = active(result)
        if not support <= graph:
            raise ValueError("Fitted effect outside declared graph")
        missing = record["missing_pairs"]
        inactive = len(self.missing(support)) - missing
        decision = "no_information_edit"
        if self.impossible:
            decision = "check_data_contract"
        elif missing:
            decision = "review_structure"
        elif inactive:
            decision = "review_activation"
        if self.errors:
            decision = "uncertainty_report_only"
        if record["floor"] is not None and record["floor"] > result["loss"] + 1e-9:
            raise ArithmeticError("Observed error below the structural floor")
        return {
            "decision": decision,
            "declared": record,
            "inactive_only": inactive,
            "active_ancestors": {y: sorted(cone(support, y)) for y in self.groups},
            "qualification": "passed",
            "grade": (point.get("review") or {}).get("grade"),
            "loss": result["loss"],
        }
