"""Protect original event and response limits during temperature-memory refits."""

from __future__ import annotations

import numpy as np

from autoformalism.research import fit_protection as guard
from autoformalism.research.feature_refit import EVENT_FACTOR
from autoformalism.research.memory_profile import NEAR_ZERO, RATE_FLOOR
from autoformalism.research.staged_fit_search import Search

_OBJECTIVE_SCALE = 1000.0


def _pairs(report: dict) -> list:
    """Only combine references with identical, adequate measured contrasts."""
    pairs = report["contrasts"]["pairs"]
    if (
        report["reasons"]
        or any(p.get("reversal_retained") for p in report["landmarks"])
        or not pairs
        or not all(p["adequate"] and p["sign_ok"] and p["informative"] for p in pairs)
    ):
        raise ValueError("Expected qualified temperature responses")
    return [
        [
            p[k]
            for k in (
                "target",
                "driver",
                "on",
                "off",
                "start",
                "peak_time",
                "observed",
                "rms",
            )
        ]
        for p in pairs
    ]


class DualSearch(guard.ProtectedSearch):
    """One measured contrast set, independent parent and pooled error ceilings."""

    def __init__(
        self,
        e: Search,
        parent: dict,
        pooled: dict,
        points: list,
        budget: int,
        *,
        prior: dict | None = None,
        points_only: bool = False,
    ):
        if (
            list(e.names) != ["T"]
            or parent["fit"]["scales"] != e.scales
            or parent["fit"]["scales"] != pooled["fit"]["scales"]
            or _pairs(parent) != _pairs(pooled)
            or not points
        ):
            raise ValueError("Incompatible temperature references")
        super().__init__(e, pooled | {"points": points}, [], budget)
        self._protect(parent)
        if prior is not None:
            if _pairs(prior) != _pairs(pooled) or prior["fit"]["scales"] != e.scales:
                raise ValueError("Different archived pooled response protections")
            self._protect(prior)
        if points_only:
            self.weight = np.zeros_like(e.obs)
            offsets = {
                r.trajectory_id: s.start
                for r, s in zip(e.rows, self.slices, strict=True)
            }
            for p in points:
                self.weight[0, offsets[p["trajectory_id"]] + p["index"]] = np.sqrt(
                    e.obs.size / len(points)
                )
        self.j = self.names.index("pr")
        self.rate = float(np.exp(self.origin[e.keys.index("pr")]))
        self.lo[self.j] = RATE_FLOOR - self.rate

    def _protect(self, parent: dict) -> None:
        e = self.e
        caps = guard.limits(parent)
        # Compute worst-event ties *before* intersecting the ceilings.
        self.caps = np.minimum(
            self.caps,
            np.array(
                [
                    *(caps["events"][r.trajectory_id]["T"] for r in e.rows),
                    caps["per_target"]["T"],
                    caps["nmse"],
                ]
            )
            + guard.ROUND_OFF / 2,
        )
        self.budgets = np.minimum(
            self.budgets,
            np.array(
                [
                    EVENT_FACTOR * parent["events"][r.trajectory_id]["T"] + 1e-12
                    for r in e.rows
                ]
            ),
        )

    def encode(self, x):
        z = super().encode(x)
        if hasattr(self, "j"):
            z[self.j] = np.exp(x[self.active[self.j]]) - self.rate
        return z

    def decode(self, z):
        x = super().decode(z)
        x[self.active[self.j]] = np.log(max(RATE_FLOOR, self.rate + z[self.j]))
        return x

    def evaluate(self, z, derivatives=False):
        """Use the physical decay and transform all objective and guard tangents."""
        errors, features, values = super().evaluate(z, derivatives)
        if derivatives:
            factor = 1 / (max(RATE_FLOOR, self.rate + z[self.j]) * self.units[self.j])
            for block in (errors, features, values):
                block[..., self.j + 1] *= factor
        # Keep the same minimizer, with less sensitivity to absolute ftol.
        values[0] *= _OBJECTIVE_SCALE
        return errors, features, values

    def solve(self, parameters: dict, *, limit: int) -> dict:
        """Apply the existing terminal tie rule in original objective units."""
        result = super().solve(parameters, limit=limit)
        if result["feature_mse"] is not None:
            result["feature_mse"] /= _OBJECTIVE_SCALE
        if (
            result["terminal"] is not None
            and np.exp(result["terminal"]["pr"]) <= NEAR_ZERO
        ):
            result.update(stop="rate_boundary", success=False, terminal_matches=False)
        if (
            result["success"]
            and result["parameters"] is not None
            and result["parameters"] != result["terminal"]
            and self.calls < self.limit
        ):
            # FeatureSearch.solve compares scaled losses. Independently re-evaluate
            # the actual terminal, including all guards, before retaining a tie.
            z = self.encode(self.e.vector(result["terminal"]))
            end = self.evaluate(z)[2][:, 0]
            result["calls"] += 1
            loss = float(end[0] / _OBJECTIVE_SCALE)
            if end[1:].min() >= -1e-8 and loss <= result["feature_mse"] + 1e-9:
                result.update(
                    intermediate_mse=result["feature_mse"],
                    parameters=result["terminal"],
                    feature_mse=loss,
                )
        return result
