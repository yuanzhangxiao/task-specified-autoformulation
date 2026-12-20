"""One centered forcing, an optional first-order memory and frozen dynamics."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from scripts.closed_response import audit, dynamics
from scripts.graph_speed.graph import Graph


class InputGraph(Graph):
    """Wrap a graph, exposing only gains of one explicitly additive forcing.

    The adapter uses the compact graph's existing parameter and input order,
    including rate substitutions. The auxiliary filter starts at zero.
    """

    def __init__(self, model: dict, driver: str, lag: bool):
        super().__init__("compact", model)
        self.lag = lag
        self.index = [s["name"] for s in self.g["external"]].index(driver)
        self.destinations = sorted(self.g["ports"][self.index])
        if not self.destinations or len(self.destinations) != len(
            set(self.destinations)
        ):
            raise ValueError("Require a connected forcing")
        table = [name for name, _, _ in self.table]
        self.columns = [
            table.index(f"drive{self.index}_{k}") for k in self.destinations
        ]
        self.extra = self.g | {"ports": [*self.g["ports"], self.destinations]}
        self.bounds = tuple(b[self.columns] for b in self.bounds)
        self.position = self.point[self.columns]
        if self.lag:
            self.n += 1
            _, lo, hi = self.table[table.index("memory_rate")]
            self.bounds = (
                np.r_[self.bounds[0], self.bounds[0], np.log(lo)],
                np.r_[self.bounds[1], self.bounds[1], np.log(hi)],
            )
            self.position = np.r_[self.position, np.zeros(len(self.columns)), 0.0]
        self.free = np.arange(len(self.position))

    def unpack(self, point):
        values = list(self.point)
        for j, i in enumerate(self.columns):
            values[i] = point[j]
        return values

    def equation(self, x, u, p, amendments=(), lib=math):
        if amendments:
            raise ValueError("No other intervention on the graph")
        base = self.unpack(p)
        if not self.lag:
            return self.rhs(x, u, base, lib)
        # Add a second flux on the same destinations before propagating
        # through the vector field. Never interpolate the latent response.
        rate = lib.exp(p[-1]) * (u[2 + self.index] - x[-1])
        f = dynamics._rates(
            self.extra,
            list(x[:-1]),
            [*u, x[-1]],
            [*base, *p[len(self.columns) : -1]],
            lib.sqrt,
            lib.tanh,
        )
        return [*f, rate]

    def validate(self, point, changes=()):
        p = np.asarray(point, dtype=float)
        if (
            changes
            or p.shape != self.position.shape
            or not np.all(np.isfinite(p))
            or np.any(p < self.bounds[0])
            or np.any(p > self.bounds[1])
        ):
            raise ValueError("Invalid external gain parameters")

    def check(self, contract: dict, point) -> dict:
        self.validate(point)
        coeff = dict(zip(self.model_names, self.unpack(point), strict=True))
        parent = audit.signature(self.g, self.model["coefficients"])
        active = audit.signature(self.g, coeff)
        before = parent.support(frozenset(self.labels))
        after = active.support(frozenset(self.labels))
        core = audit.check(contract, {"graph": self.g, "coefficients": coeff})
        # The stability comparison can yield a numpy scalar on real roots.
        core["eligible"] = bool(core["eligible"])
        # Demand that all old paths survive in the unfiltered branch itself.
        # The added routes also need to respect any exclusions.
        has_lag = False
        expanded = active
        if self.lag:
            h = "$external_memory"
            ports = [
                self.labels[j]
                for j, gain in zip(
                    self.destinations, point[len(self.columns) : -1], strict=True
                )
                if abs(gain) > audit.ACTIVE
            ]
            if ports:
                name = self.g["external"][self.index]["name"]
                edges = {(name, h), *((h, v) for v in ports)}
                if self.labels[0] in ports and (
                    coeff["rise"] > audit.ACTIVE
                    or coeff.get("rise_by_level", 0) > audit.ACTIVE
                ):
                    edges.add((h, self.labels[1]))
                expanded = replace(
                    active, states=active.states | {h}, edges=active.edges | edges
                )
                has_lag = True
        complete = expanded.support(frozenset(self.labels))
        excluded = [f for f in contract["forbidden"] if tuple(f) in complete]
        return {
            "active_filter": has_lag,
            "removed": sorted(list(f) for f in before - after),
            "excluded": excluded,
            "core": core,
            "passed": bool(
                core["eligible"]
                and not core["missing"]
                and before <= after
                and not excluded
                and (not self.lag or has_lag)
            ),
        }

    @property
    def model_names(self):
        return [name for name, _, _ in self.table]

    def description(self, point):
        self.validate(point)
        direct, tail = point[: len(self.columns)], point[len(self.columns) :]

        def outputs(gains):
            return {
                self.labels[i]: float(v)
                for i, v in zip(self.destinations, gains, strict=True)
            }

        return {
            "input": self.g["external"][self.index],
            "direct": outputs(direct),
            "delayed": outputs(tail[:-1]) if self.lag else {},
            "initial": 0.0 if self.lag else None,
            "rate_per_time": math.exp(point[-1]) / self.g["driver"]["duration"]
            if self.lag
            else None,
        }
