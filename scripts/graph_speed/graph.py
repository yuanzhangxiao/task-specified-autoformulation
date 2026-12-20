"""Adapters expose dimensionless coordinates, hidden levels and protected fluxes."""

from __future__ import annotations

import math

import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.closed_response import dynamics as pulse
from scripts.graph_findings import replay
from scripts.orion_cycles import model as lagged
from scripts.orion_cycles import oscillator as inhibitor
from scripts.orion_stability import model as loop
from scripts.orion_stability import oscillator as recovery

from . import sites

TYPES = {"oscillator": (loop, recovery), "cycle": (lagged, inhibitor)}


class Graph:
    """One set of state equations used by the screen, fits and independent replay."""

    def __init__(self, kind, original):
        self.model = original
        self.kind = kind
        self.cut = False
        if kind == "compact":
            g = self.g = original["graph"]
            self.n = pulse.dimensions(g)
            # Transport amounts participate in paired fluxes. Independently
            # rescaling their equations can break a balance.
            self.hidden = [2, self.n - 1]
            self.output = [0, 1]
            self.labels = g["targets"]
            self.center = np.array(g["center"])
            self.scale = np.array(g["units"])
            self.table = pulse.names(g)
            self.point = pulse.vector(g, original["coefficients"])
            self.fixed = []
            self.step = 1 / 300
        elif kind in TYPES:
            model, self.field = TYPES[kind]
            if (
                original["protocol"] != model.VERSION
                or content_hash(
                    {k: v for k, v in original.items() if k != "artifact_sha256"}
                )
                != original["artifact_sha256"]
                or original["equations"] != model.equations()
            ):
                raise ValueError("Changed feedback graph")
            self.n = 4
            self.hidden = [0, 1, 2]
            self.output = [3]
            self.labels = [original["target"]]
            sc = original["scales"]
            self.center = np.array([sc["output_origin"]])
            self.scale = np.array([sc["output"] * original["orientation"][1]])
            self.table = [(k, *model.BOX[k]) for k in model.NAMES]
            self.point = np.array([original["parameters"][k] for k in model.NAMES])
            self.fixed = (
                [] if original["structure"]["contrast"]["decay"] is None else [1]
            )
            self.step = 1 / 32
        else:
            raise ValueError("No compatible graph adapter")
        lower, upper = np.asarray([v[1:] for v in self.table]).T
        if (
            np.any(self.scale == 0)
            or not np.isfinite(self.point).all()
            or np.any(self.point < lower)
            or np.any(self.point > upper)
        ):
            raise ValueError("Invalid parent")
        self.free = np.array([i for i in range(len(self.point)) if i not in self.fixed])
        self.bounds = (lower[self.free], upper[self.free])

    def bindings(self, request):
        if self.kind == "compact":
            return pulse.signals(self.g, request)
        model = TYPES[self.kind][0]
        m = self.model
        e = model.event(request, m["input"], m["target"], training=False)
        scaled = model.normalize(m["scales"], e)
        i, j = m["orientation"]
        return scaled.t, scaled.y * j, scaled.u[:, None] * i

    def start(self, z, p):
        if self.kind == "compact":
            return [*z, *([0.0] * (self.n - len(z)))]
        return [0.0, p[10], p[11], z[0]]

    def rhs(self, x, u, p, lib=math):
        if self.kind == "compact":
            return pulse._rates(self.g, x, u, p, lib.sqrt, lib.tanh)
        return self.field.field(x, u[0], p, lib, cut=self.cut)

    def candidates(self, at=None):
        """Exact symbolic sparsity at the given fitted coefficient vector."""
        import casadi as ca

        z = ca.SX.sym("state", self.n)
        u = ca.SX.sym(
            "forcing", len(self.g["ports"]) + 2 if self.kind == "compact" else 1
        )
        params = self.point.tolist() if at is None else self.unpack(at)
        f = ca.vertcat(*self.rhs(ca.vertsplit(z), ca.vertsplit(u), params, ca))
        dep = np.zeros((self.n, self.n), bool)
        dep[ca.jacobian(f, z).sparsity().get_triplet()] = True
        return sites.families(dep, self.hidden)

    def unpack(self, point):
        p = list(self.point)
        for j, v in zip(self.free, point[: len(self.free)], strict=True):
            p[j] = v
        return p

    def init(self, k):
        start = self.point[self.free]
        return np.r_[start, np.zeros(k)]

    def limits(self, k):
        return (
            np.r_[self.bounds[0], np.full(k, -sites.LIMIT)],
            np.r_[self.bounds[1], np.full(k, sites.LIMIT)],
        )

    def equation(self, x, u, p, amendments, lib=math):
        base = self.rhs(x, u, self.unpack(p), lib)
        if self.cut and amendments and 0 not in amendments[0].members:
            # Mirror the net memory-to-loop deletion in the amended rate.
            x = [0.0, *x[1:]]
        return sites.change(x, base, amendments, p[len(self.free) :], lib.sqrt)

    def validate(self, point, changes):
        if len(changes) > 1 or (changes and changes[0] not in self.candidates()):
            raise ValueError("Use at most one admissible amendment")
        low, high = self.limits(len(changes))
        if (
            np.shape(point) != np.shape(low)
            or not np.isfinite(point).all()
            or np.any(point < low)
            or np.any(point > high)
        ):
            raise ValueError("Invalid fitted coefficient")

    def actual(self, x):
        return {
            k: v.tolist()
            for k, v in zip(
                self.labels, (np.asarray(x) * self.scale + self.center).T, strict=True
            )
        }

    def independent(self, request, point, changes):
        """Use the supplied knots without future observations."""
        self.validate(point, changes)
        t, initial, u = self.bindings(request)
        result = replay.piecewise(
            t,
            u,
            self.start(initial, self.unpack(point)),
            lambda x, v: self.equation(x, v, point, changes),
        )
        out = self.actual(result[:, self.output])
        for k in self.labels:
            out[k][0] = request["initial"][k]
        return out
