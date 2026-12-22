"""An editable numerical parent with no access to the task's name or outcomes."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dc_field
from functools import cached_property
from graphlib import TopologicalSorter

import casadi as ca
import numpy as np

from scripts.automatic_graphs import ports, rollout
from scripts.graph_family import edits, predict
from scripts.graph_gains.flow import InputGraph
from scripts.phase_c_run import realize
from scripts.shape_screen import flow, kernels

from . import inherited, operators


def limits(record: dict, law: flow.Law):
    """Honor bounds inherited from the numerical representation and fixed starts."""
    m = record["model"]
    if "variables" in record["equations"]:
        low, high = np.broadcast_to(
            np.array([[-np.inf], [np.inf]]), (2, len(law.point))
        ).copy()
    elif record["method"] == realize.LOOP:
        terms, _ = predict.unpack(m["baseline"])
        low, high = edits.bounds(terms)
        if m["feedback"] is not None:
            low, high = np.r_[low, -edits.CAP], np.r_[high, edits.CAP]
    elif record["method"] == realize.GAIN:
        trial = m["trial"]
        graph = InputGraph(m["model"], trial["driver"], trial["lag"])
        low, high = np.array([r[1:] for r in graph.table], float).T
        if graph.lag:
            k = len(graph.columns)
            low = np.r_[low, graph.bounds[0][k:]]
            high = np.r_[high, graph.bounds[1][k:]]
    elif record["method"] == "balance":
        trial = m["search"]["roster"][m["models"]["selected"]]
        low, high = rollout.limits(ports.Graph.restore(trial["graph"]))
    else:
        raise ValueError("Unsupported coefficient adapter")
    if (
        len(low) != len(law.point)
        or np.any(law.point < low - 1e-10)
        or np.any(law.point > high + 1e-10)
    ):
        raise ValueError("Inconsistent inherited coefficient bounds")
    return low, high


@dataclass
class System:
    law: flow.Law
    low: np.ndarray
    high: np.ndarray
    contract: inherited.Contract = dc_field(default_factory=inherited.Contract)

    @classmethod
    def load(cls, record: dict, requests: list[dict]):
        law, contract = inherited.bind(record, kernels.load(record, requests))
        return cls(law, *limits(record, law), contract)

    def structural(self, model):
        """Preserve both direct support and representation-specific invariants."""
        self.check(model)
        core = field(self.law, model["terms"])
        proof = inherited.verify(self.contract, core, model["point"])
        return proof | {
            "support": pattern(core, model["point"]) == self.baseline_structure
        }

    def initial(self):
        return {"point": self.law.point.tolist(), "terms": []}

    def ranges(self, model: dict) -> np.ndarray:
        """Symmetric trust region. Keep initial, zero and boundary parameters fixed."""
        old = np.asarray(model["point"][: len(self.law.point)], float)
        trust = np.minimum.reduce(
            [0.35 * np.abs(old), 0.6 * (old - self.low), 0.6 * (self.high - old)]
        )
        trust = np.clip(trust, 0.0, np.inf)
        trust[list(set(range(len(old))) - set(self.law.free))] = 0.0
        return np.r_[trust, [float(t["radius"]) for t in model["terms"]]]

    def check(self, model: dict) -> None:
        q = self.law.point
        n = len(q)
        p = np.asarray(model["point"], float)
        if p.shape != (n + len(model["terms"]),) or not np.isfinite(p).all():
            raise ValueError("Wrong coefficient vector")
        fix = list(set(range(n)) - set(self.law.free))
        if (
            np.any(p[:n] < self.low - 1e-10)
            or np.any(p[:n] > self.high + 1e-10)
            or not np.array_equal(q[fix], p[fix])
            or np.any(np.sign(p[:n]) != np.sign(q))
        ):
            raise ValueError("Original bounds, signs or preparation changed")
        if len(model["terms"]) > 2:
            raise ValueError("Revision budget exhausted")
        for t, gain in zip(model["terms"], p[n:], strict=True):
            check_term(self.law, t)
            if abs(gain) > 4 * t["radius"] + 1e-14:
                raise ValueError("Gain out of range")

    @cached_property
    def baseline_structure(self):
        return pattern(field(self.law, []), self.law.point)

    def preserves(self, model):
        self.check(model)
        # Derivatives of the actual RHS and observation map after substitution.
        return (
            pattern(field(self.law, model["terms"]), model["point"])
            == self.baseline_structure
        )


def check_term(law: flow.Law, term: dict) -> None:
    j = term["port"]
    if type(j) is not int or not 0 <= j < len(law.ports):
        raise ValueError("Unknown port")
    port = law.ports[j]
    if len(term["axes"]) != 2 or port.mode not in (
        "additive",
        "coefficient",
        "speed",
        "algebraic",
        "rate",
    ):
        raise ValueError("Invalid correction")
    for k, center, width in term["axes"]:
        if (
            type(k) is not int
            or not 0 <= k < len(law.levels)
            or law.levels[k] not in port.sources
            or not np.isfinite([center, width]).all()
            or width <= 0
        ):
            raise ValueError("Undeclared or unscaled argument")
    if not np.isfinite(term["radius"]) or not 0 < term["radius"] <= 1e8:
        raise ValueError("Unbounded coefficient")
    operators.checked(term["operation"], term["template"], tuple(term["settings"]))


def args(core):
    return [ca.SX.sym(k, core.size1_in(i)) for i, k in enumerate(("x", "u"))]


def field(law: flow.Law, terms: list[dict]):
    """Causal composition in algebraic order. Offset e is a diagnostic only."""
    x, u = args(law.core)
    n = len(law.point)
    p = ca.SX.sym("gains", n + len(terms))
    extra = ca.SX.sym("pulse", len(law.ports))
    amps = ca.SX(extra)
    for t in terms:
        check_term(law, t)
    locations = {t["port"] for t in terms}

    # If a coefficient's argument is an algebraic output, its own edits must
    # already have been applied. A cycle is an implicit equation and is refused.
    links = {i: set() for i in sorted(locations)}
    if terms:
        base = law.core(x, u, p[:n], extra)[2]
        for t in terms:
            for k, _, _ in t["axes"]:
                active = ca.jacobian(base[k], extra).sparsity().get_triplet()[1]
                links[t["port"]].update(locations.intersection(active))
    for j in TopologicalSorter(links).static_order():
        site = law.ports[j]
        values = law.core(x, u, p[:n], amps)[2]
        total = extra[j]
        for i, t in enumerate(terms):
            if t["port"] == j:
                coords = [ca.tanh((values[k] - c) / s) for k, c, s in t["axes"]]
                total += p[n + i] * operators.symbolic(t, *coords)
        # Keep the multiplier strictly positive even when tanh rounds to one.
        amps[j] = (
            0.95 * ca.tanh(total / 0.95)
            if site.mode in ("coefficient", "speed")
            else total
        )
    f, y, levels = law.core(x, u, p[:n], amps)
    return ca.Function("field", [x, u, p, extra], [f, y, levels])


def pattern(core, point):
    x, u = args(core)
    rhs, obs, levels = core(x, u, ca.SX(point), ca.SX.zeros(core.size1_in(3)))
    # Standalone names and ordering never affect this mask. It is conservative
    # when two symbolic paths cancel only through a nontrivial identity.
    jac = ca.jacobian(ca.vertcat(rhs, obs, levels), ca.vertcat(x, u))
    return jac.sparsity().get_triplet()


def shift(model: dict, coords: list[int], steps: np.ndarray, z: np.ndarray) -> dict:
    new = np.asarray(model["point"], float).copy()
    change = np.asarray(z, float)
    if (
        change.shape != (len(coords),)
        or steps.shape != change.shape
        or np.any(abs(change) > 1.00000001)
    ):
        raise ArithmeticError("Outside fit box")
    new[coords] += steps * change
    if not np.isfinite(new).all():
        raise ArithmeticError("Nonfinite fit")
    return {**model, "point": new.tolist()}
