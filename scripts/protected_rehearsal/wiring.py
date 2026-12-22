"""One public input may enter a provably additive rate, directly or by a new filter.

The extra column is a fixed scaling of the supplied driver. No target history,
internal coordinate of the simulator or event identifier is a model argument.
"""

from __future__ import annotations

import math
from dataclasses import replace

import casadi as ca
import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import inherited, system
from scripts.graph_release.topology import Fact
from scripts.phase_c_run import evidence
from scripts.shape_screen import flow

KINDS = ("direct", "lag", "difference", "both")
MEMORY = "@filtered_input"
SCALED = "@input_scaled"


def _name(used, stem: str) -> str:
    while stem in used:
        stem += "_"
    return stem


def origin(base: system.System, driver: str) -> float:
    """A neutral-equilibrium contract fixes the zero of each public control."""
    if not base.contract.neutral:
        return 0.0
    payload = base.contract.transport_payload
    if not payload:
        raise ValueError("Unspecified neutral control")
    graph = payload["model"]["graph"]
    terms = [v["origin"] for v in graph["external"] if v["name"] == driver]
    if graph["driver"]["driver"] == driver:
        terms.append(graph["driver"]["zero"])
    if len(terms) != 1 or not math.isfinite(terms[0]):
        raise ValueError("Unspecified neutral control")
    return float(terms[0])


def signal(base: system.System, route: dict, request: dict) -> np.ndarray:
    """Use exactly the same centering in ranking, fitting and public prediction."""
    driver = route["driver"]
    center = origin(base, driver)
    if center != route.get("origin", 0.0):
        raise ValueError("Different control origin")
    raw = np.asarray(request["inputs"][driver], float)
    return (raw - center) / route["scale"]


def port_check(base: system.System, index: int) -> bool:
    """The perturbation must only add one rate, with a unit coefficient."""
    law = base.law
    if type(index) is not int or not 0 <= index < len(law.ports):
        raise ValueError("Unknown rate")
    site = law.ports[index]
    if site.mode != "rate" or site.equations != (site.name,):
        return False
    x, u = system.args(law.core)
    if site.name not in law.levels[: x.numel()]:
        return False
    k = law.levels.index(site.name)
    if k in base.contract.stores:
        return False
    p = ca.SX.sym("p", len(law.point))
    a = ca.SX.sym("a", len(law.ports))
    all_values = ca.vertcat(*law.core(x, u, p, a))
    response = ca.jacobian(all_values, a)[:, index]
    response[k] -= 1.0
    return bool(ca.simplify(response).is_zero())


def declaration(base, record: dict, route: dict) -> dict:
    """Add edges to an independent graph description before any numerical fit."""
    index, kind, driver = route["port"], route["kind"], route["driver"]
    if (
        kind not in KINDS
        or driver not in record["layout"]["inputs"]
        or not port_check(base, index)
        or not np.isfinite(route["scale"])
        or route["scale"] <= 0
        or origin(base, driver) != route.get("origin", 0.0)
    ):
        raise ValueError("Invalid input or change site")
    if base.contract.transport_payload:
        # Do not graft a second occurrence of a fixed external loss.
        protected = base.contract.transport_payload["model"]["graph"].get("loss")
        if protected and driver == protected["name"]:
            raise ValueError("Locked external flux")
    law = base.law
    name = law.ports[index].name
    dependencies = dict(record["dependencies"])
    initials = dict(record["initials"])
    if name not in initials or name not in dependencies:
        raise ValueError("Missing dynamic target")
    sources = list(dependencies[name])
    if kind != "lag":
        if driver in sources or driver in law.ports[index].sources:
            raise ValueError("Duplicated direct gain")
        # A conservative declaration can omit an inlined algebraic route.
        # Avoid treating another copy of the same input as an independent gain.
        nx = law.core.size1_in(0)
        m = law.core.size1_in(1)
        if driver in law.levels[len(law.levels) - m :]:
            x, u = system.args(law.core)
            f = law.core(
                x, u, ca.SX.sym("p", len(law.point)), ca.SX.zeros(len(law.ports))
            )[0]
            col = law.levels.index(driver) - (len(law.levels) - m)
            if nx and not ca.jacobian(f[law.levels.index(name)], u)[col].is_zero():
                raise ValueError("Duplicated numerical input")
        sources.append(driver)
    if kind != "direct":
        memory = _name(set(law.levels) | set(dependencies) | {driver}, MEMORY)
        sources.append(memory)
        dependencies[memory] = [driver, memory]
        initials[memory] = 0.0
    dependencies[name] = sources
    return record | {
        "dependencies": dependencies,
        "initials": initials,
        "artifact_sha256": content_hash([record["artifact_sha256"], route]),
    }


def admissible(base, record, proof, route, target):
    """Preserve disjunctions and reject even possible prohibited influences."""
    candidate = declaration(base, record, route)
    result = evidence.audit(proof, candidate)
    if result["paths"] not in ("represented", "no_projected_paths"):
        raise ValueError("Failed public graph audit")
    if result["reading"] == "unparsed":
        raise ValueError("No binding for the public constraints")
    facts = evidence.support(record)
    site = base.law.ports[route["port"]].name
    if (
        facts is None
        or target not in base.law.targets
        or (site != target and Fact(site, target) not in facts)
    ):
        raise ValueError("No path to nominated output")
    if result.get("possible_exclusions") or result.get("missing"):
        raise ValueError("Public path conflict")
    return result


def size(kind: str) -> int:
    return {"direct": 1, "lag": 2, "difference": 2, "both": 3}[kind]


def convert(law: flow.Law, model: dict, kind: str, values: list | None) -> dict:
    """Insert graph parameters and a state before previously fitted equation edits.

    Supplying values maps from the old parameter order. None inverts the map.
    """
    n, k = len(law.point), size(kind)
    nx = law.core.size1_in(0)
    v = list(model["point"])
    if values is None:
        points = v[:n] + v[n + k :]
        step = -1
    else:
        if len(values) != k:
            raise ValueError("Invalid number of link parameters")
        points = v[:n] + values + v[n:]
        step = 1
    terms = []
    for term in model["terms"]:
        axes = []
        for j, c, s in term["axes"]:
            if kind != "direct" and j >= nx:
                if j == nx and step < 0:
                    raise ValueError("New state used by a frozen correction")
                j += step
            axes.append([j, c, s])
        terms.append(term | {"axes": axes})
    return {"terms": terms, "point": points}


def _gain(kind, p, signal, h):
    if kind == "direct":
        return p[0] * signal
    if kind == "lag":
        return p[0] * h
    if kind == "difference":
        return p[0] * (signal - h)
    return p[0] * signal + p[1] * h


class Extended(system.System):
    """Preserve signs, preparations and support in the augmented ODE."""

    def __init__(self, base, law, route):
        self.base = base
        self.route = route
        k = size(route["kind"])
        super().__init__(
            law,
            np.r_[base.low, np.full(k, -np.inf)],
            np.r_[base.high, np.full(k, np.inf)],
            base.contract,
        )

    def check(self, model):
        self.base.check(convert(self.base.law, model, self.route["kind"], None))
        p = np.asarray(model["point"], float)
        n = len(self.law.point)
        if p.shape != (n + len(model["terms"]),) or not np.isfinite(p).all():
            raise ValueError("Nonfinite or incomplete augmented model")
        if self.route["kind"] != "direct" and abs(p[n - 1]) > 50:
            raise ValueError("Implausible filter rate")

    def structural(self, model):
        self.check(model)
        kind, port = self.route["kind"], self.route["port"]
        parent = convert(self.base.law, model, kind, None)
        proof = self.base.structural(parent)
        n, m = len(self.base.law.point), len(self.law.point)
        params = np.array(model["point"][n:m])
        active = bool(np.all(params[: 2 if kind == "both" else 1] != 0))
        field = system.field(self.law, model["terms"])
        x, u = system.args(field)
        f = field(x, u, ca.SX(model["point"]), ca.SX.zeros(len(self.law.ports)))[0]
        destination = self.law.levels.index(self.law.ports[port].name)
        if kind != "lag":
            active &= not ca.jacobian(f[destination], u)[-1].is_zero()
        if kind != "direct":
            active &= (
                not ca.jacobian(f[-1], u)[-1].is_zero()
                and not ca.jacobian(f[destination], x)[-1].is_zero()
            )
        if self.contract.neutral:
            # In addition to the original signature, check the complete field
            # at rest including the new input and any new differential state.
            check = inherited.verify(self.contract, field, model["point"])
            proof = proof | {
                "augmented": check,
                "eligible": bool(proof["eligible"] and check["eligible"]),
            }
        return proof | {"support": bool(proof["support"] and active), "active": active}


def extend(base: system.System, requests: list, route: dict, start: list) -> Extended:
    """Bind the same normalized input at every substep, with no future measurements."""
    law = base.law
    kind = route["kind"]
    lag = kind != "direct"
    k, n, nx, m = size(kind), len(law.point), law.core.size1_in(0), law.core.size1_in(1)
    if (
        len(start) != k
        or not port_check(base, route["port"])
        or not 0 < route["scale"] < math.inf
    ):
        raise ValueError("Invalid link")
    x, u, p, e = [
        ca.SX.sym(s, d)
        for s, d in zip("xupe", (nx + lag, m + 1, n + k, len(law.ports)), strict=True)
    ]
    amplitude = ca.SX(e)
    amplitude[route["port"]] += _gain(kind, p[n:], u[-1], x[-1])
    f, y, levels = law.core(x[:nx], u[:m], p[:n], amplitude)
    names = list(law.levels)
    if lag:
        f = ca.vertcat(f, (u[-1] - x[-1]) * ca.exp(-p[-1]))
        levels = ca.vertcat(levels[:nx], x[-1], levels[nx:])
        names.insert(nx, _name(set(names) | {route["driver"]}, MEMORY))
    names.append(_name(names, SCALED))
    core = ca.Function("augmented", [x, u, p, e], [f, y, ca.vertcat(levels, u[-1])])
    designs = []
    for q, r in zip(law.schedules, requests, strict=True):
        drive = signal(base, route, r)
        designs.append(
            flow.Schedule(
                np.r_[q.start, 0.0] if lag else q.start,
                np.column_stack((q.signals, drive)),
                q.dt,
            )
        )
    extended = replace(
        law,
        core=core,
        levels=names,
        point=np.r_[law.point, start],
        free=law.free + list(range(n, n + k)),
        schedules=designs,
    )
    return Extended(base, extended, route)
