"""Compile signed one-state hypotheses without evaluating proposer text.

Represent the state internally as (z - center) / scale. In original units
tau * z' = driver - z with z(0) = center. A named target is always computed
from the evolving model, including when it is the driver.
"""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import casadi as ca
import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import inherited, numeric, system
from scripts.phase_c_run import evidence
from scripts.protected_rehearsal import wiring
from scripts.shape_screen import flow


class Link(NamedTuple):
    driver: str
    target: str
    sign: int


def endpoints(record: dict) -> tuple[list[str], list[str]]:
    layout = record["layout"]
    targets = layout["initial"]
    return sorted(targets + layout["inputs"] + layout["auxiliaries"]), sorted(targets)


def port(team: system.System, target: str) -> int:
    """Permit a unit additive intervention at one explicit equation only."""
    law = team.law
    if team.contract.fixed_decay or team.contract.stores or target not in law.targets:
        raise ValueError("Unsupported structural contract")
    idx = next((i for i, p in enumerate(law.ports) if p.name == target), None)
    if idx is None or law.ports[idx].mode not in ("rate", "algebraic"):
        raise ValueError("Missing additive equation")
    site = law.ports[idx]
    if site.equations != (target,):
        raise ValueError("Coupled coefficient")
    x, u = system.args(law.core)
    e = ca.SX.sym("e", len(law.ports))
    f, y, _ = law.core(x, u, ca.SX(law.point), e)
    j = law.targets.index(target)
    value = y[j] if site.mode == "algebraic" else f[law.levels.index(target)]
    if not ca.simplify(ca.jacobian(value, e)[idx] - 1).is_zero():
        raise ValueError("Unresolved recipient sensitivity")
    if site.mode == "rate":
        slope = ca.simplify(ca.jacobian(y[j], x)[law.levels.index(target)])
        if not slope.is_constant() or not float(slope) > 0:
            raise ValueError("Unknown target orientation")
    return idx


def occupied(record: dict, driver: str, target: str) -> list[str]:
    """Conservative duplicate test, regardless of gain, name or wording."""
    deps = record["dependencies"]
    hidden = record["initials"].keys() - set(record["layout"]["initial"])
    return sorted(h for h in hidden if driver in deps[h] and h in deps[target])


def declaration(record: dict, proof: dict, link: Link) -> dict:
    """Reapply the frozen path clauses and the conditional training witnesses."""
    sources, targets = endpoints(record)
    u, v, sign = link
    if (
        u not in sources
        or v not in targets
        or type(sign) is not int
        or sign not in (-1, 1)
    ):
        raise ValueError("Invalid graph coordinates")
    if occupied(record, u, v):
        raise ValueError("Already represented")
    deps = record["dependencies"].copy()
    name = wiring._name(set(deps) | set(sources), "@exposure")
    deps[name] = [u, name]
    deps[v] = [*deps[v], name]
    candidate = record | {
        "dependencies": deps,
        "initials": record["initials"] | {name: 0.0},
        "artifact_sha256": content_hash([record["artifact_sha256"], list(link)]),
    }
    check = evidence.audit(proof, candidate)
    # An empty clause rules out exact interpolation by *any* such graph. As
    # in the frozen forecaster this remains a warning for approximate fits.
    original = evidence.audit(proof, record)
    inherited_only = all(
        proof["interpretation"] == "conditional_exact_interpolation"
        and w["any_of"] == []
        and w in original["obstructions"]
        for w in check.get("obstructions", [])
    )
    if (
        check["reading"] == "unparsed"
        or check["paths"] not in ("represented", "no_projected_paths")
        or check.get("possible_exclusions")
        or check.get("missing")
        or not inherited_only
    ):
        raise ValueError("Public graph or training contradiction")
    return check


def clock(law: flow.Law, events: list[dict]) -> float:
    """Number of public time units per integration unit, common to all events."""
    ratios = np.concatenate(
        [np.diff(q["time"]) / s.dt for q, s in zip(events, law.schedules, strict=True)]
    )
    value = float(np.median(ratios))
    if not 0 < value < np.inf or not np.allclose(ratios, value, rtol=1e-9, atol=0):
        raise ValueError("Unresolved solver clock")
    return value


def driver_values(team, law, curve, driver: str, events: list[dict]):
    """Choose the origin from a declared equilibrium or training starts only."""
    if driver in law.targets:
        raw = curve.y[:, law.targets.index(driver)]
    else:
        raw = np.concatenate([(r["inputs"] | r["auxiliaries"])[driver] for r in events])
    starts = np.cumsum([0, *[len(r["time"]) for r in events[:-1]]])
    center = float(np.median(raw[starts]))
    if team.contract.neutral:
        if driver in law.targets:
            _, y, _ = law.core(
                np.zeros(law.core.size1_in(0)),
                np.zeros(law.core.size1_in(1)),
                law.point,
                np.zeros(len(law.ports)),
            )
            center = float(y[law.targets.index(driver)])
        else:
            # A locked loss or unidentified forcing has no editable control origin.
            center = wiring.origin(team, driver)
    scale = float(np.max(abs(raw - center)))
    if not (1e-10 < scale < 1e12 and np.ptp(raw) > 1e-10 and abs(center) < 1e12):
        raise ValueError("Constant or unscaled channel")
    return (raw - center) / scale, center, scale


class Augmented(system.System):
    """Keep the original fitted vector and every pre-existing term fixed."""

    def __init__(self, law, base, link: Link, site: int):
        super().__init__(
            law,
            np.full(len(law.point), -np.inf),
            np.full(len(law.point), np.inf),
            base.contract,
        )
        self.link = link
        self.site = site

    def check(self, model):
        p = np.asarray(model["point"], float)
        if (
            model["terms"]
            or p.shape != self.law.point.shape
            or not np.isfinite(p).all()
            or not np.array_equal(p[:-2], self.law.point[:-2])
            or self.link.sign * p[-2] <= 0
            or abs(p[-1]) > 50
        ):
            raise ValueError("Inactive, reversed or altered realization")

    def structural(self, model):
        self.check(model)
        law = self.law
        p = model["point"]
        verdict = inherited.verify(self.contract, law.core, p)
        x, u = system.args(law.core)
        f, y, _ = law.core(x, u, ca.SX(p), ca.SX.zeros(len(law.ports)))
        name = self.link.target
        receiver = (
            f[law.levels.index(name)]
            if law.ports[self.site].mode == "rate"
            else y[law.targets.index(name)]
        )
        effect = ca.simplify(ca.jacobian(receiver, x)[-1])
        active = effect.is_constant() and float(effect) * self.link.sign > 0
        return verdict | {"support": bool(active)}


def extend(team, original, events, offer: dict) -> Augmented:
    """Attach a genuine differential state to the frozen, fully composed law."""
    link = Link(*offer["link"])
    law = numeric.bundle(team, original)
    site = port(team, link.target)
    driver = link.driver
    center, scale = offer["center"], offer["scale"]
    if (
        type(link.sign) is not int
        or link.sign not in (-1, 1)
        or not np.isfinite([center, scale]).all()
        or scale <= 0
    ):
        raise ValueError("Unsafe signed route")
    n, n_inputs, n_par, n_sites = (law.core.size1_in(i) for i in range(4))
    external = driver not in law.targets
    x, u, p, e = [
        ca.SX.sym(k, z)
        for k, z in zip(
            "xupe", (n + 1, n_inputs + external, n_par + 2, n_sites), strict=True
        )
    ]
    change = ca.SX(e)
    change[site] += p[-2] * x[-1]
    f, y, levels = law.core(x[:n], u[:n_inputs], p[:n_par], change)
    drive = u[-1] if external else (y[law.targets.index(driver)] - center) / scale
    rate = clock(law, events) * (drive - x[-1]) * ca.exp(-p[-1])
    labels = list(law.levels)
    labels.insert(n, wiring._name(labels, "@exposure"))
    coords = ca.vertcat(levels[:n], x[-1], levels[n:])
    if external:
        labels.append(wiring._name(labels, "@exposure_input"))
        coords = ca.vertcat(coords, u[-1])
    core = ca.Function("response_state", [x, u, p, e], [ca.vertcat(f, rate), y, coords])
    schedules = []
    for event, s in zip(events, law.schedules, strict=True):
        signals = s.signals
        if external:
            series = (event["inputs"] | event["auxiliaries"])[driver]
            signals = np.column_stack((signals, (np.asarray(series) - center) / scale))
        schedules.append(flow.Schedule(np.r_[s.start, 0.0], signals, s.dt))
    point = np.r_[law.point, offer["gain"], np.log(offer["tau"])]
    augmented = replace(
        law,
        core=core,
        point=point,
        levels=labels,
        schedules=schedules,
        free=[n_par, n_par + 1],
    )
    result = Augmented(augmented, team, link, site)
    result.check(result.initial())
    return result
