"""Input-only portable replay and independent three-eighths Runge-Kutta audit."""

from __future__ import annotations

from collections import defaultdict
from graphlib import TopologicalSorter

import casadi as ca
import numpy as np

from autoformalism.staged_topology import content_hash
from scripts.shape_screen import flow

from . import numeric, operators, system

FORMAT = "coupled-training-extension-1"


def export(parent, model, parts):
    """Retain original typed adapter parameters, all changes and numerical policy."""
    item = {"format": FORMAT, "parent": parent, "model": model, "parts": parts}
    return item | {"sha256": content_hash(item)}


def predict(item: dict, requests: list[dict]) -> list[dict]:
    """Accepted inputs have initial observations but no later targets."""
    if item.get("format") != FORMAT or item.get("sha256") != content_hash(
        {k: v for k, v in item.items() if k != "sha256"}
    ):
        raise ValueError("Different portable revision")
    parent, model = item["parent"], item["model"]
    team = system.System.load(parent, requests)
    proof = team.structural(model)
    if not proof["eligible"] or not proof["support"]:
        raise ValueError("Graph obligations differ")
    law = numeric.bundle(team, model)
    outputs, _, _ = flow.simulate(law, item["parts"], theta=np.empty(0))
    return [
        {t: row.tolist() for t, row in zip(law.targets, x.T, strict=True)}
        for x in outputs
    ]


def _order(law, terms):
    """Use the unedited graph to read algebraic dependencies of each gain."""
    x, u = system.args(law.core)
    p = ca.SX.sym("p", len(law.point))
    a = ca.SX.sym("a", len(law.ports))
    levels = law.core(x, u, p, a)[2]
    dependency = ca.jacobian(levels, a).sparsity().get_triplet()
    active = {t["port"] for t in terms}
    links = {i: set() for i in sorted(active)}
    for t in terms:
        sources = {k for k, _, _ in t["axes"]}
        for i, j in zip(*dependency, strict=True):
            if i in sources and j in active:
                links[t["port"]].add(j)
    return tuple(TopologicalSorter(links).static_order())


class _Field:
    """Unedited core plus a separate NumPy/SciPy evaluator of mathematical proposals."""

    def __init__(self, law, model, size):
        self.law = law
        n = len(law.point)
        self.p = ca.DM(np.repeat(np.asarray(model["point"][:n])[:, None], size, axis=1))
        self.zero = np.zeros((len(law.ports), size))
        terms = model["terms"]
        self.groups = []
        for j in _order(law, terms):
            adjustments = [
                (t, v)
                for t, v in zip(terms, model["point"][n:], strict=True)
                if t["port"] == j
            ]
            self.groups.append((j, adjustments))
        # All supplied adapters expose state and input coordinates followed
        # by zero or more derived signals. Verify the two end blocks.
        x, u = system.args(law.core)
        levels = law.core(x, u, ca.SX(law.point), ca.SX.sym("e", len(law.ports)))[2]
        direct = ca.vertcat(x, u)
        self.direct = levels.shape == direct.shape and ca.is_equal(levels, direct)
        self.rhs = law.core.map(size)

    def __call__(self, x, u, read=False):
        dx = ca.DM(x)
        du = ca.DM(u)
        amps = self.zero.copy()
        for j, adjustments in self.groups:
            if self.direct:
                levels = np.vstack((x, u))
            else:
                levels = self.rhs(dx, du, self.p, ca.DM(amps))[2].full()
            change = 0.0
            for t, gain in adjustments:
                axes = [np.tanh((levels[k] - c) / s) for k, c, s in t["axes"]]
                change += gain * operators.numerical(t, *axes)
            if self.law.ports[j].mode in ("coefficient", "speed"):
                change = 0.95 * np.tanh(change / 0.95)
            amps[j] = change
        return self.rhs(dx, du, self.p, ca.DM(amps))[int(read)].full()


def alternative(law, model, parts):
    """Independent numerical method and nonlinear evaluation on the same grid."""
    if type(parts) is not int or not 1 <= parts <= 128:
        raise ValueError("Invalid step count")
    groups = defaultdict(list)
    for i, event in enumerate(law.schedules):
        groups[len(event.dt)].append(i)
    events = [None] * len(law.schedules)
    for count, index in groups.items():
        size = len(index)
        f = _Field(law, model, size)
        x = np.column_stack([law.schedules[k].start for k in index])
        signal = np.stack([law.schedules[k].signals for k in index], axis=-1)
        time = np.column_stack([law.schedules[k].dt for k in index])
        data = [f(x, signal[0], True)]
        for k in range(count):
            h = time[k] / parts
            du = (signal[k + 1] - signal[k]) / parts
            for s in range(parts):
                u = signal[k] + s * du
                a = f(x, u)
                b = f(x + h * a / 3, u + du / 3)
                c = f(x + h * (b - a / 3), u + du * 2 / 3)
                d = f(x + h * (a - b + c), u + du)
                x = x + h * (a + 3 * b + 3 * c + d) / 8
            data.append(f(x, signal[k + 1], True))
        v = np.asarray(data)
        if not np.isfinite(v).all():
            raise ArithmeticError("Independent integration failed")
        for i, j in enumerate(index):
            events[j] = v[:, :, i]
    return events
