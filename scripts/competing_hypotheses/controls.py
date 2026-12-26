"""Independent known-truth schedules for tests of automatically derived rivals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from scripts.graph_release.bayes import Branch
from scripts.graph_release.topology import Fact, Graph
from scripts.pathway_assessment.inference import Bank
from scripts.pathway_assessment.specification import Obligation

from .generation import Axis, Hypothesis, generate
from .lag import Cascade, parallel

A, B, K = 0.8, 2.3, 0.6
SD = 0.15
N = 30
EVENTS = 5
DT = 0.2


@dataclass(frozen=True)
class Control:
    roster: tuple[Hypothesis, ...]
    bank: Bank
    labels: dict[str, tuple[bool, ...]]


def schedules(controlled: bool) -> np.ndarray:
    """Two upstream causes, a stock input, and one regulator-only input."""
    x = np.zeros((EVENTS, N, 4))
    x[0:2, 1:9, 0] = 1.6
    x[0:2, 9:13, 1] = 0.8
    x[1, 6:14, 2] = 1.0
    x[2, 2:10, 1] = 1.3
    x[2, 12:18, 0] = 0.7
    x[3:, 1:7, 0] = 2
    x[3:, 12:23, 1] = 1.5
    x[3:, 6:14, 2] = 1.2
    if controlled:
        x[4, 3:9, 3] = 2.1
    return x


def flows(u: np.ndarray) -> np.ndarray:
    """Exact constant-forcing flows in regressor coordinates, all starts zero."""
    # R, Z, V, filtered R, filtered Z, filtered V, filtered stock input.
    system = np.zeros((11, 11))
    system[0, [0, 7, 8, 10]] = [-A, 1, 0.7, 1]
    system[1, [0, 1]] = [1, -B]
    system[2, [2, 7, 8]] = [-B, 1, 0.7]
    system[3:7, :] = -K * np.eye(11)[3:7]
    system[3:6, :3] = np.eye(3)
    system[6, 9] = 1
    state = np.zeros((len(u), 7))
    phi = expm(DT * system)[:7]
    history = []
    for step in u.transpose(1, 0, 2):
        state = np.column_stack((state, step)) @ phi.T
        history.append(state)
    return np.array(history).transpose(2, 1, 0)


def design(*, controlled: bool, measured: bool) -> Control:
    """Compile complete structures from the upstream block and opposing rates."""
    cascade = Cascade("r", "d", "g", ("u", "v"), ("h",))
    rules = (
        Obligation("input", frozenset({Fact("w", "g")})),
        Obligation("delayed_loss", frozenset({Fact("r", "d", "delayed_path")})),
    )

    def graph(p):
        g = cascade.route(p)
        e = {(x, "r") for x in cascade.shared + cascade.exclusive}
        if p["port"] == "on":
            e.add(("w", "g"))
        return g | Graph(edges=frozenset(e)), {}

    roster = generate((*cascade.axes(), Axis("port", ("off", "on"))), rules, graph)
    r, z, v, gr, gz, gv, gw = flows(schedules(controlled))
    q = parallel(r, v, z, a=A, b=B, exclusive_active=controlled)
    gq = parallel(gr, gv, gz, a=A, b=B, exclusive_active=controlled)
    zero = np.zeros_like(z)

    def stack(reg, stock, loss):
        return np.stack([reg, stock, loss][: 3 if measured else 2]).ravel() / SD

    mu = stack(r, zero, zero)
    branches = []
    for item in roster:
        p = item.choice
        columns = []
        route = p["slow"]
        if route != "none":
            if route == "parallel":
                columns.append(stack(zero, -gq, q))
            elif route == "serial":
                columns.append(stack(zero, -gz, z))
            elif route == "supply":
                columns.append(stack(zero, -gz, zero))
            else:
                raise ValueError("Unsupported slow role")
        if p["now"] == "on":
            columns.append(stack(zero, -gr, r))
        if p["port"] == "on":
            columns.append(stack(zero, gw, zero))
        x = np.column_stack(columns) if columns else np.empty((mu.size, 0))
        branches.append(Branch(item.key, item.facts, mu, x))
    labels = {f.key: tuple(f.key not in item.fails for item in roster) for f in rules}
    return Control(roster, tuple(branches), labels)
