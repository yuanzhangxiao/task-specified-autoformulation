"""A registered mathematical example. No patient or benchmark model is used."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from scripts.graph_release.bayes import Branch, Claim
from scripts.graph_release.topology import Fact, Graph

from .inference import Bank
from .questions import Labels, evaluate

DT = 0.25
N = 24
SD = 0.15
ROUTES = ("absent", "current", "serial", "parallel", "supply", "mixed")
REJOIN = 10  # number of intervals completed in the imposed excursion
CLAIMS = {
    "stock_input": Claim((frozenset({Fact("w", "G")}),)),
    "delayed_loss": Claim((frozenset({Fact("R", "D", "delayed_path")}),)),
}
STOCK_LAG = Claim((frozenset({Fact("R", "G", "delayed_path")}),))


@dataclass(frozen=True)
class Design:
    bank: Bank
    labels: dict[str, Labels]
    stock_lag: Labels
    channels: tuple[str, ...]
    controlled: bool
    identity_error: float


def schedules(controlled: bool) -> np.ndarray:
    """Time-constant forcings on each interval. Last two runs share u and w."""
    x = np.zeros((4, N, 3))
    x[0:2, 1:7, 0] = 1.25
    x[1, 4:10, 1] = 1.0
    x[2:, 1:7, 0] = 2.0
    x[2:, 12:17, 0] = 1.0
    x[2:, 3:11, 1] = 0.75
    if controlled:
        # A prescribed displacement of R with exact zero at interval 10.
        x[3, 2:6, 2] = 3.0
        x[3, 6:REJOIN, 2] = -3.0 * np.exp(-4 * DT)
    return x


def traces(controlled: bool) -> np.ndarray:
    """Exact linear flows for R, Z, V and their three stock filters, plus w."""
    # R' = u + h - R, Z' = R - 2Z, V' = u - 2V.
    # For each of R,Z,V,w, keep its convolution with exp(-0.5 t).
    a = np.zeros((10, 10))
    a[0, [0, 7, 9]] = [-1, 1, 1]
    a[1, [0, 1]] = [1, -2]
    a[2, [2, 7]] = [-2, 1]
    a[3:7, 3:7] = -0.5 * np.eye(4)
    a[3:6, :3] = np.eye(3)
    a[6, 8] = 1
    phi = expm(DT * a)[:7]
    state = np.zeros((4, 7))
    result = []
    for inputs in schedules(controlled).swapaxes(0, 1):
        state = np.column_stack((state, inputs)) @ phi.T
        result.append(state)
    return np.array(result).transpose(2, 1, 0)


def facts(route: str, stock_input: bool) -> frozenset[Fact]:
    """Compute the claims from active edges, including hidden-node signatures."""
    if route not in ROUTES:
        raise ValueError("Unregistered route")
    states = {"R", "G"}
    edges = {("u", "R")}
    if stock_input:
        edges.add(("w", "G"))
    if route in {"serial", "mixed", "supply"}:
        states.add("Z")
        edges.update({("R", "Z"), ("Z", "S" if route == "supply" else "D")})
    if route in {"current", "parallel", "mixed"}:
        edges.add(("R", "D"))
    if route == "parallel":
        states.add("V")
        edges.update({("u", "V"), ("V", "D")})
    if route != "absent":
        edges.add(("S" if route == "supply" else "D", "G"))
    graph = Graph(frozenset(states), frozenset(edges))
    return graph.support(frozenset({"R", "D", "G"}))


def design(*, controlled: bool, measured: bool) -> Design:
    """Share each fitted coefficient over all outputs, clocks and events."""
    r, z, v, gr, gz, gv, gw = traces(controlled)
    zero = np.zeros_like(r)
    channels = ("R", "G", "D") if measured else ("R", "G")

    def pack(regulator, stock, loss):
        cube = np.stack([regulator, stock, loss][: len(channels)])
        return cube.ravel() / SD

    mean = pack(r, zero, zero)
    serial = pack(zero, -gz, z)
    current = pack(zero, -gr, r)
    parallel = pack(zero, -(gr - gv), r - v)
    error = float(max(np.max(abs(r - v - z)), np.max(abs(gr - gv - gz))))
    if not controlled:
        # Algebraic equality holds for every u and w at h=0. Check its
        # independent implementations before using common prior coordinates.
        if error > 1e-12:
            raise ArithmeticError("Ordinary-flow identity failed")
        parallel = serial
    columns = {
        "absent": [],
        "current": [current],
        "serial": [serial],
        "parallel": [parallel],
        "supply": [pack(zero, -gz, zero)],
        "mixed": [serial, current],
    }
    members = []
    for name, base in columns.items():
        for present in (False, True):
            x = [*base]
            if present:
                x.append(pack(zero, gw, zero))
            matrix = np.column_stack(x) if x else np.empty((len(mean), 0))
            members.append(
                Branch(f"{name}_{int(present)}", facts(name, present), mean, matrix)
            )
    bank = tuple(members)
    lag = evaluate(bank, {"lag": STOCK_LAG})["lag"]
    return Design(bank, evaluate(bank, CLAIMS), lag, channels, controlled, error)
