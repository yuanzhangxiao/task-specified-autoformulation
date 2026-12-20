"""Check the realized numerical graph. These tests do not certify a mechanism."""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from scripts.graph_release.topology import Fact, Graph

from . import dynamics as dyn

ACTIVE = 1e-7  # scaled coefficient, used only as a numerical warning


def signature(g: dict, p: dict) -> Graph:
    """Build nominal reachability accounting for instantaneous substitutions.

    If the response uses the simulated rate of X, its inputs are direct
    arguments of the response too. Reachability does not imply a large effect.
    Internal names cannot be mistaken for public channel identifiers.
    """
    x, y = g["targets"]
    z, h = "$return", "$lag"
    first = [f"$f{i}" for i in range(g["depth"])]
    late = [f"$s{i}" for i in range(g["slow"])]
    states = frozenset([x, y, z, h, *first, *late])
    chain = [g["driver"]["driver"], *first, *late]
    edges = set(pairwise(chain))
    edges.update({(x, x), (y, y), (y, z), (h, y)})
    if p["opposition"] > ACTIVE:
        edges.add((z, x))
    if p["early"] > ACTIVE:
        edges.add((first[-1], x))
    if p["late"] > ACTIVE:
        if p.get("mid_fraction", 0.0) < 1 - ACTIVE:
            edges.add((late[-1], x))
        if p.get("mid_fraction", 0.0) > ACTIVE:
            edges.add((late[0], x))
        if p.get("diversion", 0.0) > ACTIVE:
            edges.update(
                {(h if g["adapt"] == "feedback" else late[-1], x), (first[-1], x)}
            )
    if g.get("adapt") == "feedback" and (
        abs(p["activation"]) > ACTIVE or p["diversion"] > ACTIVE
    ):
        edges.update((h, q) for q in [*first, late[0]])
    if g.get("speed") == "level" and abs(p["modulate"]) > ACTIVE:
        edges.update((x, q) for q in late)
    if g["loss"]:
        edges.add((g["loss"]["name"], x))
    for i, port in enumerate(g["ports"]):
        for j in port:
            if abs(p[f"drive{i}_{j}"]) > ACTIVE:
                edges.add((g["external"][i]["name"], g["targets"][j]))
    if p["level"] > ACTIVE or p.get("quadratic", 0.0) > ACTIVE:
        edges.add((x, h))
    if p["rise"] > ACTIVE or p.get("rise_by_level", 0.0) > ACTIVE:
        edges.update((s, y) for s, t in list(edges) if t == x)
    return Graph(states, frozenset(edges), frozenset([(x, x), (y, y)]))


def stability(g: dict, p: dict) -> float:
    """Spectral abscissa at the input-neutral fixed point.

    The transport block is triangular at rest. The forced dynamics need not be
    contractive. This diagnostic is local in both the state and the input.
    """
    a = p["return_rate"]
    b = g["orientation"] * p["opposition"]
    r = p["memory_rate"]
    h = p["lag_rate"]
    k = p["response_rate"]
    d = 0.5 * p["rise"]
    block = np.array(
        [
            [-a, 0, b, 0],
            [-k * d * a, -k, k * d * b, k],
            [0, r, -r, 0],
            [h * p["level"], 0, 0, -h],
        ]
    )
    return max(
        -p["fast_rate"], -p["slow_rate"], float(np.linalg.eigvals(block).real.max())
    )


def check(c: dict, model: dict) -> dict:
    g, p = model["graph"], model["coefficients"]
    dyn.vector(g, p)
    support = signature(g, p).support(frozenset(g["targets"]))
    missing = [cl for cl in c["clauses"] if not any(Fact(*f) in support for f in cl)]
    forbidden = [f for f in c["forbidden"] if Fact(*f) in support]
    # A constant command supplies no evidence for any of its gains. A missing
    # input stays explicit in the scientific report even on this fold.
    identifiable = [cl for cl in missing if any(f[0] not in c["unvaried"] for f in cl)]
    loss = c.get("removal")
    detached = bool(
        loss
        and (
            p["opposition"] <= ACTIVE
            or not g.get("loss")
            or loss["baseline"] != g["loss"]["name"]
            or g["targets"] != [loss["stock"], loss["driver"]]
        )
    )
    abscissa = stability(g, p)
    return {
        "missing": missing,
        "excluded": forbidden,
        "detached": detached,
        "unvaried": c["unvaried"],
        "abscissa": abscissa,
        "eligible": not (identifiable or forbidden or detached) and abscissa < 0.0,
        "scientific_assessment": "unresolved",
    }


def lagged_flux(g: dict, p: dict, z, b):
    """Return the physical additive sink in a stock balance with known baseline.

    z is the dimensionless return coordinate. Its absolute version is a lag
    of the second output, initialized at the fitted-set reference value.
    Include the same offset in the source. No new coefficient is fitted.
    """
    if not g["loss"]:
        raise ValueError("No supplied baseline")
    sx, sy = g["units"]
    factor = abs(sx / sy) * p["opposition"] / g["driver"]["duration"]
    offset = factor * g["center"][1]
    contribution = offset + factor * sy * np.asarray(z)
    return np.asarray(b) + contribution, g["loss"]["origin"] + offset
