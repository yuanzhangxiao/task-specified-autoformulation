"""Audit exact exported boundary sources and growth, including saturating rates.

The solver uses sign-constrained gains and PSD coordinates. The auditor knows
neither the optimizer nor its parameterization. Omitted or unrecognized
conditions produce an unresolved proof, never a sample-based sign certificate.
"""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from math import isfinite

from scripts.feedback_paths.graph import Flow, Model
from scripts.guarded_completion import certificate as old
from scripts.robust_transfer import models

# All use strictly positive widths checked by the public field constructor.
BOUNDED = {"sat", "tanh", "sin", "hill", "inhibit"}
SAME_SIGN = {"sat", "tanh", "log"}


def _on_face(flow: Flow, target: str) -> tuple[str, tuple[str, ...]] | None:
    """Restrict a product to the zero face in actual state coordinates."""
    a = flow.factors
    if target in a[1:]:
        return None
    if a and a[0] == target:
        return ("level", a[1:]) if flow.shape == "inhibit" else None
    return flow.shape, a


def positive_product(shape: str, factors: tuple[str, ...], stocks: set[str]) -> bool:
    """Sufficient sign over the whole orthant, with no sign inferred on inputs."""
    if shape in ("hill", "inhibit"):
        factors = factors[1:]
    elif shape != "level" and shape not in SAME_SIGN:
        return False
    return all(k in stocks or n % 2 == 0 for k, n in Counter(factors).items())


def _quadratic(terms: list[tuple[int, tuple[str, ...], Fraction]]) -> dict:
    axes = sorted({old.ONE} | {x for _, f, _ in terms for x in f})
    q = [[Fraction() for _ in axes] for _ in axes]
    for _, fs, gain in terms:
        a, b = fs + (old.ONE,) * (2 - len(fs))
        i, j = axes.index(a), axes.index(b)
        q[i][j] += gain / 2
        q[j][i] += gain / 2
    ok, pivots = old.pivots(q)
    return {
        "indices": [i for i, _, _ in terms],
        "axes": axes,
        "matrix": [[str(v) for v in row] for row in q],
        "pivots": pivots,
        "psd": ok,
    }


def face(g: Model, theta, stocks: set[str], target: str) -> dict:
    """Check all signed incidences, including flows shared by two equations."""
    if target not in stocks or len(theta) < len(g.flows):
        raise ValueError("Inconsistent boundary")
    zero, direct, unknown, terms = [], [], [], []
    for i, flow in enumerate(g.flows):
        for effect in flow.effects:
            if effect[1:] != target:
                continue
            gain = Fraction.from_float(float(theta[i])) * (
                1 if effect[0] == "+" else -1
            )
            part = _on_face(flow, target)
            if not gain or part is None:
                zero.append(i)
                continue
            shape, factors = part
            if shape == "level" and len(factors) <= 2:
                terms.append((i, factors, gain))
            elif gain > 0 and positive_product(shape, factors, stocks):
                direct.append(i)
            else:
                unknown.append(i)
    form = _quadratic(terms)
    if not form["psd"]:
        # Leave squares and constants in the unrestricted form. A positive
        # cross-product or linear stock may be peeled off without cancellation.
        retained = []
        for i, fs, value in terms:
            if (
                value > 0
                and fs
                and set(fs) <= stocks
                and (len(fs) == 1 or fs[0] != fs[1])
            ):
                direct.append(i)
            else:
                retained.append((i, fs, value))
        form = _quadratic(retained)
    return {
        "verified": not unknown and form["psd"],
        "zero": zero,
        "nonnegative": sorted(direct),
        "unknown": unknown,
        "quadratic": form,
    }


def growth(g: Model, theta, stocks: set[str]) -> dict:
    """Linear radial growth on each reachable component of the orthant.

    Count factors unbounded in the component containing the *recipient*.
    Bounded shapes include sine, even though it has no fixed sign. A sink
    on a nonnegative state can be dropped from an upper energy bound only
    when its product is nonnegative throughout the orthant.
    """
    states = {e[1:] for f in g.flows for e in f.effects}
    reach = {k: {k} for k in states}
    for a, b in g.edges:
        if a in reach:
            reach[a].add(b)
    for k in sorted(states):
        for a in reach:
            if k in reach[a]:
                reach[a].update(reach[k])
    blocks = {a: sorted(k for k in reach[a] if a in reach[k]) for a in sorted(states)}
    unresolved, sinks = [], []
    for i, f in enumerate(g.flows):
        if not theta[i]:
            continue
        for e in f.effects:
            y = e[1:]
            raw = f.factors[int(f.shape in BOUNDED) :]
            if sum(x in blocks[y] for x in raw) <= 1:
                continue
            sink = (
                y in stocks
                and (theta[i] < 0) == (e[0] == "+")
                and positive_product(f.shape, f.factors, stocks)
            )
            (sinks if sink else unresolved).append([i, y])
    return {
        "blocks": blocks,
        "sinks": sinks,
        "unresolved": unresolved,
        "bounded_on_finite_horizons_in_domain": not unresolved,
    }


def inspect(t, point: dict | None) -> dict:
    """Verify the declared sign and global existence for this exact primary."""
    no = {"verified": False, "inward": False, "finite_horizons": False}
    if (
        not point
        or "readout" in point
        or not point.get("model")
        or point.get("addition") is not None
    ):
        return no | {"reason": "not_plain_flow"}
    b = t.brief
    domain = [b.task.domains[b.keys[k]] for k in b.y]
    if set(domain) - {"nonnegative", "signed", "unspecified"}:
        return no | {"reason": "unknown_or_strict_domain"}
    info = t.data.info
    if not all(
        isfinite(v) and v > 0 for v in [info["duration"], *info["scale"].values()]
    ):
        raise ValueError("Require unshifted positive units")
    g = models.restore(b, point["model"])
    required = old.states(t, g)
    if not required:
        return no | {"reason": "no_nonnegative_obligation"}
    f = models.build(b, point["model"], None)
    theta = models.allowed(t, f, point["result"]["theta"], False)
    starts = f.starts(theta)
    for k in required:
        if k in b.y:
            if not all(r["targets"][b.keys[k]][0] >= 0 for r in t.rows):
                return no | {"reason": "inadmissible_measurement"}
        elif not starts[f.states.index(k)] >= 0:
            return no | {"reason": "inadmissible_hidden_start"}
    faces = {k: face(g, theta, set(required), k) for k in required}
    inward = all(v["verified"] for v in faces.values())
    check = growth(g, theta, set(required))
    ok = inward and check["bounded_on_finite_horizons_in_domain"]
    return {
        "verified": ok,
        "finite_horizons": ok,
        "inward": inward,
        "reason": "certified" if ok else "growth_open" if inward else "boundary_open",
        "faces": faces,
        "growth": check,
    }
