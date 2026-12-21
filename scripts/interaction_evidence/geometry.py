"""Diagnose low-dimensional structure using local, training-only ODE responses."""

from __future__ import annotations

import json
from itertools import product
from math import comb, gcd

import numpy as np

from scripts.curve_families import grammar, search

from . import evidence, messages

ARMS = ("plain", "guided")
ANGLES = 36
INSTRUCTION = """Consider whether the missing rate depends on a combination
of arguments inside a nonlinear function. Consider also what happens if you
change the sign of one or both arguments. Propose diverse analytic shapes.
If dependency_clues are available, use them for at least one proposal.
Each score is a fraction of remaining error removed when each training event
is omitted in turn from a local polynomial fit. Higher is better. Scores at
or below zero are weak. The estimates are fallible and correlated.
The listed pair corresponds to X,Y before multiplying by the scale. The
direction [a,b] tests a curve of a*X+b*Y. Its samples give [position,
relative effect]. If this explains the joint effect well, consider a simple
nonlinearity of that combination, approximating weights by small integers.
An even shape is unchanged by the indicated sign reversal. An odd shape
flips sign. Use no decimals or extra symbols in your formula. The two
other suggestions may explore different explanations."""


def _quality(r: np.ndarray, x: np.ndarray, sizes: tuple[int, ...]) -> tuple:
    """Fraction recovered across omitted rows, with the parent held fixed."""
    gram, cross = x.T @ x, x.T @ r
    loss = 0.0
    start = 0
    for size in sizes:
        stop = start + size
        local, truth = x[start:stop], r[start:stop]
        weight = evidence._ridge(gram - local.T @ local, cross - local.T @ truth)
        delta = truth - local @ weight
        loss += float(delta @ delta)
        start = stop
    return round(1 - loss / float(r @ r), 5), evidence._ridge(gram, cross)


def direction(x: np.ndarray, powers: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Construct the local responses to (aX+bY)^d by the binomial theorem."""
    a, b = axis
    w = np.zeros((len(powers), evidence.DEGREE))
    for i, (u, v) in enumerate(powers):
        w[i, u + v - 1] = comb(u + v, u) * a**u * b**v
    return x @ w


def describe(panel: evidence.Panel) -> dict:
    """Compare additive effects, a single direction and reflection restrictions."""
    if len(panel.sizes) < 2:
        return {"status": "requires several events"}
    summary = evidence.describe(panel)
    pair = summary.get("profiles", {}).get("two")
    if pair is None:
        return {"status": "no estimable two-argument dependence"}
    i, j = [panel.names.index(k) for k in pair["arguments"]]
    r, z = evidence.projection(panel)
    ids = [
        n for n, t in enumerate(evidence.powers(len(panel.names))) if set(t) <= {i, j}
    ]
    powers = np.array(
        [
            (t.count(i), t.count(j))
            for t in evidence.powers(len(panel.names))
            if set(t) <= {i, j}
        ]
    )
    x = z[:, ids]
    levels = panel.levels[:, [i, j]]
    if np.linalg.matrix_rank(levels - levels.mean(0), tol=1e-8) < 2:
        return {"status": "the two arguments do not vary independently"}
    columns = (x[:, np.min(powers, axis=1) == 0], x)
    additive, joint = [_quality(r, m, panel.sizes)[0] for m in columns]
    if max(additive, joint) <= 0:
        return {"status": "no stable improvement over zero in the local test"}
    tests = {}
    for key, p in zip(("X", "Y", "both"), (*powers.T, powers.sum(1)), strict=True):
        tests[key] = {
            name: _quality(r, x[:, p % 2 == parity], panel.sizes)[0]
            for parity, name in enumerate(("even", "odd"))
        }
    curves = []
    for angle in np.arange(ANGLES) * np.pi / ANGLES:
        axis = np.array([np.cos(angle), np.sin(angle)])
        axis /= np.sum(np.abs(axis))
        d = direction(x, powers, axis)
        score, beta = _quality(r, d, panel.sizes)
        curves.append((score, axis, beta))
    score, axis, beta = max(curves, key=lambda v: v[0])
    axis /= np.max(np.abs(axis))
    if axis[0] < -1e-10:
        axis = -axis
        beta = beta * (-1.0) ** np.arange(1, len(beta) + 1)
    grid = np.unique(np.quantile(levels @ axis, np.linspace(0, 1, 9)))
    vals = np.polynomial.polynomial.polyval(grid / np.abs(axis).sum(), np.r_[0, beta])
    vals /= max(1e-15, np.max(np.abs(vals)))
    return {
        "status": "estimated",
        "pair": pair["arguments"],
        "separate_curves": additive,
        "joint": joint,
        "one_direction": score,
        "direction": np.round(axis, 4).tolist(),
        "samples": np.round(np.column_stack([grid, vals]), 3).tolist(),
        "reversal": tests,
    }


def fixed(clue: dict) -> list[str]:
    """Replace the argument of each fixed shape by a short integer projection."""
    if clue.get("status") != "estimated" or clue["one_direction"] <= 0:
        return list(search.CURVES)
    direction = np.asarray(clue["direction"])
    # A direction has no intrinsic scale. Use the primitive integer vector.
    angles = [a for a in product(range(4), range(-3, 4)) if gcd(*a) == 1]
    a, b = max(angles, key=lambda v: abs(direction @ v) / np.linalg.norm(v))

    def factor(src, coeff):
        return src if abs(coeff) == 1 else f"{abs(coeff)}*{src}"

    if not a or not b:
        return list(search.CURVES)
    src = factor("X", a) + ("+" if b > 0 else "-") + factor("Y", b)
    return [f.replace("X", "(" + src + ")") for f in search.CURVES]


def packet(parent: dict, clue: dict, arm: str) -> dict:
    """Use the same instruction for both arms and toggle only the evidence."""
    if arm not in ARMS:
        raise ValueError("Unknown study arm")
    result = messages.extend(parent, {}, "catalog")
    system, body = result["messages"]
    data = json.loads(body["content"])
    known = data.get("available_arguments", data.get("available_sources", []))
    if not set(clue.get("pair", [])) <= set(known) or "dependency_clues" in data:
        raise ValueError("Unrecognized pair or evidence")
    system["content"] = system["content"] + "\n" + INSTRUCTION
    if arm == "guided":
        data["dependency_clues"] = clue
        body["content"] = json.dumps(data, sort_keys=True, allow_nan=False)
    assert result["schema"] == grammar.SCHEMA
    return result
