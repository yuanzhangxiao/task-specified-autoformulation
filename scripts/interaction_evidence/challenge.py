"""Independent simulated evaluation panel, separate from the message builder."""

from __future__ import annotations

from functools import lru_cache
from math import sqrt

import numpy as np

from scripts.curve_families import arity, grammar, parents, positive, search, subsets

from . import transfer

DRAW = 20261221
TRAIN = 35023
FRESH = 35024
COUNT = 12
TRANSFORMS = ("{}", "({})**2", "sin({})", "tanh({})", "sigmoid({})", "exp(-({})**2)")


def _item(shape: str) -> dict:
    return {"arguments": ["u", "v"], "family": shape, "scale": 3}


@lru_cache(maxsize=1)
def draw() -> tuple[str, ...]:
    """Reject only invalid, degenerate, noninteracting or duplicate expressions."""
    rng = np.random.default_rng(DRAW)
    names = ["u", "v"]
    slots = {k: {"text": k} for k in names}
    ref = list(search.menu(slots, search.families("wide", 0)).values())
    initial = tuple(transfer.formula(i) for i in range(transfer.N))
    ref.extend(search.menu(slots, initial).values())
    prior = arity._probes(names, ref)
    norms = np.linalg.norm(prior, axis=1)
    prior = prior[norms > 1e-12] / norms[norms > 1e-12, None]
    chosen = []
    for _ in range(1000):
        left, right, outer = rng.choice(TRANSFORMS, size=3)
        op = rng.choice(("+", "-", "*"))
        expr = outer.format(left.format("X") + op + right.format("Y"))
        try:
            bound = grammar.bind(grammar.compile_shape(expr), 3, "u", "v")
            a = arity._probes(names, [_item(expr)])[0]
        except ValueError:
            continue
        norm = float(np.linalg.norm(a))
        # Every binding is centered. An interaction has a nonzero
        # H(x,y)-H(x,0)-H(0,y)+H(0,0) somewhere on the probe grid.
        points = np.linspace(-1, 1, 13)
        probe = np.array(np.meshgrid(points, points)).reshape(2, -1)
        rate = subsets._rates(tuple(names), (bound,))
        table = np.asarray(rate(probe))[-1].reshape(len(points), -1)
        middle = len(points) // 2
        mixed = (
            table - table[middle, :] - table[:, middle, None] + table[middle, middle]
        )
        if norm < 1e-12 or np.linalg.norm(mixed) <= 1e-9 * norm:
            continue
        if np.any(np.abs(prior @ (a / norm)) > 1 - 1e-10):
            continue
        chosen.append(str(expr))
        previous = arity._probes(names, list(search.menu(slots, (expr,)).values()))
        norms = np.linalg.norm(previous, axis=1)
        prior = np.vstack([prior, previous[norms > 1e-12] / norms[norms > 1e-12, None]])
        if len(chosen) == COUNT:
            return tuple(chosen)
    raise RuntimeError("Unable to draw a diverse evaluation panel")


def simulate(index: int, seed: int, n: int):
    """Generate the extra rate with a finer independent numerical resolution."""
    if not 0 <= index < COUNT:
        raise ValueError("Outside simulated panel")
    rows, a = positive.simulate("linear", seed, n)
    term = grammar.bind(grammar.compile_shape(draw()[index]), 3, "tanh(u)", "tanh(v)")
    x, _ = subsets.design(rows, "y", ("u", "v"), (term,), positive.RATE, 1, parts=32)
    effect = x[:, -1].reshape(n, -1)
    for row, v in zip(rows, effect, strict=True):
        y = np.array(row["targets"]["y"])
        y[1:] += 0.7 * v * sqrt(n * len(v))
        row["targets"]["y"] = y.tolist()
    return rows, a


def training(index: int) -> dict:
    """Expose only anonymized forced trajectories to the usual affine fit."""
    rows, a = simulate(index, TRAIN, 10)
    case = positive.make("linear")["case"]
    case["rows"] = rows
    y = np.concatenate([r["targets"]["y"] for r in rows])
    coef = np.linalg.lstsq(a, y, rcond=None)[0]
    case["spec"]["formula"]["parameters"] = dict(zip("abc", coef.tolist(), strict=True))
    slots, patterns, meta = parents.samples(case)
    slots.pop(case["target"])
    patterns["source_bins"].pop(case["target"])
    case["drivers"] = list(case["contract"]["external_inputs"])
    meta["source_count"] = len(slots)
    return {
        "case": case,
        "slots": slots,
        "patterns": patterns,
        "scale": float(np.std(y)),
        **meta,
    }
