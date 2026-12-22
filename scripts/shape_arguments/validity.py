"""Find explicit pole witnesses between adjacent evaluations within one event."""

from __future__ import annotations

import numpy as np

from scripts.open_expansion import design, domain, formula


def _nodes(tree: formula.Node):
    for arg in tree.args:
        yield from _nodes(arg)
    if tree.op in ("pow", "gamma", "gammaln", "digamma"):
        yield tree


def witness(layout: design.Design, term: dict) -> dict | None:
    """Reject a demonstrated pole. A clean sample is not proof of regularity."""
    divisor = domain.bracket(layout, term)
    if divisor:
        return {"kind": "denominator", **divisor}
    shape = formula.compile_form(term["family"])
    env = dict(zip(shape.parameters, term["theta"], strict=True))
    for name, k, s in zip(("X", "Y"), term["arguments"], term["scales"], strict=True):
        env[name] = layout.inputs[k] * s

    def paths(node):
        with np.errstate(all="ignore"):
            v = np.broadcast_to(node.read(env), env["X"].shape)
        return domain._intervals(layout, v)

    for node in _nodes(shape.tree):
        matrix = paths(node.args[0])
        a, b = matrix[:, :-1], matrix[:, 1:]
        if node.op == "pow":
            # A fixed negative exponent is singular at a zero of its base.
            if node.args[1].names().intersection({"X", "Y"}):
                continue
            exponent = float(node.args[1].read(env))
            if exponent >= 0:
                continue
            bad = (a == 0) | (b == 0) | (np.signbit(a) != np.signbit(b))
        else:
            # The segment contains at least one nonpositive integer.
            bad = np.ceil(np.minimum(a, b)) <= np.minimum(0, np.floor(np.maximum(a, b)))
        if bad.any():
            i, j = map(int, np.argwhere(bad)[0])
            return {
                "kind": node.op,
                "row": i,
                "left": float(a[i, j]),
                "right": float(b[i, j]),
            }
    return None
