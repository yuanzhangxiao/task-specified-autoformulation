"""Represent fitted flows as scalar operations with explicit state and port indices.

The table is built from already checked CasADi expressions. It contains neither
program text nor executable objects. Prepared ports are held fixed per event.
"""

from __future__ import annotations

import casadi as ca
import numpy as np

from . import replay
from .system import System


def record(s: System) -> dict:
    """Preserve coefficient precision and the original internal state convention."""
    ports = len(s.u)
    fixed = s.left[ports:, s.reset]
    expected = np.repeat(fixed, s.sizes, axis=1)
    if not all(np.array_equal(a[ports:], expected) for a in (s.left, s.right)):
        raise ValueError("Changing preparation port")
    table = []
    nodes = {}
    symbols = [
        (kind, j, item)
        for kind, vector in (("state", s.x), ("port", s.signals))
        for j, item in enumerate(vector.elements())
    ]

    def visit(item):
        if item.is_constant():
            key = ("number", float(item))
        elif item.is_symbolic():
            (key,) = [(k, j) for k, j, sym in symbols if ca.is_equal(item, sym)]
        else:
            op = replay.OP_CODE.get(item.op())
            if not op:
                raise ValueError("Unsupported arithmetic")
            key = (op, *(visit(item.dep(i)) for i in range(item.n_dep())))
        if key not in nodes:
            nodes[key] = len(table)
            table.append(list(key))
        return nodes[key]

    rates = list(map(visit, s.rhs.elements()))
    y = s.x[: s.measured] if s.observation is None else s.observation
    outputs = list(map(visit, y.elements()))
    result = {
        "terms": table,
        "rates": rates,
        "outputs": outputs,
        "initial": s.start.tolist(),
        "prepared": fixed.tolist(),
        "substeps": s.fine,
    }
    # Check symbolic equality even for models outside the illustrated panel.
    rhs, obs = replay.bind(result, s.x, s.signals)
    if not (ca.is_equal(rhs, s.rhs, 256) and ca.is_equal(obs, y, 256)):
        raise ValueError("The arithmetic table changed a fitted equation")
    return result
