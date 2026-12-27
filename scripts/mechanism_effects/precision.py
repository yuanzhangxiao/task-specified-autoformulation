"""Independent high-precision tangent integration for cancellation diagnostics.

The nominal nonlinear trajectory and its Jacobians are still evaluated in
binary64. Only the linear sensitivity equations need additional precision.
"""

from __future__ import annotations

from decimal import Decimal, localcontext

import casadi as ca
import numpy as np

from . import routes
from .system import System

DIGITS = 72


def _schedule(matrix):
    """Evaluate identical Jacobian entries once. Preserve structural zeros."""
    entries = []
    terms = []
    for i in range(matrix.size1()):
        row = []
        for j in range(matrix.size2()):
            value = matrix[i, j]
            if value.is_zero():
                continue
            k = next(
                (a for a, x in enumerate(entries) if ca.is_equal(x, value)),
                len(entries),
            )
            if k == len(entries):
                entries.append(value)
            row.append((k, j))
        terms.append(tuple(row))
    return ca.vertcat(*entries), terms


def _stages(s, entries, steps):
    """Collect Jacobians at each RK stage of the reference system in time order."""
    x = s.x
    left = s.signals
    right = ca.SX.sym("next_port", left.numel())
    init = ca.SX.sym("initial", x.numel())
    reset = ca.SX.sym("reset")
    dt = ca.SX.sym("dt")
    h = dt / steps
    a = ca.if_else(reset, init, x)
    f = ca.Function("coeff", [x, left], [s.rhs, entries])
    values = []
    for i in range(steps):
        start = left + (right - left) * (i / steps)
        mid = left + (right - left) * ((i + 0.5) / steps)
        end = left + (right - left) * ((i + 1) / steps)
        k, first = f(a, start)
        p, q = f(a + h * 0.5 * k, mid)
        r, u = f(a + h * 0.5 * p, mid)
        v, w = f(a + h * r, end)
        values.extend((first, q, u, w))
        a = a + h / 6 * (k + 2 * p + 2 * r + v)
    n = len(s.delta)
    fn = ca.Function(
        "grid", [x, init, reset, dt, left, right], [a, ca.horzcat(*values)]
    ).mapaccum(n)
    starts = np.zeros((x.numel(), n))
    flags = np.zeros((1, n))
    starts[:, s.reset] = s.start
    flags[:, s.reset] = 1
    _, stages = fn(
        np.zeros(x.numel()), starts, flags, s.delta[None, :], s.left, s.right
    )
    arr = np.asarray(stages).T
    if not np.isfinite(arr).all():
        raise ArithmeticError("Nonfinite Jacobian")
    return (row.tolist() for row in arr)


def _rates(values, rows, x):
    coeff = list(map(Decimal, values))
    return [sum((coeff[k] * x[j] for k, j in row), Decimal(0)) for row in rows]


def _add(x, v, h):
    return [a + h * b for a, b in zip(x, v, strict=True)]


def _advance(stages, terms, x, h):
    half = h / 2
    a = _rates(next(stages), terms, x)
    b = _rates(next(stages), terms, _add(x, a, half))
    c = _rates(next(stages), terms, _add(x, b, half))
    d = _rates(next(stages), terms, _add(x, c, h))
    total = (r + 2 * (s + t) + u for r, s, t, u in zip(a, b, c, d, strict=True))
    return _add(x, total, h / 6)


def integrate(s: System, steps: int):
    """Recombine the three responses before rounding any one of them to binary64."""
    if type(steps) is not int or steps < 1:
        raise ValueError("Expected a positive number of sensitivity steps")
    model = routes.lift(s)
    n = model.matrix.size1()
    count = len(s.u)
    entries, terms = _schedule(ca.horzcat(model.matrix, model.drive))
    terms.extend([()] * count)
    sizes = len(s.delta) + len(s.sizes)
    outputs = {k: np.zeros((len(s.y), count, sizes)) for k in routes.PICKS}
    if not entries.numel():
        return outputs
    ids = set(s.reset)
    indices = {
        k: tuple(zip(*(model.destination[q] for q in v), strict=True))
        for k, v in routes.PICKS.items()
    }
    with localcontext() as context:
        context.prec = DIGITS
        for i in range(count):
            stages = _stages(s, entries, steps)
            for j, dt in enumerate(s.delta):
                if j in ids:
                    x = [Decimal(0)] * (n + count)
                    x[n + i] = Decimal(1)
                h = Decimal(float(dt / steps))
                for _ in range(steps):
                    x = _advance(stages, terms, x, h)
                for name, groups in indices.items():
                    for k, group in enumerate(groups):
                        outputs[name][k, i, j] = float(sum(x[v] for v in group))
            if next(stages, None) is not None:
                raise ValueError("Unused integration stage")
    if any(not np.isfinite(a).all() for a in outputs.values()):
        raise ArithmeticError("Nonfinite high-precision response")
    return outputs
