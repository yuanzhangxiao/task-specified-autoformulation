"""Separate input responses by the order of measured and hidden visits.

Every response here is a change in an observed *level*. All hidden coordinates
are included together. There is no assignment to an individual latent variable.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np

from . import directions, linear, measure, variations, walks
from .system import System

# A walk starts at the input. Count a return only upon entering a hidden
# variable from a measured one. Each walk enters exactly one final class.
STAGES = ("bypass", "driven", "relay", "reentered", "return")
FIRST = {"bypass", "driven"}
HIDDEN = {"driven", "reentered"}
INCOMING = {
    "bypass": ("bypass",),
    "driven": ("driven",),
    "relay": ("relay", "driven"),
    "reentered": ("reentered", "bypass", "relay", "return"),
    "return": ("return", "reentered"),
}
PARTS = ("bypass", "relay", "return")
PICKS = {k: (k,) for k in PARTS} | {"full": PARTS, "internal": ("relay", "return")}


@dataclass(frozen=True)
class Lift:
    matrix: ca.SX
    drive: ca.SX
    destination: dict[str, tuple[int, ...]]


def lift(s: System) -> Lift:
    """Partition the first variation into disjoint classes of directed walks."""
    m = s.measured
    if not m:
        raise ValueError("An algebraic observation cannot re-enter as a dynamic state")
    dims = {k: s.z if k in HIDDEN else m for k in STAGES}
    starts = {}
    n = 0
    for k, d in dims.items():
        starts[k] = tuple(range(n, n + d))
        n += d
    j = variations.blocks(s)
    blocks = {
        (False, False): j.a[:, :m],
        (False, True): j.b,
        (True, False): j.c[:, :m],
        (True, True): j.d,
    }
    rows = []
    ports = []
    for t in STAGES:
        row = [
            blocks[t in HIDDEN, q in HIDDEN]
            if q in INCOMING[t]
            else ca.SX.zeros(dims[t], dims[q])
            for q in STAGES
        ]
        rows.append(ca.horzcat(*row))
        ports.append(
            (j.c if t in HIDDEN else j.a)[:, m:]
            if t in FIRST
            else ca.SX.zeros(dims[t], len(s.u))
        )
    return Lift(ca.vertcat(*rows), ca.vertcat(*ports), starts)


def integrate(s: System, model: Lift, steps: int):
    """Run the full reference and all path classes on the same RK stages."""
    tangent = ca.SX.sym("partials", model.matrix.size1(), len(s.u))
    rhs = ca.vertcat(s.rhs, ca.vec(model.matrix @ tangent + model.drive))
    joint = ca.vertcat(s.x, ca.vec(tangent))
    values = variations.simulate(s, joint, rhs, steps)[s.x.numel() :]
    a = variations.tensor(
        np.hstack((values, np.zeros((values.shape[0], len(s.sizes))))), tangent
    )
    return {
        k: sum(a[list(model.destination[q])] for q in names)
        for k, names in PICKS.items()
    }


def _walks(s: System, bound: directions.Bounds, driver: str):
    """Bound every class without enumerating paths or dropping feedback cycles."""
    keys = [(k, v) for k in STAGES for v in (bound.hidden if k in HIDDEN else s.y)]

    def edge(t, q):
        return bound.slopes.get((t, q), walks.EMPTY)

    d = [
        [edge(t, q) if first in INCOMING[last] else walks.EMPTY for first, q in keys]
        for last, t in keys
    ]
    b = [edge(t, driver) if k in FIRST else walks.EMPTY for k, t in keys]
    return {
        (y, p): walks.propagate(
            d, b, [walks.POS if t == y and k in names else walks.EMPTY for k, t in keys]
        )["complete"]
        for y in s.y
        for p, names in PICKS.items()
    }


def step(matrix, drive, output, immediate=0):
    """One extra constant coordinate converts a step to an initial response."""
    n = len(matrix)
    augmented = [[*r, b] for r, b in zip(matrix, drive, strict=True)]
    augmented.append([0] * (n + 1))
    return linear.analyze(augmented, [0] * n + [1], [*output, immediate])


def certify(s: System, model: Lift, bound: directions.Bounds | None):
    """Assess each class, including constant-coefficient cancellations when possible."""
    w = ca.vertcat(s.x, s.signals)
    n = model.matrix.size1()
    fixed = directions._constant(model.matrix, w) if n <= linear.MAX_ORDER else None
    out = {}
    for i, u in enumerate(s.u):
        graph = _walks(s, bound, u) if bound else {}
        drive = directions._constant(model.drive[:, i], w)
        for j, y in enumerate(s.y):
            out[u, y] = {}
            for part, names in PICKS.items():
                row = {"bound": graph.get((y, part))}
                if fixed is not None and drive is not None:
                    picks = {model.destination[name][j] for name in names}
                    c = [int(k in picks) for k in range(n)]
                    answer = linear.analyze(fixed.tolist(), drive.ravel().tolist(), c)
                    row["kernel"] = {
                        k: answer[k] for k in ("initial", "global", "order", "proof")
                    }
                    if n < linear.MAX_ORDER:
                        ans = step(fixed.tolist(), drive.ravel().tolist(), c)
                        row["step"] = {
                            k: ans[k] for k in ("initial", "global", "order", "proof")
                        }
                out[u, y][part] = row
    return out


def discrepancies(observed, reference):
    """Reject every nonfinite signal or error before aggregating across outputs."""
    if any(not np.isfinite(v).all() for v in (*observed.values(), *reference.values())):
        raise ArithmeticError("Nonfinite response")
    with np.errstate(over="raise", invalid="raise"):
        errors = {
            k: float(measure.changes(observed[k], v).max())
            for k, v in reference.items()
        }
    if not all(np.isfinite(v) for v in errors.values()):
        raise ArithmeticError("Nonfinite response discrepancy")
    return errors


def consistency(high, reference):
    """Compare the reconstructed levels with the original unpartitioned solution."""
    expected = {
        "full": reference.free,
        "internal": reference.contrast,
        "bypass": reference.frozen,
    }
    return max(discrepancies(high, expected).values())


def split(s: System, bound, steps, *, keep=False):
    """Check additivity against the original unpartitioned sensitivities."""
    if not s.measured:
        return {"status": "algebraic"}
    model = lift(s)
    certificates = certify(s, model, bound)
    low = integrate(s, model, steps // 2)
    high = integrate(s, model, steps)
    original = variations.integrate(s, steps)
    error = consistency(high, original)
    if error > measure.MESH:
        return {"status": "unresolved", "reason": "nonadditive"}
    rows = []
    for i, u in enumerate(s.u):
        for j, y in enumerate(s.y):
            stats = {}
            for key in PICKS:
                stat = measure.summary(low[key][j, i], high[key][j, i], s.sizes)
                cert = certificates[u, y][key]
                measure._match(cert["bound"], stat)
                if "kernel" in cert:
                    measure._match(cert["kernel"]["global"], stat)
                if "step" in cert:
                    measure._match(cert["step"]["global"], stat)
                stats[key] = stat
            row = {
                "source": u,
                "target": y,
                "stats": stats,
                "certificates": certificates[u, y],
            }
            if keep:
                # Preparation sensitivities are exactly zero and inserted on display.
                row["series"] = {
                    k: high[k][j, i, : s.sizes.sum()].tolist() for k in PARTS
                }
            rows.append(row)
    return {"status": "computed", "max_sum_error": error, "rows": rows}
