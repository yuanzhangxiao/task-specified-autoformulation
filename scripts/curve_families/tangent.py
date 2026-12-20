"""Exact marginal effect of an additive term at zero gain on an RK4 rollout.

The output can act on itself. Its upstream variables never depend on it.
That graph condition reduces all new tangent equations to one shared scalar
recurrence, even if the parent contains several nonlinear latent states.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autoformalism.expressions.parser import RestrictedParser
from autoformalism.fitting.casadi_initializer import _translate


def eligible(spec: dict, y: str) -> bool:
    """Require a terminal measured differential state in an explicit ODE."""
    graph = spec["graph"]
    return (
        set(graph["variable_types"].values()) == {"differential"}
        and y in graph["initializers"]
        and graph["initializers"][y] == {"mode": "observed_initial", "channel": y}
        and y in graph["sources"][y]
        and not any(y in src for k, src in graph["sources"].items() if k != y)
    )


def gains(e) -> list[str]:
    """Free output coefficients linear in the local field and absent elsewhere."""
    import casadi as ca

    (y,) = e.names
    if not eligible(e.spec, y):
        raise ValueError("Need a terminal differential output")
    parser = RestrictedParser()
    f = e.formula
    elsewhere = set()
    for expr in [
        *f["initializers"].values(),
        *[v for k, v in f["equations"].items() if k != y],
    ]:
        elsewhere.update(parser.parse(expr, location="fixed").symbols)
    p = ca.SX.sym("p", len(e.keys))
    symbols = dict(zip(e.keys, ca.vertsplit(p), strict=True))
    symbols.update({k: ca.SX.sym(k) for k in e.graph["sources"][y]})
    dy = _translate(ca, parser.parse(f["equations"][y], location=y), symbols)
    gradient = ca.jacobian(dy, p)
    return [
        k
        for i, k in enumerate(e.keys)
        if e.free[i]
        and k not in elsewhere
        and not gradient[i].is_zero()
        and not ca.depends_on(gradient[i], p)
    ]


def _step(e, drivers: list[str]):
    """Insert four notional additive rates at the four RK stages, then differentiate."""
    import casadi as ca

    (y,) = e.names
    if not eligible(e.spec, y):
        raise ValueError("Upstream feedback requires full coupled sensitivities")
    model = e.model
    j = model.states.index(y)
    x = ca.SX.sym("x", len(model.states))
    u = ca.SX.sym("u", len(model.forcings))
    v = ca.SX.sym("v", len(model.forcings))
    h = ca.SX.sym("h")
    offset = ca.SX.sym("eta", 4)
    parser = RestrictedParser()
    formulas = [
        parser.parse(e.formula["equations"][k], location=k) for k in model.states
    ]
    slots = []

    def stage(z, w, i):
        env = dict(zip(model.states, ca.vertsplit(z), strict=True))
        env.update(zip(model.forcings, ca.vertsplit(w), strict=True))
        slots.append(ca.vertcat(*(env[k] for k in drivers)))
        env.update(e.formula["parameters"])
        rates = ca.vertcat(*[_translate(ca, f, env) for f in formulas])
        rates[j] += offset[i]
        return rates

    a = stage(x, u, 0)
    b = stage(x + h * a / 2, (u + v) / 2, 1)
    c = stage(x + h * b / 2, (u + v) / 2, 2)
    d = stage(x + h * c, v, 3)
    end = x + h * (a + 2 * b + 2 * c + d) / 6
    A = ca.jacobian(end[j], x)[j]
    B = ca.jacobian(end[j], offset).T
    return ca.Function(
        "local_step", [x, u, v, h, offset], [end, A, B, ca.vertcat(*slots)]
    )


@dataclass
class Grid:
    """All stages and chain multipliers in chronological order, one row per step."""

    drivers: list[str]
    levels: np.ndarray
    a: np.ndarray
    b: np.ndarray
    sizes: list[int]
    parts: int

    def columns(self, formulas: list[str]) -> np.ndarray:
        """Evaluate the output sensitivities for every term, restarting each event."""
        import casadi as ca

        if not formulas:
            raise ValueError("No candidate terms")
        x = ca.SX.sym("s", len(self.drivers))
        symbols = dict(zip(self.drivers, ca.vertsplit(x), strict=True))
        parser = RestrictedParser()
        effects = ca.vertcat(
            *[
                _translate(ca, parser.parse(f, location="addition"), symbols)
                for f in formulas
            ]
        )
        compute = ca.Function("effects", [x], [ca.cse(effects)])
        values = np.asarray(compute.map(len(self.a) * 4)(self.levels.T))
        forcing = np.einsum("ntp,tp->tn", values.reshape(len(formulas), -1, 4), self.b)
        # Integrate whole events together when their lengths agree.
        result = np.empty_like(forcing)
        starts = np.cumsum([0, *self.sizes[:-1]])
        for size in sorted(set(self.sizes)):
            first = starts[np.array(self.sizes) == size]
            acc = np.zeros((len(first), len(formulas)))
            for i in range(size):
                pos = first + i
                acc = self.a[pos, None] * acc + forcing[pos]
                result[pos] = acc
        if not np.isfinite(result).all():
            raise ArithmeticError("Nonfinite tangent")
        return result[self.parts - 1 :: self.parts]


def stages(e, drivers: list[str]) -> Grid:
    """Bind stage coordinates to the verified parent. No future output is a driver."""
    step = _step(e, drivers)
    records = e.model.run(e.records, e.vector(e.formula["parameters"]))
    xx = np.hstack([x[:, :-1] for _, x in records])
    data = [r[1] for r in e.records]
    u = np.hstack([w[:, :-1] for _, w, _ in data])
    v = np.hstack([w[:, 1:] for _, w, _ in data])
    parts = e.substeps
    h = np.hstack([dt for _, _, dt in data]) / parts
    apply = step.map(xx.shape[1])
    A, B, Z = [], [], []
    for i in range(parts):
        xx, a, b, z = apply(
            xx, u + (v - u) * (i / parts), u + (v - u) * ((i + 1) / parts), h, 0
        )
        A.append(np.asarray(a).ravel())
        B.append(np.asarray(b).T)
        Z.append(np.asarray(z).T)
    actual = np.hstack([x[:, 1:] for _, x in records])
    if not np.allclose(xx, actual, rtol=5e-10, atol=5e-10):
        raise ValueError("Expansion does not reproduce parent integration")
    return Grid(
        drivers,
        np.stack(Z, axis=1).reshape(-1, len(drivers)),
        np.stack(A, axis=1).ravel(),
        np.stack(B, axis=1).reshape(-1, 4),
        [parts * (len(r.time) - 1) for r in e.rows],
        parts,
    )


def project(
    residual: np.ndarray, existing: np.ndarray, extra: np.ndarray
) -> np.ndarray:
    """Least-squares reduction beyond refitting the old gains in the tangent model."""

    def orthonormal(a):
        scale = np.linalg.norm(a, axis=0)
        x = a[:, scale > 0] / scale[scale > 0]
        u, d, _ = np.linalg.svd(x, full_matrices=False)
        return u[:, d > 1e-10]

    q = orthonormal(existing)
    v = extra - q @ (q.T @ extra)
    norm = np.linalg.norm(v, axis=0)
    valid = norm > 1e-9 * np.linalg.norm(extra, axis=0)
    slope = np.divide(residual @ v, norm, out=np.zeros_like(norm), where=valid)
    return slope**2
