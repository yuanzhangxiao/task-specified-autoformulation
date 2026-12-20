"""Physical-time equations of the compact and protected pulse responses.

Only fixed, trusted rate functions operate on symbolic variables. No fitting
records, candidate text or symbolic strings are executed to draw the graph.
"""

from __future__ import annotations

from math import e, isfinite

import numpy as np

from scripts.closed_response import dynamics
from scripts.shape_response import affine, cascade, waves


def _render(ca, value) -> str:
    """Use full precision constants, without the abbreviated symbolic printer."""
    if value.is_symbolic():
        return value.name()
    if value.is_constant():
        x = float(value)
        if not isfinite(x):
            raise ValueError("Nonfinite coefficient in pulse equation")
        return repr(x)
    children = [_render(ca, value.dep(i)) for i in range(value.n_dep())]
    return ca.print_operator(value, children)


def _transit(g: dict) -> list[str]:
    if not all(type(g[k]) is int and 1 <= g[k] <= 64 for k in ("depth", "slow")):
        raise ValueError("Invalid pulse chain dimensions")
    return [
        *(f"@fast{i}" for i in range(g["depth"])),
        *(f"@slow{i}" for i in range(g["slow"])),
        "@lag",
    ]


class _System:
    """Trace direct dependencies of the physical states and readout."""

    def __init__(self, layout, d):
        import casadi as ca

        self.ca = ca
        names = [name for block in layout.values() for name in block]
        if len(set(names)) != len(names) or any(
            not isinstance(n, str) or not n or n.startswith("@") for n in names
        ):
            raise ValueError("Ambiguous channel or reserved name")
        if d["driver"] not in layout["inputs"] or d["sign"] not in (-1, 1):
            raise ValueError("Invalid pulse binding")
        self.duration = d["duration"]
        if not (
            isfinite(self.duration)
            and self.duration > 0
            and isfinite(d["area"])
            and d["area"] > 0
            and isfinite(d["zero"])
        ):
            raise ValueError("Invalid pulse units")
        self.var = {n: ca.SX.sym(n) for n in names}
        self.targets = layout["initial"]
        self.driver = d["driver"]
        self.neutral = d["zero"]
        self.u = (
            d["sign"]
            * (self.var[self.driver] - self.neutral)
            * self.duration
            / d["area"]
        )
        self.rhs = {}
        self.readout = {}
        self.initial = {}
        self.parameters = {
            "driver": {k: d[k] for k in ("driver", "duration", "area", "zero", "sign")}
        }
        self.notes = [
            "The driver must start at its neutral value and remain on its "
            "declared side. Time is physical. sq and pow denote powers.",
            "Direct edges can include arbitrarily small gains. Structural "
            "reachability does not establish a nonzero net response.",
        ]

    def states(self, names: list[str]) -> list:
        for name in names:
            if name not in self.targets:
                self.var[name] = self.ca.SX.sym(name)
                self.initial[name] = 0.0
            else:
                self.initial[name] = "measured_start"
        return [self.var[k] for k in names]

    def describe(self) -> dict:
        ca = self.ca
        if set(self.initial) != set(self.rhs):
            raise ValueError("Inconsistent pulse initialization")
        # A closed set of zero-start states with zero drift at zero stays
        # identically zero. Remove its apparent outgoing edges even in cycles.
        zero = [k for k, v in self.initial.items() if v == 0]
        rates = ca.vertcat(*self.rhs.values())
        while zero:
            names = ca.vertcat(*(self.var[k] for k in zero))
            reduced = ca.substitute(rates, names, ca.SX.zeros(len(zero)))
            keep = [
                k
                for i, k in enumerate(self.rhs)
                if k in zero and ca.simplify(reduced[i]).is_zero()
            ]
            if set(keep) == set(zero):
                rates = reduced
                break
            zero = keep

        dependencies = {}

        def display(k, expr):
            simplified = ca.simplify(ca.SX(expr))
            dependencies[k] = sorted(v.name() for v in ca.symvar(simplified))
            return _render(ca, simplified)

        eq = {k: display(k, rates[i]) for i, k in enumerate(self.rhs)}
        out = {}
        for k, expr in self.readout.items():
            if zero:
                expr = ca.substitute(expr, names, ca.SX.zeros(len(zero)))
            out[k] = display(k, expr)
        return {
            "equations": {"derivatives": eq, "algebraic": out},
            "parameters": self.parameters,
            "initials": self.initial,
            "dependencies": dependencies,
            "graph_scope": "conservative",
            "limitations": self.notes,
        }


def _compact(model: dict) -> _System:
    g, p = model["graph"], model["coefficients"]
    sys = _System(g["layout"], g["driver"])
    if sorted(g["targets"]) != sorted(sys.targets) or len(g["targets"]) != 2:
        raise ValueError("Expected two measured pulse targets")
    keys = [*g["targets"], "@return", *_transit(g)]
    coords = sys.states(keys)
    scale = [*g["units"], *([1.0] * (len(keys) - 2))]
    for j in range(2):
        coords[j] = (coords[j] - g["center"][j]) / scale[j]
    loss = g.get("loss")
    aux = (sys.var[loss["name"]] - loss["origin"]) * loss["weight"] if loss else 0.0
    external = [(sys.var[c["name"]] - c["origin"]) / c["scale"] for c in g["external"]]
    if len(external) != len(g["ports"]):
        raise ValueError("Inconsistent drive channels")
    rates = dynamics._rates(
        g,
        coords,
        [sys.u, aux, *external],
        dynamics.vector(g, p).tolist(),
        sys.ca.sqrt,
        sys.ca.tanh,
    )
    sys.rhs = {
        k: a * rate / sys.duration
        for k, a, rate in zip(keys, scale, rates, strict=True)
    }
    sys.parameters["coefficients"] = dict(p)
    sys.parameters["center"] = dict(zip(g["targets"], g["center"], strict=True))
    sys.parameters["units"] = dict(zip(g["targets"], g["units"], strict=True))
    return sys


def _neutral(sys: _System, m: dict) -> dict:
    """The input neutralization affects the forcing, never a different input."""
    if m.get("muted_only") and (m["muted_only"] != sys.driver or sys.neutral != 0):
        raise ValueError("Neutral graph requires its original zero driver")
    names = [f"@neutral{i}" for i in range(len(m["states"]))]
    states = sys.states(names)
    source = [sys.neutral if k == sys.driver else sys.var[k] for k in m["signals"]]
    for n, k, a, b, c in zip(names, m["states"], m["A"], m["B"], m["c"], strict=True):
        sys.rhs[n] = c + sum(z * v for z, v in zip(a + b, states + source, strict=True))
        rule = m["initializers"][k]
        text = m["rules"].get(k)
        sys.initial[n] = {"state": k, "rule": rule, "expression": text}
        if k in m.get("isolated", []) or text in ("0", "0.0"):
            sys.initial[n] = 0.0
    sys.parameters["initializers"] = dict(m["params"])
    sys.parameters["neutral_states"] = dict(zip(names, m["states"], strict=True))
    return dict(zip(m["states"], states, strict=True))


def _coupled(sys: _System, fit: dict) -> dict:
    g, p = fit["graph"], fit["coefficients"]
    if len(sys.targets) != 2 or set(sys.targets) != set(g["names"][:2]):
        raise ValueError("Pulse coordinates differ from observed outputs")
    keys = [f"@increment{i}" for i in range(len(g["names"]))] + _transit(g)
    coords = sys.states(keys)
    # The stored y diagonal is explicitly subtracted in the response RHS.
    # Eliminate that pair before rendering to avoid a spurious dependence.
    matrix = [list(row) for row in g["matrix"]]
    matrix[1][1] = 0.0
    rates = cascade._field(
        g | {"matrix": matrix},
        coords,
        sys.u,
        cascade.vector(g, p).tolist(),
        sys.ca.sqrt,
        sys.ca.tanh,
    )
    sys.rhs.update({k: v / sys.duration for k, v in zip(keys, rates, strict=True)})
    sys.parameters["coefficients"] = dict(p)
    sys.parameters["units"] = dict(zip(g["names"][:2], g["units"], strict=True))
    return {
        k: s * v for k, s, v in zip(g["names"][:2], g["units"], coords[:2], strict=True)
    }


def _parallel(sys: _System, m: dict, fit: dict) -> dict:
    """A trace of the exposure recurrence and its affine propagation."""
    ca = sys.ca
    (amount,) = sys.states(["@amount"])
    sys.rhs["@amount"] = sys.u / sys.duration
    terms = []
    for i, (rate, power, accel) in enumerate(fit["terms"]):
        keys = [f"@deposit{i}", f"@converted{i}"]
        dep, z = sys.states(keys)
        k = rate * (1 + accel * amount)
        sys.rhs[keys[0]] = (sys.u - k * dep) / sys.duration
        sys.rhs[keys[1]] = k * (dep - z) / sys.duration
        active = e * ca.fmax(z, 0)
        terms.append(
            active * ((active + waves.EPS) / (amount + waves.EPS)) ** (power - 1)
        )
    if fit["gain"]:
        terms.extend([amount * v for v in terms])
    weights = np.array(fit["coefficients"]).reshape(len(sys.targets), len(terms))
    r = ca.vertcat(
        *(
            fit["scales"][k] * sum(w * v for w, v in zip(row, terms, strict=True))
            for k, row in zip(m["targets"], weights.tolist(), strict=True)
        )
    )
    a, b, c = affine.transfer(m)
    keys = [f"@transfer{i}" for i in range(len(a))]
    state = ca.vertcat(*sys.states(keys))
    drift = ca.mtimes(a, state) + ca.mtimes(b, r)
    sys.rhs.update({key: drift[i] for i, key in enumerate(keys)})
    delta = r + ca.mtimes(c, state)
    sys.notes.append(
        "Wave contributions use quadrature and piecewise-linear "
        "interpolation on the refined replay mesh."
    )
    sys.parameters["coefficients"] = fit["coefficients"]
    sys.parameters["waves"] = {k: fit[k] for k in ("terms", "gain", "scales")}
    return {k: delta[i] for i, k in enumerate(m["targets"])}


def describe(method: str, model: dict) -> dict:
    """Compile numerical descriptions from the same fitted RHS as replay."""
    try:
        if method == "compact":
            return _compact(model).describe()
        if method != "protected_response":
            raise ValueError("Unsupported pulse family")
        m, solution = model["affine"], model["solution"]
        sys = _System(m["layout"], model["driver"])
        if sorted(m["targets"]) != sorted(sys.targets):
            raise ValueError("Inconsistent measured channels")
        baseline = _neutral(sys, m)
        if solution["kind"] == "coupled":
            delta = _coupled(sys, solution["fit"])
        elif solution["kind"] == "parallel":
            delta = _parallel(sys, m, solution["fit"])
        else:
            raise ValueError("Unknown protected response")
        sys.readout = {k: baseline[k] + delta[k] for k in sys.targets}
        sys.notes.append(
            "The observed outputs are sums of an input-neutral "
            "trajectory and an independently propagated increment. "
            "Initial expressions refer to the original state names."
        )
        return sys.describe()
    except (
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ArithmeticError,
        RuntimeError,
    ) as exc:
        raise ValueError("Invalid pulse graph or parameter binding") from exc
