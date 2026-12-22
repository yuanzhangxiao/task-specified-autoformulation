"""Readable selected equations, in exactly the solver's internal coordinates."""

from __future__ import annotations

import re

import casadi as ca
import numpy as np

from scripts.orion_unified import special
from scripts.shape_screen import flow

from . import operators, replay, system

KEY = (
    "q denotes a dynamic coordinate, u a supplied signal and y a measured output. "
    "They use the equation solver's coordinates. Internal levels, supplied signals "
    "and time s can be scaled. The event starts at s = 0. The adapter in the model "
    "archive converts the public schedule. X, Y, T and D with a subscript are "
    "algebraic abbreviations, evaluated at every integration stage. "
    "sq denotes squaring, ** denotes a power and fabs denotes absolute value."
)


def _vector(letter, n):
    return (
        ca.vertcat(*(ca.SX.sym(f"{letter}{i + 1}") for i in range(n)))
        if n
        else ca.SX.zeros(0, 1)
    )


_BINARY = {
    ca.OP_ADD: (" + ", 1),
    ca.OP_SUB: (" - ", 1),
    ca.OP_MUL: (" * ", 2),
    ca.OP_DIV: (" / ", 2),
}


def _render(expression, minimum=0):
    """Avoid redundant parentheses, retaining the original arithmetic grouping."""
    if expression.is_constant() or expression.is_symbolic():
        return special._render(ca, expression)
    if expression.op() in _BINARY:
        text, rank = _BINARY[expression.op()]
        left = _render(expression.dep(0), rank)
        right = _render(expression.dep(1), rank + 1)
        if right.startswith("-"):
            right = f"({right})"
        result = left + text + right
        return f"({result})" if rank < minimum else result
    return ca.print_operator(
        expression, [_render(expression.dep(i), 3) for i in range(expression.n_dep())]
    )


def _bind(expression, substitutions):
    """Substitute only complete symbols in text for display, never execute text."""
    return re.sub(
        r"\b[A-Z]\b",
        lambda m: substitutions[m.group(0)],
        expression,
    )


def _field(law: flow.Law, model: dict):
    """Keep added terms as named scalar inputs in the displayed rates."""
    x, u = (_vector(k, law.core.size1_in(i)) for i, k in enumerate(("q", "u")))
    n = len(law.point)
    terms = model["terms"]
    d = _vector("D", len(terms))
    amp = ca.SX.zeros(len(law.ports))
    for i, term in enumerate(terms):
        amp[term["port"]] += d[i]
    for i, site in enumerate(law.ports):
        if site.mode in ("coefficient", "speed"):
            amp[i] = 0.95 * ca.tanh(amp[i] / 0.95)
    f, y, levels = law.core(x, u, ca.SX(model["point"][:n]), amp)
    return x, u, d, f, y, levels


def describe(law: flow.Law, model: dict) -> dict:
    """Render the field, resolve algebraic order and check it at every start."""
    core = system.field(law, model["terms"])
    x, u, d, f, y, levels = _field(law, model)
    nx, nu = x.numel(), u.numel()
    routes = []
    states = law.levels[:nx]
    arguments = law.levels[len(law.levels) - nu :]
    if (
        levels.numel() != len(law.levels)
        or levels.numel() < nx + nu
        or not ca.is_equal(levels[:nx], x)
        or (nu and not ca.is_equal(levels[-nu:], u))
    ):
        raise ValueError("Incomplete numerical coordinate map")

    terms = model["terms"]
    resolved = ca.SX(d)
    for port in replay._order(law, terms):
        for j, term in enumerate(terms):
            if term["port"] != port:
                continue
            k = j + 1
            values = tuple(term["settings"])
            form, center = operators.checked(
                term["operation"], term["template"], values
            )
            gain = float(model["point"][len(law.point) + j])
            names = {
                p: f"({float(v)!r})"
                for p, v in zip(form.parameters, values, strict=True)
            }
            coords = []
            for label, (i, c, s) in zip(("X", "Y"), term["axes"], strict=True):
                z = ca.tanh((levels[i] - c) / s)
                coords.append(z)
                if label in term["template"]:
                    names[label] = f"{label}{k}"
                    routes.append(f"{label}{k} = {_render(z)}")
            names["T"] = f"T{k}"
            routes.append(f"T{k} = {_bind(term['template'], names)}")
            text = _bind(term["operation"], names)
            routes.append(f"D{k} = {gain!r} * (({text}) - ({center!r}))")
            amendment = gain * operators.symbolic(term, *coords)
            resolved[j] = ca.substitute(amendment, d, resolved)
            if ca.depends_on(resolved[j], d):
                raise ValueError("Circular display dependency")
    shown = ca.substitute(ca.vertcat(f, y), d, resolved)
    direct = core(x, u, ca.SX(model["point"]), ca.SX.zeros(len(law.ports)))
    check = ca.Function("check", [x, u], [shown, ca.vertcat(*direct[:2])])
    for event in law.schedules:
        a, b = check(event.start, event.signals[0])
        if not np.isfinite(a.full()).all() or not np.allclose(
            a.full(), b.full(), atol=1e-10, rtol=1e-11
        ):
            raise ValueError("Rendered field differs from the fitted equations")
    return {
        "states": states,
        "signals": arguments,
        "edits": routes,
        "dynamics": [f"dq{i + 1}/ds = {_render(f[i])}" for i in range(nx)],
        "outputs": [
            f"y{i + 1} ({name}) = {_render(y[i])}" for i, name in enumerate(law.targets)
        ],
    }


def packet(row: dict) -> dict:
    """Bind each event's transformed initial values to its public identifier."""
    team = system.System.load(row["record"], row["requests"])
    if row["levels"] != team.law.levels or row["targets"] != team.law.targets:
        raise ValueError("Changed coordinate order")
    initial = {}
    for d, c in zip(team.law.schedules, row["curves"], strict=True):
        ratio = d.dt / np.diff(c["time"])
        initial[c["id"]] = {
            "q": d.start.tolist(),
            "u": d.signals[0].tolist(),
            "ds_dt": float(ratio[0])
            if np.allclose(ratio, ratio[0], atol=1e-12, rtol=1e-10)
            else None,
        }
    return {
        "initial": initial,
        "arms": {
            key: describe(team.law, trial["model"])
            for key, trial in {"parent": row["parent"]["base"], **row["arms"]}.items()
        },
    }


def catalog(cases: list[dict]) -> str:
    """Supply an offline equation reference with the fitted constants in place."""
    lines = [
        "COUPLED EQUATIONS     |     Training only",
        "",
        KEY,
        "Initial values in coordinate order apply to every policy. Read the public",
        "channel names as labels. For numerical use, load the supplied model record.",
        "",
        "Parent = incoming model     A = refit     B = deterministic expansion",
        "C = deterministic expansion with conditional 20B competition",
        "",
    ]
    lines.extend(f"{c['tag']}  {c['name']}" for c in cases)
    for c in cases:
        equations = c["equations"]
        layout = equations["arms"]["parent"]
        lines.extend(["", "=" * 76, f"{c['tag']}   {c['name']}", ""])
        for block, prefix, title in [
            ("states", "q", "Internal states"),
            ("signals", "u", "Supplied signals in solver coordinates"),
        ]:
            lines.extend(["", title])
            lines.extend(
                f"  {prefix}{j + 1}   {k}" for j, k in enumerate(layout[block])
            )
        lines.extend(["", "Initial conditions"])
        for key, start in equations["initial"].items():
            lines.append(
                f"  {key}   ds/dt = {start['ds_dt']}"
                f"   q(0) = {start['q']}   u(0) = {start['u']}"
            )
        for arm, values in equations["arms"].items():
            lines.extend(
                ["", f"{c['tag']}  |  {arm}    NMSE {c['summary']['scores'][arm]:.8g}"]
            )
            for name in ("edits", "dynamics", "outputs"):
                if values[name]:
                    lines.append("")
                    lines.extend("  " + line for line in values[name])
    return "\n".join(lines) + "\n"
