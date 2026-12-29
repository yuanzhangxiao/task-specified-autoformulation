"""An additive rate correction on existing drivers, with a separate replay type.

The graph on Field holds the original preparation, adjacency and process
parameters. The extra term lives in the compiled dynamics and its last
parameter. Never serialize an expanded equation as an ordinary graph.
"""

from __future__ import annotations

from dataclasses import replace

import casadi as ca

from scripts import function_arguments as arguments
from scripts.feedback_paths import fit, graph, integrate
from scripts.formal_evaluation import identity as ids
from scripts.model_discovery import describe
from scripts.open_expansion import formula
from scripts.shape_arguments import operations


def _number(value) -> float:
    if type(value) not in (int, float) or not abs(value) <= 1e15:
        raise ValueError("Expected a finite physical coordinate")
    return float(value)


def validate(base: integrate.Field, addition: dict) -> None:
    """Only change functional dependence at a port with the same inputs."""
    ids.exact(addition, {"target", "axes", "term", "scale"})
    axes, target = addition["axes"], addition["target"]
    if type(axes) is not list or len(axes) != 2 or target not in base.states:
        raise ValueError(
            "Expected a pair of driver coordinates and a differential port"
        )
    for axis in axes:
        ids.exact(axis, {"name", "scale", "center"})
        if (
            type(axis["name"]) is not str
            or (axis["name"], target) not in base.model.edges
        ):
            raise ValueError("Functional edits cannot add a dependency")
        _number(axis["center"])
        if _number(axis["scale"]) <= 0:
            raise ValueError("Invalid driver scale")
    if _number(addition["scale"]) <= 1e-10:
        raise ValueError("Need a visible, finite rate scale")


def extend(base: integrate.Field, addition: dict) -> integrate.Field:
    """Include fitted latent initial values in both driving levels and tangents."""
    validate(base, addition)
    x = ca.SX.sym("x", len(base.states))
    u = ca.SX.sym("u", len(base.supplied))
    p = ca.SX.sym("p", base.count + 1)
    levels = {
        k: x[i] + (p[base.initials[i]] if i in base.initials else 0)
        for i, k in enumerate(base.states)
    }
    levels.update({k: u[i] for i, k in enumerate(base.supplied)})
    pair = [
        ca.tanh((levels[a["name"]] - a["center"]) / a["scale"])
        for a in addition["axes"]
    ]
    added = arguments.symbolic(addition["term"], *pair)
    rate = base.rhs(x, u, p[:-1])
    rate[base.states.index(addition["target"])] += p[-1] * added / addition["scale"]
    slopes = ca.jacobian(rate, ca.vertcat(x, u))
    return replace(
        base,
        count=base.count + 1,
        rhs=ca.Function("expanded", [x, u, p], [rate]),
        partial=ca.Function("partials", [x, u, p], [ca.densify(ca.vec(slopes))]),
    )


def build(brief, model: dict, addition: dict | None) -> integrate.Field:
    """Construct the sole numerical implementation for fitting and forecasting."""
    base = integrate.Field.build(brief, graph.restore(brief, model))
    return extend(base, addition) if addition is not None else base


def bounds(field: integrate.Field, data: integrate.Data, extra: bool):
    """Keep all inherited bounds and give the new signed gain the native cap."""
    _, lo, hi = fit.initialize(field, data, 0)
    if extra:
        lo[-1] = -hi[-1]
    return lo, hi


def _expression(term: dict):
    op = arguments.normalize(term["operation"])
    return formula.compile_form(operations.bind(op, term["template"]))


def factors(addition: dict) -> tuple[str, ...]:
    """Record only used participants, including a single driver on a paired site."""
    names = _expression(addition["term"]).tree.names()
    return tuple(
        dict.fromkeys(
            a["name"] for k, a in zip("XY", addition["axes"], strict=True) if k in names
        )
    )


def equations(brief, model: dict, addition: dict | None, point: list) -> list[str]:
    """Render the chosen equation, including the inherited offset convention."""
    field = build(brief, model, addition)
    if len(point) != field.count:
        raise ValueError("Parameter count differs from field")
    lines = describe.equations(
        brief, {"option": {"model": model}, "result": {"theta": point}}
    )
    if addition is None:
        return lines
    term = addition["term"]
    dest = field.states.index(addition["target"])
    lines[dest] += f" + ({point[-1]:.12g})·(F(T) - F(0))/{addition['scale']:.12g}"
    shape = _expression(term)
    for name, a in zip(("X", "Y"), addition["axes"], strict=True):
        if name not in shape.tree.names():
            continue
        lines.append(
            f"{name} = tanh(({a['name']} - ({a['center']:.12g}))/{a['scale']:.12g})"
        )
    lines.extend(
        [f"T = {term['template']}", f"F(T) = {arguments.normalize(term['operation'])}"]
    )
    lines.extend(
        f"{k} = {v:.12g}"
        for k, v in zip(shape.parameters, term["settings"], strict=True)
    )
    return lines
