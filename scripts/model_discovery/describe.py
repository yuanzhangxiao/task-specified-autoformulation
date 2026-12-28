"""Human-readable equations in the solver's own coordinates, without guessed names."""

from __future__ import annotations

from scripts.feedback_paths import graph, integrate
from scripts.process_evidence.coordinates import Link


def number(x: float) -> str:
    return format(float(x), ".8g")


def term(shape: str, signal: str, width: float | None = None) -> str:
    if shape == "level":
        return signal
    w = number(width)
    return {
        "sat": f"{signal}/({w}+abs({signal}))",
        "hill": f"{signal}²/({signal}²+{w}²)",
        "inhibit": f"{w}²/({signal}²+{w}²)",
        "sin": f"sin({signal}/{w})",
        "tanh": f"tanh({signal}/{w})",
        "log": f"asinh({signal}/{w})",
    }[shape]


def equations(b, trial: dict) -> list[str]:
    """Display uses rounded values. The exact stored vector drives all simulation."""
    option = trial["option"]
    theta = trial["result"]["theta"]
    if "readout" in option:
        return integral(b, option["readout"], theta)
    model = graph.restore(b, option["model"])
    field = integrate.Field.build(b, model)
    rhs = {k: [] for k in field.states}
    for j, f in enumerate(model.flows):
        parts = []
        if f.factors:
            head, *tail = f.factors
            w = theta[field.widths[j]] if j in field.widths else None
            parts = [term(f.shape, head, w), *tail]
        for effect in f.effects:
            gain = theta[j] if effect[0] == "+" else -theta[j]
            if not gain:
                continue
            dest = rhs[effect[1:]]
            sign = "-" if gain < 0 else "+" if dest else ""
            dest.append(sign + "·".join([number(abs(gain)), *parts]))
    return [f"d{k}/ds = " + (" ".join(values) or "0") for k, values in rhs.items()] + [
        f"{k}(0) = " + number(theta[field.initials[i]] if i in field.initials else 0.0)
        for i, k in enumerate(field.states)
        if k in model.z
    ]


def integral(b, option: dict, theta: list) -> list[str]:
    """The integrated coordinate and measured readout are different quantities."""
    spec = Link.restore(b, option)
    p = spec.check(theta)
    y, u = spec.target, spec.source
    slope = {"linear": y, "quadratic": y + "²", "cubic": y + "³", "mixed": y}[
        spec.feedback
    ]
    rhs = number(p["rate"]) + " - " + number(p["return"]) + "·" + slope
    if spec.feedback == "mixed":
        rhs += " - " + number(p["third"]) + "·" + y + "³"
    w = p.get("width", 1.0)
    if spec.drive in ("log", "ratio"):
        g = f"sgn(x)·log(1+abs(x)/{number(w)})"
        if spec.drive == "ratio":
            g += f" - sgn(x)·log(1+abs(x)/{number(w + p['gap'])})"
    else:
        g = term("log" if spec.drive == "asinh" else spec.drive, "x", w)
    h = {
        "linear": "x",
        "log": "log(x)",
        "odds": f"log(x/({number(spec.maximum + p.get('margin', 0.0))}-x))",
    }[spec.link]
    return [
        "dz1/ds = " + rhs,
        "z1(0) = 0",
        f"H({y}) = H({y}(0)) + z1 + ({number(p['response'])})·[g({u}) - g({u}(0))]",
        "H(x) = " + h,
        "g(x) = " + g,
    ]
