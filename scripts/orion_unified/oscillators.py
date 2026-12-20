"""Describe the signed feedback equations actually used in singleton replay."""

from __future__ import annotations

from math import isfinite

from scripts.automatic_graphs import pipeline
from scripts.graph_release import release
from scripts.orion_cycles import model as cycle
from scripts.orion_feedback import model as feedback
from scripts.orion_stability import model as oscillator


def _feedback(export: dict) -> dict:
    """The automatic graph stores several fits. Resolve its selected arm only."""
    pipeline.check(export)
    if export.get("status") != "graph":
        raise ValueError("No issued feedback model")
    search = export["search"]
    role = export["projection"]["contract"]
    index = export["models"]["selected"]
    selected = search["models"][index]
    if (
        not release._verified(search)
        or search.get("training_only") is not True
        or search.get("protocol") != feedback.PROTOCOL
        or search["chosen"] != index
        or index not in feedback.FAMILIES
        or selected["family"] != index
        or role.get("family") != "feedback"
        or role["drivers"] != [selected["input"]]
        or role["target"] != selected["target"]
    ):
        raise ValueError("Inconsistent feedback selection or roles")
    return selected


def _finite(v: object) -> bool:
    return type(v) in (int, float) and isfinite(v)


def _verify(method: str, model: dict) -> dict:
    """Positive rates and nonzero output gains justify the required edges."""
    if method == "feedback":
        n = feedback.FAMILIES[model["family"]]
        names = feedback.NAMES[:n]
        lo, hi = feedback.LOW[:n], feedback.HIGH[:n]
        formulas = feedback._equations(model["family"] == "additive")
        version = feedback.PROTOCOL
    else:
        module = cycle if method == "cycle" else oscillator
        names, lo, hi = module.NAMES, module.LOW, module.HIGH
        formulas, version = module.equations(), module.VERSION
        signs = model["orientation"]
        if (
            not isinstance(signs, list)
            or len(signs) != 2
            or any(type(x) is not int or abs(x) != 1 for x in signs)
        ):
            raise ValueError("Expected two signed orientations")

    p, s = model["parameters"], model["scales"]
    if (
        model.get("protocol") != version
        or not release._verified(model)
        or model["equations"] != formulas
        or set(p) != set(names)
        or not all(
            _finite(p[k]) and a <= p[k] <= b
            for k, a, b in zip(names, lo, hi, strict=True)
        )
        or set(s) != {"time", "input", "output", "input_origin", "output_origin"}
        or not all(_finite(v) for v in s.values())
        or min(s["time"], s["input"], s["output"]) <= 0
    ):
        raise ValueError("Invalid feedback equations, coefficients or scales")
    roles = (model["input"], model["target"])
    if roles[0] == roles[1] or any(
        not isinstance(k, str) or not k or k.startswith("@") for k in roles
    ):
        raise ValueError("Ambiguous public feedback channels")
    return formulas


def _parents(method: str, p: dict, u: str, y: str) -> dict[str, list[str]]:
    """Inline algebraic shorthands. Drop only identically zero dependencies."""
    m = "@m"
    if method == "feedback":
        x, v = "@a", "@r"
        xu = p.get("innovation", 0)
        # drive*m + innovation*(u-m) can cancel exactly in the memory slot.
        xm = p["drive"] != xu or p.get("curvature") or p.get("modulation")
        vu, vm = False, p["recovery_drive"]
        read = p.get("recovery_read")
    elif method == "cycle":
        x, v = "@x", "@v"
        xu = p["fast_gain"] or p["fast_modulation"]
        xm = xu or p["speed_gain"] or p["tilt_gain"]
        vu = p["follower_gain"] or p["follower_modulation"]
        vm = vu or p["speed_gain"]
        read = p["follower_read"]
    else:
        x, v = "@x", "@v"
        xu = p["fast_gain"]
        xm = xu or p["self_modulation"]
        vu = p["opponent_gain"] or p["memory_innovation"] or p["activation_innovation"]
        vm = vu or p["frequency_gain"] or p["self_modulation"] or p["tilt_gain"]
        read = p["recovery_read"]

    edges = {m: [m, u], x: [x, v], v: [x, v], y: [x, y]}
    for dst, src, active in (
        (x, u, xu),
        (x, m, xm),
        (v, u, vu),
        (v, m, vm),
        (y, v, read),
        (y, m, p.get("memory_read")),
    ):
        if active:
            edges[dst].append(src)
    return {k: sorted(direct) for k, direct in edges.items()}


def describe(method: str, model: dict) -> dict:
    """Return a JSON description in native normalized coordinates and public roles."""
    if method not in ("feedback", "oscillator", "cycle"):
        raise ValueError("Unsupported feedback method")
    try:
        if method == "feedback":
            model = _feedback(model)
        formulas = _verify(method, model)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed feedback record") from exc
    u, y, p = model["input"], model["target"], model["parameters"]
    x, v = ("a", "r") if method == "feedback" else ("x", "v")
    start = "follower0" if method == "cycle" else "recovery0"
    return {
        "equations": {
            **formulas,
            "scales": dict(model["scales"]),
            "orientation": [1, 1]
            if method == "feedback"
            else list(model["orientation"]),
            "channels": {"input": u, "output": y},
            "states": {"m": "@m", x: "@" + x, v: "@" + v, "y": y},
        },
        "parameters": dict(p),
        "initials": {
            "@m": 0.0,
            "@" + x: p["activation0"],
            "@" + v: p[start],
            y: "measured_start",
        },
        "dependencies": _parents(method, p, u, y),
        "graph_scope": "structural",
        "limitations": [
            "Edges describe direct RHS dependence after algebraic substitution. "
            "They do not establish net response or identifiable latent states.",
            "Hidden starts are shared in scaled coordinates. The measured output "
            "uses its supplied start and does not drive the hidden loop.",
        ],
    }
