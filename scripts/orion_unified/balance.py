"""Numerical descriptions for selected balance equations and response references."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite

from scripts.automatic_graphs import pipeline, ports, rollout
from scripts.graph_release import release


def _finite(x: float) -> bool:
    return type(x) in (int, float) and isfinite(x)


def _public(names: list[str]) -> None:
    if len(set(names)) != len(names) or any(
        not isinstance(k, str) or not k or k.startswith("@") for k in names
    ):
        raise ValueError("Ambiguous public names in numerical graph")


def _balance(model: dict) -> dict:
    """Follow the actual selected trial and its ordered, standardized ports."""
    pipeline.check(model)
    contract = model["projection"]["contract"]
    search = model["search"]
    index = model["models"]["selected"]
    if (
        model["status"] != "graph"
        or contract["family"] != "balance"
        or not release._verified(search)
        or type(index) is not int
        or not 0 <= index < len(search["roster"])
        or search["selected"] != index
    ):
        raise ValueError("Invalid selected balance index")
    trial = search["roster"][index]
    if (
        trial["id"] != index
        or trial["issues"]
        or "failure" in trial
        or type(trial["checked_steps"]) is not int
        or trial["checked_steps"] not in (4, 8, 16, 32)
    ):
        raise ValueError("Unqualified balance trial")
    d, p = search["design"], trial["p"]
    target = d["target"]
    channels = d["drivers"] + d["aux"]
    _public([target, *channels])
    g = ports.Graph.restore(trial["graph"])
    if (
        not 1 <= len(d["drivers"]) <= 5
        or len(d["aux"]) > 4
        or contract["target"] != target
        or set(contract["drivers"]) != set(d["drivers"])
        or not set(d["aux"]) <= set(contract["auxiliaries"])
        or replace(g, shifted=False) not in ports.graphs(d)
        or set(g.parameters()) != set(p)
        or not _finite(d["duration"])
        or d["duration"] <= 0
    ):
        raise ValueError("Invalid balance design")
    lower, upper = rollout.limits(g)
    for i, name in enumerate(g.parameters()):
        if not _finite(p[name]) or not lower[i] <= p[name] <= upper[i]:
            raise ValueError("Invalid balance coefficient")
    for name in [target, *channels]:
        origin, scale = d["levels"][name]
        if not _finite(origin) or not _finite(scale) or scale <= 0:
            raise ValueError("Invalid balance scale")

    # Each drive index belongs to at most one term per equation. The measured
    # source and exchange ports are distinct auxiliaries, never drive indices.
    def active(key: str, indices: tuple[int, ...]) -> list[str]:
        return [channels[i] for i in indices if p[key + str(i)] != 0]

    def forcing(key: str, indices: tuple[int, ...]) -> str:
        return " + ".join(f"{key}{i}*u[{i}]" for i in indices) or "0"

    initials = {target: "measured start"}
    eq = {
        "coordinates": (
            "s = (t - t0)/duration. Normalize public quantities by subtracting "
            "levels[name][0] and dividing by levels[name][1]. y is the normalized "
            "target. u[i] is the normalized channel at index i, linearly "
            "interpolated. Undo target normalization for the returned curve."
        ),
        "gain": (
            "exp(4*(tanh(0.25*slope*y + shift) - tanh(shift)))"
            if p.get("slope")
            else "1"
        ),
    }
    # All qualified trials have strictly positive outflow and, if present,
    # coupling. Therefore the target always has direct damping.
    sources = [target, *active("drive", g.supply)]
    edges = {}
    if g.x is None:
        sources.append("@source")
        initials["@source"] = p["source_start"]
        parents = ["@source", *active("source", g.production)]
        if p.get("feedback_rate") and p.get("slope"):
            parents.append(target)
        edges["@source"] = sorted(parents)
        eq["d@source/ds"] = (
            f"renewal + {forcing('source', g.production)}"
            " - (source_rate + feedback_rate*gain)*@source"
        )
        source = "@source"
    else:
        if p["source_scale"]:
            sources.append(channels[g.x])
        source = f"(source_offset + source_scale*u[{g.x}])"
    if g.q is None:
        sources.append("@exchange")
        initials["@exchange"] = p["exchange_start"]
        edges["@exchange"] = sorted(
            ["@exchange", target, *active("exchange", g.exchange)]
        )
        exchange = "(@exchange - coupling*y)"
        eq["d@exchange/ds"] = (
            f"exchange_rate*({forcing('exchange', g.exchange)} - {exchange})"
        )
    else:
        sources.append(channels[g.q])
        exchange = f"exchange_scale*u[{g.q}]"
    edges[target] = sorted(sources)
    eq["dy/ds"] = (
        f"bias + {forcing('drive', g.supply)} - outflow*y + {exchange} + gain*{source}"
    )
    # Supply zero defaults only for symbols appearing in the printed equations.
    optional = ["renewal", "feedback_rate"] if g.x is None else ["source_offset"]
    if p.get("slope"):
        optional.append("shift")
    return {
        "equations": eq,
        "parameters": {
            "coefficients": dict.fromkeys(optional, 0.0) | p,
            "target": target,
            "channels": channels,
            "duration": d["duration"],
            "levels": d["levels"],
        },
        "initials": initials,
        "dependencies": edges,
        "graph_scope": "structural",
        "limitations": [
            "Direct balance paths are conditional on supplied auxiliary trajectories."
        ],
    }


def _reference(model: dict) -> dict:
    """Map the selected sparse filter columns to the shared filter bank."""
    d, outputs = model["design"], model["outputs"]
    roles, times = d["roles"], d["tau"]
    width = 1 + len(roles)
    _public(list(outputs) + [k for role, k, _, _ in roles if role != "initial"])
    _public([k for _, k, _, _ in roles])
    if (
        not outputs
        or not times
        or len(set(times)) != len(times)
        or any(not _finite(tau) or tau <= 0 for tau in times)
    ):
        raise ValueError("Invalid filter time constants")
    for role, name, origin, span in roles:
        if (
            role not in ("inputs", "auxiliaries", "covariates", "initial")
            or (role == "initial" and name not in outputs)
            or not _finite(origin)
            or not _finite(span)
            or span <= 0
        ):
            raise ValueError("Invalid filter design")
    edges, initials, equations, weights = {}, {}, {}, {}
    for target, entry in outputs.items():
        cols, coefs = entry["columns"], entry["coefficients"]
        if len(set(cols)) != len(cols):
            raise ValueError("Duplicate filter column")
        initials[target] = "measured start"
        coefficients = {}
        for col, coef in zip(cols, coefs, strict=True):
            if (
                type(col) is not int
                or not 0 <= col < len(times) * width
                or not _finite(coef)
            ):
                raise ValueError("Invalid filter column or weight")
            if coef == 0:
                continue
            block, j = divmod(col, width)
            z = f"@filter:{col}"
            coefficients[z] = coef
            initials[z] = 0.0
            edges[z] = [z]
            drive = "1"
            if j:
                role, name, origin, span = roles[j - 1]
                if role == "initial":
                    name = "@start:" + name
                edges[z] = sorted([z, name])
                drive = f"({name} - ({origin}))/({span})"
            equations[f"d{z}/dt"] = f"({drive} - {z})/tau[{block}]"
        # A measured start acts as a held constant, never as a continuously
        # observed target. It supplies both the intercept and eligible filters.
        start = "@start:" + target
        initials[start] = f"initial[{target}]"
        edges[start] = []
        equations[start] = f"constant initial[{target}]"
        edges[target] = sorted([start, *coefficients])
        weights[target] = coefficients
        equations[target] = " + ".join(
            [start, *(f"weights[{target}][{z}]*{z}" for z in coefficients)]
        )
    return {
        "equations": equations,
        "parameters": {"tau": times, "weights": weights, "roles": roles},
        "initials": initials,
        "dependencies": edges,
        "graph_scope": "structural",
        "limitations": [
            "Numerical reference only. Filter states carry no scientific assignment.",
            "Inputs and auxiliaries are linearly interpolated. Covariates and "
            "measured starts remain fixed.",
        ],
    }


def describe(method: str, model: dict) -> dict:
    """Describe the selected mathematical model without fitting or simulation."""
    try:
        if method == "balance":
            return _balance(model)
        if method == "response_reference":
            return _reference(model)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Malformed numerical model") from exc
    raise ValueError("Unknown numerical model")
