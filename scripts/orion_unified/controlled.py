"""Primary reviewed controlled-language graphs, including bounded recovery."""

from __future__ import annotations

from math import isfinite

from autoformalism.staged_topology import content_hash
from scripts.graph_release import (
    basis,
    bounded,
    construct,
    flow_search,
    flow_solve,
    frozen,
    guard_replay,
    portable,
    release,
)
from scripts.graph_release.flow_terms import Atom

ENGINES = (*guard_replay.PORTABLE, "bounded")


def _primary(record: dict) -> dict:
    """Verify both layers. Bounded recovery issues its own fixed-basis choice."""
    payload, review = record["payload"], record["review"]
    engine = record["engine"]
    if (
        not release._verified(record)
        or record["protocol"] != frozen.VERSION
        or record["semantics"] != content_hash(frozen.implementation())
        or record["training_only"] is not True
        or record["route"] not in ("original", "warning")
        or payload["public"] != record["public"]
        or review["export"] != payload["artifact_sha256"]
        or review["verdict"] != "pass"
        or review["alternatives"][0]["alternative"] != 0
        or review["alternatives"][0]["verdict"] != "pass"
    ):
        raise ValueError("Unverified original export")
    if engine == "bounded":
        if (
            payload["base"] != record["base"]["digest"]
            or payload["semantics"] != content_hash(portable.implementation())
            or record["route"] != "warning"
        ):
            raise ValueError("Unverified bounded recovery")
        return bounded._issued(payload)
    choice, models = guard_replay.issued(payload)
    if (
        choice["engine"] != engine
        or payload["artifact_sha256"] != record["base"]["digest"]
    ):
        raise ValueError("Different original engine")
    return models[0]


def _fixed(m: dict) -> tuple:
    """Expose each shared filter once and separate frozen starts from live drives."""
    inputs = set(m["contract"]["covariates"])
    deps, initials, active = {}, {}, []
    for eq in m["equations"]:
        y = eq["output"]
        deps[y] = set()
        initials[y] = "measured_start"
        chosen = []
        for key, weight in zip(eq["terms"], eq["gains"], strict=True):
            term = basis.Term.parse(key)
            if not isfinite(weight):
                raise ValueError("Invalid fixed-basis coefficient")
            if weight == 0 or (
                (term.rate < 0 or term.shape == "difference")
                and set(term.sources) <= inputs
            ):
                continue
            chosen.append(key)
            # A 'start' operator and the subtractions in difference and
            # instantaneous readouts depend on specific initial samples.
            if term.rate < 0 or term.shape in ("start", "difference"):
                dst = y if term.rate < 0 else "@" + basis.state(y, term.rate)
                for source in term.sources:
                    name = "@start:" + source
                    deps.setdefault(dst, set()).add(name)
                    deps[name] = set()
                    initials[name] = f"initial[{source}]"
        active.append({"output": y, "terms": chosen})
    graph = construct.full_graph(active)
    anchors = {basis.anchor(target) for target in m["contract"]["targets"]}
    modes = {k: "@" + k for k in graph.states - anchors}
    for key in modes.values():
        deps.setdefault(key, set())
        initials[key] = 0.0
    for src, dst in graph.edges:
        if src not in anchors:
            deps[modes.get(dst, dst)].add(modes.get(src, src))
    return (
        portable.equations(m),
        modes,
        initials,
        {k: sorted(v) for k, v in deps.items()},
    )


def _flow(m: dict) -> tuple:
    """Substitute the issued gains and rates into the same normalized RHS."""
    import casadi as ca

    eqs, info = m["equations"], m["settings"]
    if m["rule"] not in flow_solve.POLICY["conventions"]:
        raise ValueError("Unknown forcing convention")
    targets = m["contract"]["targets"]
    theta = flow_solve.parameters(eqs, info)[0]
    hidden = [
        f"af_{eq['output']}_{i}_{j}"
        for eq in eqs
        for i, t in enumerate(eq["terms"])
        for j in range(Atom.parse(t["atom"]).depth)
    ]
    roles = {k: "@" + k for k in hidden}
    names = [*targets, *hidden]
    x = ca.vertcat(*(ca.SX.sym(k) for k in names))
    u = (
        ca.vertcat(*(ca.SX.sym(k) for k in info["external"]))
        if info["external"]
        else ca.SX.zeros(0, 1)
    )
    rhs = flow_solve._rhs(eqs, info, len(theta))(x, u, theta)
    graph = flow_search.graph(eqs)
    deps, initials = {}, {}
    for i, raw in enumerate(names):
        key = roles.get(raw, raw)
        srcs = [v.name() for v in ca.symvar(ca.simplify(rhs[i]))]
        if any((s, raw) not in graph.edges for s in srcs):
            raise ValueError("Continuous graph disagrees with the solver")
        deps[key] = sorted(roles.get(k, k) for k in srcs)
        initials[key] = "measured_start" if raw in targets else 0.0
    return flow_solve.display(m), roles, initials, deps


def describe(record: dict, layout: dict) -> dict:
    """Report only alternative zero. The replay always keeps the outer guard."""
    model = _primary(record)
    c, info = model["contract"], model["settings"]
    names = [k for group in layout.values() for k in group]
    continuous = record["engine"] == "continuous"
    if (
        not model["graph_review"]["admissible"]
        or any(
            sorted(c["targets" if k == "initial" else k]) != v
            for k, v in layout.items()
        )
        or [eq["output"] for eq in model["equations"]] != c["targets"]
        or any(k.startswith("af_") for k in names)
        or any(
            not isfinite(v) or v <= 0
            for v in (info["duration"], *(info["scale"][k] for k in names))
        )
        or (
            continuous
            and sorted(info["external"]) != sorted(set(names) - set(c["targets"]))
        )
    ):
        raise ValueError("Unverified controlled-language roles or scales")
    lines, symbols, initials, edges = (_flow if continuous else _fixed)(model)
    return {
        "equations": {
            "engine": record["engine"],
            "display": lines,
            "symbols": symbols,
            "coordinates": (
                "s=(t-t0)/duration. Divide external signals and measured "
                "outputs by their scales. Rescale outputs for reporting."
            )
            if continuous
            else (
                "Physical time and output units. Sources are scaled inside "
                "the basis operators."
            ),
            "interpolation": model["rule"]
            if continuous
            else "linear on refined transformed drives",
        },
        "parameters": {"settings": info, "operators": model["equations"]},
        "initials": initials,
        "dependencies": edges,
        "graph_scope": "conservative",
        "limitations": [
            "Primary issued alternative only. Display values are rounded. "
            "Numerical parameters retain full precision.",
            "Local edges cannot exclude cancellation across modes. "
            "Frozen initial samples are distinct from live drives.",
        ],
    }
