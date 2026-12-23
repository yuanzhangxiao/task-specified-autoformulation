"""Separate declared obligations, conditional data requirements and model behavior.

Only training rows are accepted. The model constructor does not read this
post-fit report. Reachability is an upper bound on possible information flow.
A missing route can refute exact interpolation under the stated assumptions.
A route that exists cannot by itself prove that a mechanism is operating.
"""

from __future__ import annotations

from graphlib import TopologicalSorter
from pathlib import Path

from autoformalism.research import formal_contract, formal_task
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import contract as projection
from scripts.forecast_all import reference
from scripts.graph_release import contrasts, language, locks
from scripts.graph_release.topology import Fact, Graph, public_clauses


def identity() -> dict:
    return {
        "interface": content_hash(Path(__file__).read_text()),
        "logic": locks.revision("topology", "language", "contrasts"),
        "roles": content_hash(Path(projection.__file__).read_text()),
    }


def public(text: str, rows: list[dict]) -> dict:
    """Read named endpoint requirements only when supplied. Preserve alternatives."""
    scope = "unparsed"
    positive, negative = [], []
    noise, errors = {}, {}
    targets = sorted(rows[0]["targets"])
    if formal_task.marked(text):
        scope = "formal_graph_implications"
        c = formal_contract.obligations(formal_task.decode(text, rows))
        positive, negative = public_clauses(
            c | {"forbidden_inputs": c["excluded_sources"]}
        )
    elif language.portable(text):
        try:
            c = language.interpret(text, rows)
        except language.Unsupported:
            pass
        else:
            scope = "controlled"
            positive, negative = c["required"], c["excluded"]
            noise, errors = c["independent_gaussian_sd"], c["error_bounds"]
    else:
        read = reference.joint.prose_reader.incumbent(text, rows)
        if read:
            name, c = read
            scope = "projected_paths_" + name
            positive, negative = public_clauses(c)
        else:
            c = projection.screen(text, rows)["contract"]
            if c is not None:
                scope = "structural_family_only"
                # These markers are not a license to invent a binding. Only
                # project a single explicit driver-to-output memory requirement.
                if c["family"] == "feedback" and len(c["drivers"]) == 1:
                    positive = [[Fact(c["drivers"][0], c["target"], "memory")]]
    return locks.plain(
        {
            "scope": scope,
            "targets": targets,
            "required": [sorted(q) for q in positive],
            "excluded": sorted(negative),
            "gaussian_sd": noise,
            "absolute_bounds": errors,
        }
    )


def constraints(text: str, rows: list[dict]) -> dict:
    """Return raw discrepancies even when no measurement model is supplied."""
    c = public(text, rows)
    errors = c["absolute_bounds"] or dict.fromkeys(c["targets"], 0.0)
    witnesses = contrasts.bounded(rows, errors)
    return locks.plain(
        {
            "public": content_hash([text, rows]),
            "contract": c,
            "interpretation": "error_bound"
            if c["absolute_bounds"]
            else "conditional_exact_interpolation",
            "assumptions": [
                "exact sampled inputs with common linear interpolation",
                "known starts and shared causal initializers",
                "unique deterministic solutions",
                "complete declared signal histories",
            ],
            "witnesses": [w.report() for w in witnesses],
            "probability": "requires_independent_assessment"
            if c["gaussian_sd"]
            else "no_declared_likelihood",
        }
    )


def _starts(record: dict, states: set[str]) -> set[tuple[str, str]] | None:
    """Propagate public origins through an acyclic initializer graph."""
    symbols = record["equations"].get("symbols", {})
    links = {}
    origins = {}
    for y in states:
        rule = record["initials"][y]
        origins[y] = set()
        links[y] = set()
        if isinstance(rule, dict):
            if rule.get("scope", "shared_training") != "shared_training":
                return None
            if rule.get("mode") == "map":
                origins[y].update(rule["public_initials"])
                links[y].update(symbols.get(x, x) for x in rule["state_initials"])
            elif rule.get("mode") == "observed_initial":
                origins[y].add(rule["channel"])
            elif rule.get("mode") != "value":
                return None
        elif isinstance(rule, str):
            if y not in record["measured_starts"]:
                return None
            origins[y].add(y)
        elif type(rule) not in (int, float):
            return None
    for y in TopologicalSorter(links).static_order():
        if y not in states:
            return None
        for x in links[y]:
            origins[y].update(origins[x])
    return {(u, y) for y in states for u in origins[y]}


def support(record: dict) -> frozenset[Fact] | None:
    """Use only graphs with a complete or explicitly conservative scope."""
    if record["graph_scope"] not in {"structural", "conservative"}:
        return None
    targets = frozenset(record["layout"]["initial"])
    states = set(record["initials"])
    rhs = record["dependencies"]
    if not states <= rhs.keys() or not targets <= rhs.keys():
        return None
    starts = _starts(record, states)
    if starts is None:
        return None
    edges = frozenset((x, y) for y in rhs for x in rhs[y])
    return Graph(frozenset(states), edges, frozenset(starts)).support(targets)


def _effective_clause(clause: list, possible: frozenset) -> bool:
    return any(Fact(*f) in possible for f in clause)


def audit(evidence: dict, record: dict) -> dict:
    """Re-evaluate the selected equations. No parent disposition is inherited."""
    if record["origin"]["public"] != evidence["public"]:
        raise ValueError("Declaration and model use different public data")
    c = evidence["contract"]
    if sorted(record["layout"]["initial"]) != c["targets"]:
        raise ValueError("Different targets")
    possible = support(record)
    result = {
        "model": record["artifact_sha256"],
        "method": record["method"],
        "scientific_conclusion": "unresolved",
        "probability": evidence["probability"],
        "graph_scope": record["graph_scope"],
        "reading": c["scope"],
        "required": c["required"],
        "excluded": c["excluded"],
    }
    if possible is None:
        return result | {
            "paths": "unknown_graph",
            "necessary_conditions": "unknown_graph",
        }
    absent = [q for q in c["required"] if not _effective_clause(q, possible)]
    conflicts = [q for q in c["excluded"] if Fact(*q) in possible]
    paths = "represented"
    if c["scope"] == "unparsed" or not (c["required"] or c["excluded"]):
        paths = "no_projected_paths"
    elif absent:
        paths = "missing_required_route"
    elif conflicts:
        paths = "inspect_possible_excluded_route"
    holes = [
        w for w in evidence["witnesses"] if not _effective_clause(w["any_of"], possible)
    ]
    condition = "no_obstruction_found"
    if holes:
        condition = "fails_" + evidence["interpretation"]
    return result | {
        "paths": paths,
        "missing": absent,
        "possible_exclusions": conflicts,
        "necessary_conditions": condition,
        "obstructions": holes,
        "possible": [list(f) for f in sorted(possible)],
    }


def isolated(
    evidence: dict, record: dict, rows: list[dict], curves: list[dict]
) -> list[dict]:
    """Strongest recorded single-driver differences and their fitted responses.

    Fold history, current and initial changes of a single external signal
    together. Never attribute a jointly changing auxiliary to a chosen input.
    """
    selected = {}
    ref = {r["trajectory_id"]: v for r, v in zip(rows, curves, strict=True)}
    signals = {r["trajectory_id"]: r["inputs"] for r in rows}
    drivers = rows[0]["inputs"]
    for w in evidence["witnesses"]:
        options = {f[0] for f in w["any_of"]}
        if len(options) != 1 or not options <= drivers.keys():
            continue
        name = next(iter(options))
        key = (name, w["target"])
        if (
            key not in selected
            or w["minimum_worst_error"] > selected[key]["minimum_worst_error"]
        ):
            selected[key] = w
    result = []
    for (x, y), w in sorted(selected.items()):
        i = w["index"]
        a, b = w["pair"]
        old, new = w["values"]
        # Orient by the first input change, independent of the measured effect.
        left, right = signals[a][x], signals[b][x]
        sign = next(
            1 if v > u else -1 for u, v in zip(left, right, strict=True) if u != v
        )
        result.append(
            {
                "input": x,
                "target": y,
                "pair": [a, b] if sign == 1 else [b, a],
                "time": w["time"],
                "index": i,
                "observed": sign * (new - old),
                "predicted": sign * (ref[b][y][i] - ref[a][y][i]),
                "model": record["artifact_sha256"],
            }
        )
    return result
