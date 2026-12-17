"""Reserve one fit for an isolated measured delay if the contract permits it.

Reuse the coupled constructor with zero optional terms. A positive source level
is scaled without centering, with its lag initialized in the same coordinates.
Failure to construct or recognize such a path leaves ordinary candidates alone.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from autoformalism.research import (
    common_construction,
    discovery_systems,
    fitting_input_support,
    transfer_design,
    transfer_recovery,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.staged_topology import content_hash


def _eligible(contract, spec, rows, requests):
    """Require the diagnostic to recognize this exact path in the joint graph."""
    support = fitting_input_support.analyze_support(contract, spec, rows)
    if support["missing_inputs"] or support["missing"]:
        return []
    if any(
        support["inputs"][u]["reachable_targets"]
        for u in contract.get("forbidden_inputs", ())
    ):
        return []
    free = set(spec["formula"]["parameters"]) - support["fixed"].keys()
    bindings = {
        (a["requirement_id"], m)
        for a in spec["evidence"].get("assignments", [])
        for m in a["memory_states"]
    }
    result = []
    for path in transfer_design.inventory(contract, spec, free):
        for rule in requests:
            key = (rule["requirement_id"], path["memory"])
            if (
                key not in bindings
                or path["upstream"] != rule["source"]
                or path["downstream"] != rule["target"]
            ):
                continue
            private = transfer_recovery._private(spec, rule["source"]) & free
            if private:
                result.append(
                    path | {"requirement_id": key[0], "private": sorted(private)}
                )
    return result


def _supports(contract, source):
    """Bind required but unassigned inputs to the source as a hypothesis.

    If that fails, try one other already required forcing at a time. These
    proposed edges are construction hints only. The public audit always uses
    the original contract and checks the other required paths as well.
    """
    paths = contract["required_paths"]
    required = set(contract.get("required_inputs", []))
    used = {p["source"] for p in paths}
    connected = {p["source"] for p in paths if p["target"] == source}
    extra = sorted(required - used)
    yield extra
    for name in sorted((required & used) - connected):
        yield [*extra, name]


def _propose(contract, data, source, inputs, route):
    obs, terms, times, rest = data
    scale = float(obs[source].mean())
    units = discovery_systems._Term(f"({source}/{scale})", obs[source] / scale)
    hints = [
        {
            "requirement_id": "construction_hint",
            "kind": "path",
            "source": u,
            "target": source,
        }
        for u in inputs
    ]
    return discovery_systems._build(
        contract | {"required_paths": contract["required_paths"] + hints},
        obs,
        terms | {source: units},
        times,
        rest,
        route,
        0,
        "zero",
        False,
    )


def _alternatives(contract, rows, parsed, requests, data, trace):
    names = sorted(contract["targets"])
    truth = solver._targets(parsed, names)
    scale = np.maximum(truth.std(axis=1), 1e-8)
    for source in sorted({p["source"] for p in requests}):
        found = False
        for i, inputs in enumerate(_supports(contract, source)):
            if i == 1 and found:
                break
            for route in ("direct", "filtered"):
                attempt = {
                    "source": source,
                    "additional_inputs": inputs,
                    "route": route,
                }
                trace.append(attempt)
                spec = _propose(contract, data, source, inputs, route)
                if spec is None:
                    attempt["reasons"] = ["no proxy solution"]
                    continue
                audit = common_construction.preflight(contract, spec, rows)
                if audit["reasons"]:
                    attempt["reasons"] = audit["reasons"]
                    continue
                paths = _eligible(contract, spec, rows, requests)
                if not any(p["upstream"] == source for p in paths):
                    attempt["reasons"] = ["no isolated path with private upstream fit"]
                    continue
                score = common_construction._initial_score(
                    spec, parsed, names, truth, scale
                )
                if score is None or not np.isfinite(score):
                    attempt["reasons"] = ["nonfinite start"]
                    continue
                attempt.update(initial_nmse=score, reasons=[])
                found = True
                spec = spec | {"initial_nmse": score}
                # Prefer a simpler graph and break ties by the ordinary screen.
                rank = (
                    len(inputs),
                    len(spec["graph"]["initializers"]),
                    score,
                    content_hash(spec["formula"]),
                )
                yield rank, {"spec": spec, "preflight": audit}, paths, attempt


def reserve(contract: dict, rows: list[dict], limit: int, pool: dict) -> dict:
    """Return the ordinary pool with at most its final slot reassigned.

    Input pool must have been built on the same training rows and contract.
    A selected index is zero-based. The extra metadata is diagnostic only.
    """
    if type(limit) is not int or limit < 1 or len(pool["shortlist"]) > limit:
        raise ValueError("Expected a positive limit covering the original shortlist")
    rows = sorted(rows, key=lambda r: r["trajectory_id"])
    parsed = solver._rows(rows, "train")
    report = {"status": "not_applicable", "paths": [], "selected": None, "attempts": []}
    result = pool | {"reservation": report}
    if contract.get("mode") != "system" or contract.get("balance"):
        return result
    targets = set(contract["targets"])
    paths = [
        p
        for p in contract["required_paths"]
        if p["kind"] == "delayed_path" and {p["source"], p["target"]} <= targets
    ]
    if not paths:
        return result
    report["status"] = "unavailable"
    first = parsed[0]
    data = discovery_systems._calibrate(
        parsed, sorted(first.targets | first.inputs | first.auxiliaries)
    )
    obs, terms = data[:2]
    requests = [
        p for p in paths if p["source"] in terms and obs[p["source"]].min() >= 0
    ]
    if not requests:
        report["reason"] = "no varying nonnegative source with a positive scale"
        return result
    shortlist = list(pool["shortlist"])
    for i, entry in enumerate(shortlist):
        existing = _eligible(contract, entry["spec"], rows, requests)
        if existing:
            report.update(status="already_covered", paths=existing, selected=i)
            return result
    choice = min(
        _alternatives(contract, rows, parsed, requests, data, report["attempts"]),
        default=None,
        key=lambda option: option[0],
    )
    if choice is None:
        report["reason"] = "no admissible isolated delay"
        return result
    _, entry, matches, selected = choice
    counts = deepcopy(pool["counts"])
    if len(shortlist) == limit:
        displaced = shortlist.pop()["spec"]
        report["displaced"] = content_hash(displaced)
        counts[common_construction._group(displaced)]["selected for fit"] -= 1
    report.update(
        status="reserved", paths=matches, selected=len(shortlist), support=selected
    )
    shortlist.append(entry)
    # Keep the reservation's search effort separate from ordinary groups.
    # A width-zero support can share a group label with a richer support.
    counts["required delay reservation"] = {
        "generated": len(report["attempts"]),
        "screened": sum(not r["reasons"] for r in report["attempts"]),
        "selected for fit": 1,
    }
    return result | {"shortlist": shortlist, "counts": counts}


def generate(contract: dict, rows: list[dict], limit: int) -> dict:
    """Generate a common shortlist and reserve at most one ordinary fit slot."""
    return reserve(
        contract, rows, limit, common_construction.generate(contract, rows, limit)
    )
