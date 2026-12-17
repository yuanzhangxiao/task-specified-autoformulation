"""Conditional checks of explicit public requirements before graph generation.

These checks preserve the contract. An incompatible observation can challenge
the data or a modeling premise as well as the interpretation of the text.
"""

from __future__ import annotations

import numpy as np

from autoformalism.research import blind_pathways, blind_transfer, isolated_store
from autoformalism.research import specification_revision as clauses
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.freeze_contract import _witness
from autoformalism.search.topology_compatibility import CompleteTrajectory


def _names(contract: dict, key: str, available: set[str]) -> set[str]:
    values = contract.get(key, [])
    if (
        not isinstance(values, list)
        or any(not isinstance(n, str) or n not in available for n in values)
        or len(values) != len(set(values))
    ):
        raise ValueError(f"Invalid channel declarations in {key}")
    return set(values)


def _obligations(contract: dict, row: CompleteTrajectory) -> tuple[set[str], set[str]]:
    """Only a global input ban or an explicit isolated role forbids all effects."""
    inputs = set(row.inputs)
    for key, group in (
        ("targets", row.targets),
        ("external_inputs", row.inputs),
        ("auxiliaries", row.auxiliaries),
        ("fixed_covariates", row.covariates),
    ):
        if key in contract and _names(contract, key, set(group)) != set(group):
            raise ValueError(f"Contract and training channels differ in {key}")
    required = _names(contract, "required_inputs", inputs)
    paths = contract.get("required_paths", [])
    if not isinstance(paths, list) or any(
        not isinstance(p, dict) or not isinstance(p.get("source"), str) for p in paths
    ):
        raise ValueError("Invalid required paths")
    required.update(p["source"] for p in paths if p["source"] in inputs)
    forbidden = _names(contract, "forbidden_inputs", inputs)
    if contract.get("mode") == "isolated":
        local = contract["isolated_store"]["inflow"]
        forbidden.update(inputs - {local})
        required.add(local)
    return required, forbidden


def forbidden_paths(contract: dict) -> set[tuple[str, str]]:
    """Read explicit endpoint restrictions, each excluding all directed paths."""
    items = contract.get("forbidden_paths", [])
    if not isinstance(items, list):
        raise ValueError("Invalid forbidden paths")
    result = set()
    for item in items:
        if (
            not isinstance(item, dict)
            or set(item) != {"source", "target"}
            or item["source"] not in contract["external_inputs"]
            or item["target"] not in contract["targets"]
        ):
            raise ValueError("Invalid forbidden path")
        result.add((item["source"], item["target"]))
    if len(result) != len(items):
        raise ValueError("Duplicate forbidden path")
    return result


def _contradictions(contract: dict, banned: set, required: set) -> list[str]:
    """A generic use obligation can be satisfied by any permitted target."""
    if not banned:
        return []
    edges = {}
    for path in contract.get("required_paths", []):
        edges.setdefault(path["target"], []).append(path["source"])
    conflicts = {u for u, y in banned if _witness(edges, u, y, set())}
    conflicts.update(
        u for u in required if all((u, y) in banned for y in contract["targets"])
    )
    return sorted(conflicts)


def _prefix_witness(
    events: list[CompleteTrajectory], conflict: dict, tolerance: float
) -> dict:
    """Report the common-preparation conflict independently of disputed clauses."""
    by_id = {r.trajectory_id: r for r in events}
    target = conflict["target"]
    a, b = (by_id[i] for i in conflict["events"])
    index = a.time.index(conflict["time"])
    x, y = a.targets[target][index], b.targets[target][index]
    sd = float(np.std(np.concatenate([r.targets[target] for r in events])))
    return conflict | {
        "observed": [x, y],
        "error_bound": abs(x - y) / 2,
        "tolerance": tolerance * sd,
    }


def assess(contract: dict, train: list[dict]) -> dict:
    """Report a conditional conflict, a limited clear screen or unresolved data.

    The optional forbidden_inputs list excludes *any* influence of those inputs.
    A missing obligation, the sign of a local term and an explicit delay are
    never interpreted as claims about the total response to an intervention.
    """
    events = sorted(solver._rows(train, "train"), key=lambda r: r.trajectory_id)
    required, forbidden = _obligations(contract, events[0])
    endpoints = forbidden_paths(contract)
    init = contract.get("initialization_mode")
    ratio = blind_pathways.POLICY["relative_point_error"]
    assumptions = [
        "Common deterministic causal preparation given identical initial data",
        "Exact supplied histories with common piecewise-linear interpolation",
        "Point allowance in pooled training SDs is a sensitivity setting",
    ]
    evidence = {
        "required_and_forbidden": sorted(required & forbidden),
        "inconsistent_endpoints": _contradictions(contract, endpoints, required),
        "premise_conflict": None,
        "forbidden_responses": [],
        "pathways": {},
        "local_ceiling": None,
    }
    report = {
        "status": "unresolved",
        "reasons": [],
        "assumptions": assumptions,
        "initialization": init,
        "relative_point_allowance": ratio,
        "evidence": evidence,
        "contract_changed": False,
    }
    if required & forbidden or evidence["inconsistent_endpoints"]:
        return report | {"status": "conflict", "reasons": ["conflicting_input_roles"]}
    if init not in clauses.SHARED:
        return report | {"reasons": ["unsupported_preparation"]}
    if not events[0].targets:
        return report | {"reasons": ["no_observed_targets"]}

    paths = blind_pathways.diagnose(train, initialization=init, tolerance=ratio)
    evidence["pathways"] = paths
    # The prefix check is shared across all driver and target probes.
    if paths:
        conflict = paths[min(paths)][min(events[0].targets)]["conflict"]
    else:
        errors = {
            target: ratio
            * float(np.std(np.concatenate([r.targets[target] for r in events])))
            for target in events[0].targets
        }
        conflict = clauses._prefix_conflict(events, errors)
    if conflict:
        evidence["premise_conflict"] = _prefix_witness(events, conflict, ratio)
        return report | {
            "status": "conflict",
            "reasons": ["identical_history_conflict"],
        }
    responses = [
        {"input": driver, "target": target}
        for driver, entries in paths.items()
        for target, probe in entries.items()
        if clauses.NONE in probe["excluded"]
    ]
    banned = [
        r
        for r in responses
        if r["input"] in forbidden or (r["input"], r["target"]) in endpoints
    ]
    if banned:
        evidence["forbidden_responses"] = banned
        report["reasons"].append("forbidden_input_response")

    if contract.get("mode") == "isolated":
        store = isolated_store._bind(contract, events)
        assumptions.append(
            "Exact initial level and constant area, local supply only, "
            "nonnegative discharge"
        )
        if any(
            x != events[0].targets[store.level][0]
            for r in events
            for x in r.targets[store.level]
        ):
            bound = blind_transfer._ceiling(store, events)
            evidence["local_ceiling"] = bound
            if bound["exceeding_events"][str(ratio)]:
                report["reasons"].append("local_storage_ceiling_exceeded")

    if report["reasons"]:
        return report | {"status": "conflict"}
    if not responses and evidence["local_ceiling"] is None:
        return report | {"reasons": ["no_identifying_contrast"]}
    return report | {"status": "clear"}
