"""Allocate a fixed training-only shortlist across ordinary and isolated paths."""

from __future__ import annotations

import numpy as np

from autoformalism.research import (
    blind_pathways,
    blind_transfer,
    common_construction,
    discovery_systems,
    fitting_input_support,
    integrated_specification,
    transfer_design,
    transfer_recovery,
)
from autoformalism.research import trajectory_function_fitting as solver
from autoformalism.research.freeze_contract import _witness
from autoformalism.staged_topology import content_hash


def forbidden_uses(contract: dict, spec: dict) -> list[str]:
    """Reject even a zero-gain edge or a time-zero reading of a banned input."""
    forbidden = set(contract.get("forbidden_inputs", ()))
    if contract.get("mode") == "isolated":
        local = contract["isolated_store"]["inflow"]
        forbidden.update(set(contract.get("external_inputs", ())) - {local})
    graph = spec["graph"]
    edges = {y: set(names) for y, names in graph["sources"].items()}
    for y, rule in graph["initializers"].items():
        dependencies = edges.setdefault(y, set())
        dependencies.update(rule.get("public_initials", ()))
        if "channel" in rule:
            dependencies.add(rule["channel"])
    violations = {n for terms in edges.values() for n in terms if n in forbidden}
    violations.update(
        u
        for u, y in integrated_specification.forbidden_paths(contract)
        if _witness(edges, u, y, set())
    )
    return sorted(violations)


def _hypotheses(contract: dict, train: list[dict], sources: set[str]) -> list[dict]:
    """Suggest possible driver routes. A response alone cannot prove a direct edge."""
    declared = {(p["source"], p["target"]) for p in contract["required_paths"]}
    pairs = sorted(
        (d, s)
        for d in contract.get("required_inputs", [])
        for s in sources
        if (d, s) not in declared
    )
    if not pairs:
        return []
    evidence = blind_pathways.diagnose(
        train,
        initialization=contract.get("initialization_mode", ""),
        tolerance=blind_pathways.POLICY["relative_point_error"],
    )
    return [
        {"driver": d, "source": s, "witness": proof}
        for d, s in pairs
        if (proof := evidence[d][s]["excluded"].get("independent"))
    ]


def _admit(contract: dict, train: list[dict], spec: dict, requests: dict) -> dict:
    """Check the unmodified contract, exact memory binding and private source."""
    if forbidden_uses(contract, spec):
        return {"reasons": ["forbidden input"]}
    audit = common_construction.preflight(contract, spec, train)
    if audit["reasons"]:
        return {"reasons": audit["reasons"]}
    support = fitting_input_support.analyze_support(contract, spec, train)
    if support["missing_inputs"] or support["missing"]:
        return {"reasons": ["missing required input or path"]}
    free = spec["formula"]["parameters"].keys() - support["fixed"].keys()
    bindings = {
        m: requests.get(a["requirement_id"])
        for a in spec["evidence"]["assignments"]
        for m in a["memory_states"]
    }
    matches = [
        p
        for p in transfer_design.inventory(contract, spec, free)
        if bindings.get(p["memory"]) == (p["upstream"], p["downstream"])
        and transfer_recovery._private(spec, p["upstream"]) & free
    ]
    if not matches:
        return {"reasons": ["no isolated delayed path with private source"]}
    return {"reasons": [], "paths": matches}


def _minimal(contract: dict, train: list[dict], rows: list, log: list) -> dict | None:
    """Try required paths first. Allow one further support from isolated contrasts."""
    if contract["mode"] != "system" or contract.get("balance"):
        return None
    paths = contract["required_paths"]
    targets = sorted(contract["targets"])
    requests = {
        p["requirement_id"]: (p["source"], p["target"])
        for p in paths
        if p["kind"] == "delayed_path"
        and p["source"] in targets
        and p["target"] in targets
        and contract["target_domains"][p["source"]] in {"nonnegative", "positive"}
    }
    if not requests:
        return None
    names = sorted(rows[0].targets | rows[0].inputs | rows[0].auxiliaries)
    obs, terms, times, rest = discovery_systems._calibrate(rows, names)
    sources = set()
    for s, _ in requests.values():
        if s in terms and obs[s].min() >= 0:
            scale = float(obs[s].mean())
            terms[s] = discovery_systems._Term(f"({s}/{scale})", obs[s] / scale)
            sources.add(s)
    if not sources:
        return None
    truth = solver._targets(rows, targets)
    scales = np.maximum(truth.std(axis=1), 1e-8)
    for supplemental in (False, True):
        hints = _hypotheses(contract, train, sources) if supplemental else []
        if supplemental and not hints:
            break
        # This local binding only instructs the builder where to put a term.
        # The original contract governs all admission decisions.
        bindings = [
            {
                "source": h["driver"],
                "target": h["source"],
                "kind": "path",
                "requirement_id": f"hypothesis_{i}",
            }
            for i, h in enumerate(hints)
        ]
        proposal = contract | {"required_paths": paths + bindings}
        for route in ("direct", "filtered"):
            record = {"route": route, "hypotheses": hints}
            log.append(record)
            spec = discovery_systems._build(
                proposal, obs, terms, times, rest, route, 0, "zero", False
            )
            if not spec:
                record["reasons"] = ["no proxy solution"]
                continue
            record.update(_admit(contract, train, spec, requests))
            if record["reasons"]:
                continue
            score = common_construction._initial_score(
                spec, rows, targets, truth, scales
            )
            if score is None or not np.isfinite(score):
                record["reasons"] = ["nonfinite start"]
                continue
            return spec | {"initial_nmse": score}
    return None


def generate(contract: dict, train: list[dict], limit: int) -> dict:
    """Preserve ordinary ordering after at most one reserved delayed-path slot."""
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive candidate limit")
    rows = solver._rows(train, "train")
    train = sorted(train, key=lambda r: r["trajectory_id"])
    rows.sort(key=lambda r: r.trajectory_id)
    # The paired balance library has six outlet laws for each of two stores.
    # Rank distinct measured outlet laws before repeating one, inside the cap.
    balance = bool(contract.get("balance"))
    restricted = contract.get("forbidden_inputs") or contract.get("forbidden_paths")
    screens = max(limit, 24) if restricted else limit
    pool = common_construction.generate(contract, train, 36 if balance else screens)
    ordinary = [r["spec"] for r in pool["shortlist"]]
    if balance:
        ordinary = blind_transfer._rank(ordinary, diverse=True)
    attempts: list[dict] = []
    minimal = _minimal(contract, train, rows, attempts)
    candidates, provenance, excluded = [], [], []
    seen = set()
    for spec in ([minimal] if minimal else []) + ordinary:
        if banned := forbidden_uses(contract, spec):
            excluded.append({"spec_sha256": content_hash(spec), "inputs": banned})
            continue
        key = transfer_recovery.structure(
            {"graph": spec["graph"], "formula": spec["formula"]}
        )
        if key in seen:
            continue
        seen.add(key)
        candidates.append(spec)
        origin = "diverse_outlet" if balance else "common"
        extra = {}
        if spec is minimal:
            origin = "isolated_delay"
            extra = attempts[-1]
        provenance.append({"origin": origin, "spec_sha256": content_hash(spec)} | extra)
        if len(candidates) == limit:
            break
    return {
        "candidates": candidates,
        "provenance": provenance,
        "minimal_attempts": attempts,
        "forbidden_exclusions": excluded,
        "ordinary_screened": len(ordinary),
    }
