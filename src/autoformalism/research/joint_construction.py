"""Connect evidence to joint construction without modifying the public contract."""

from __future__ import annotations

from autoformalism.research import (
    common_admission,
    integrated_roster,
    revision_rehearsal,
    specification_revision,
)
from autoformalism.research.freeze_contract import _witness
from autoformalism.staged_topology import content_hash


def requests(contract: dict, rows: list[dict], screen: dict) -> dict:
    """Bind only identified response endpoints, without asserting direct edges."""
    if screen["status"] == "conflict":
        raise ValueError("Review conflicting specification before proposing graphs")
    plan = revision_rehearsal.diagnose(contract, rows)
    expected = sorted(
        [u, y]
        for u, targets in screen["evidence"]["pathways"].items()
        for y, proof in targets.items()
        if specification_revision.NONE in proof["excluded"]
    )
    if plan["required"] != expected or plan["blockers"]:
        raise ValueError("Inconsistent preparation or response evidence")
    return plan


def generate(plan: dict, train: list[dict], limit: int) -> dict:
    """One delayed slot at most. Otherwise permit one nested, tentative edit."""
    c = plan["original"]
    guided = plan["revised"]
    batch = integrated_roster.generate(guided, train, limit)
    candidates, meta = batch["candidates"], batch["provenance"]
    reserved = any(p["origin"] == "isolated_delay" for p in meta)
    if limit > 1 and candidates and not reserved and plan["suggestions"]:
        trial = revision_rehearsal._alternative(plan, candidates[0], train)
        if trial and not integrated_roster.forbidden_uses(c, trial["spec"]):
            child = trial["spec"]
            if child not in candidates:
                candidates[limit - 1 :] = [child]
                meta[limit - 1 :] = [
                    {
                        "origin": "tentative_response",
                        "spec_sha256": content_hash(child),
                        "contrast": trial["tentative"],
                    }
                ]
    # Keep deficient parents as repair seeds. Only the mechanism-complete
    # *fitted* graphs may qualify for export, including after any child edit.
    for candidate, record in zip(candidates, meta, strict=True):
        record["missing_effects"] = revision_rehearsal.conflicts(
            plan, candidate["graph"]["sources"]
        )
    return batch | {
        "response_obligations": plan["required"],
        "additional_search_paths": guided["required_paths"][len(c["required_paths"]) :],
        "unconfirmed_inputs": plan["open_inputs"],
    }


def check(plan: dict, spec: dict, rows: list[dict], result: dict) -> list[str]:
    """A necessary effect must be active. The 1% tolerance is not a fit gate."""
    required = plan["required"]
    if not required:
        return []
    fit = result["fit"]
    edges = fit["effective_sources"]
    issues = revision_rehearsal.conflicts(plan, edges)
    drivers = sorted({u for u, _ in required})
    responses = common_admission.qualify(
        plan["original"] | {"required_inputs": drivers},
        spec,
        fit,
        rows,
        {"curves": result["curves"]},
    )
    issues.extend(responses["reasons"])
    dynamic = {
        y for y, k in spec["graph"]["variable_types"].items() if k == "differential"
    }
    for u, y in required:
        input_report = responses["inputs"][u]
        test = input_report.get("sensitivity", {}).get("targets", {}).get(y, {})
        if not test.get("resolved"):
            issues.append(f"unresolved fitted response {u} -> {y}")
        if (
            y in plan["evidence"][u]["excluded"].get(specification_revision.NOW, {})
            and y not in dynamic
            and (not dynamic or not _witness(edges, u, y, dynamic))
        ):
            issues.append(f"unrepresented history {u} -> {y}")
    return sorted(set(issues))
