"""Compare integrated fits to the same observed contrasts as the clause screen."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research import specification_revision as clauses
from autoformalism.staged_topology import content_hash


def compare(pathways: dict, curves: list[dict]) -> list[dict]:
    """Count a shared independence and history witness once per measurement."""
    unique = {}
    for driver, targets in sorted(pathways.items()):
        for target, evidence in sorted(targets.items()):
            exclusions = {
                kind: {target: witness}
                for kind, witness in evidence["excluded"].items()
                if kind in {clauses.NONE, clauses.NOW}
            }
            packet = {"driver": driver, "excluded": exclusions}
            for check in clauses.audit_predictions(packet, curves):
                key = driver, target, tuple(check["events"]), check["time"]
                reading = check.pop("excluded")
                if key not in unique:
                    unique[key] = check | {"exclusions": []}
                unique[key]["exclusions"].append(reading)
    return list(unique.values())


def _support(contract: dict, paths: dict) -> dict:
    """Separate declared input roles from conditional evidence for a response."""
    summary = {}
    for u in sorted(contract["external_inputs"]):
        observed = sorted(
            y
            for y, item in paths.get(u, {}).items()
            if clauses.NONE in item["excluded"]
        )
        targets = sorted(
            {
                p["target"]
                for p in contract.get("required_paths", [])
                if p["source"] == u and p["target"] in contract["targets"]
            }
        )
        summary[u] = {
            "required": u in contract.get("required_inputs", []) or bool(targets),
            "declared_targets": targets,
            "observed_response_targets": observed,
            "unconfirmed_declared_targets": sorted(set(targets) - set(observed)),
            "response_evidence": "conditional" if observed else "unresolved",
        }
    return summary


def audit(root: Path) -> dict:
    """Read only terminal records. No scores feed back into model selection."""
    decision = sealed_read(root / "decision.json")
    if not decision["training_only"] or decision["specification_changed"]:
        raise ValueError("Expected an unchanged training task")
    result = {
        "protocol": "integrated-contrast-audit-1",
        "decision": decision["artifact_sha256"],
        "selected": decision.get("id"),
        "review_only": True,
        "graphs": {},
    }
    if not decision["fits"]:
        return result | {"reason": decision["reason"]}
    intake = sealed_read(root / "intake.json")
    if (
        intake["artifact_sha256"] != decision["intake"]
        or intake["plan"] != decision["plan"]
    ):
        raise ValueError("Inconsistent training intake")
    paths = intake["screen"]["evidence"]["pathways"]
    result["input_evidence"] = _support(intake["contract"], paths)
    for branch in decision["branches"]:
        for row in [branch["parent"], *branch["trials"]]:
            label = row["id"]
            if not re.fullmatch(r"p[0-9]{2}(-r[0-9]{2})?", label):
                raise ValueError("Invalid graph identifier")
            record = sealed_read(root / "fits" / f"{label}.json")["result"]
            retry = sealed_read(root / "recovery" / f"{label}.json")["result"]
            if (
                content_hash(record) != row["original_sha256"]
                or content_hash(retry) != row["recovery_sha256"]
                or retry["parent_sha256"] != row["original_sha256"]
            ):
                raise ValueError("Changed fit or continuation")
            fit = retry["result"] if retry["status"] == "recovered" else record
            checks = compare(paths, fit["curves"]) if fit["curves"] else []
            matched = sum(
                w["same_direction"] and w["within_contrast_tolerance"] for w in checks
            )
            result["graphs"][label] = {
                "action": row["action"],
                "assessed": len(checks),
                "direction_matched": sum(w["same_direction"] for w in checks),
                "matched": matched,
                "status": (
                    "no_forecast"
                    if not fit["curves"]
                    else "no_witness"
                    if not checks
                    else "matched"
                    if matched == len(checks)
                    else "missed"
                ),
                "contrasts": checks,
            }
    if len(result["graphs"]) != decision["fits"]:
        raise ValueError("Incomplete contrast audit")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
