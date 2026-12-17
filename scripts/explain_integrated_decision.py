"""Attach conditional interpretations to Orion's locked forecast decisions."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research import specification_revision as clauses
from autoformalism.research.freeze_contract import _witness
from scripts import audit_integrated_contrasts


def _inputs(contract: dict, screen: dict) -> dict:
    """Identify which response requirements have an independent training witness."""
    required = set(contract.get("required_inputs", []))
    required.update(p["source"] for p in contract.get("required_paths", []))
    forbidden = set(contract.get("forbidden_inputs", []))
    if contract.get("mode") == "isolated":
        local = contract["isolated_store"]["inflow"]
        required.add(local)
        forbidden.update(set(contract["external_inputs"]) - {local})
    paths = screen["evidence"].get("pathways", {})
    results = {}
    for u in sorted(contract["external_inputs"]):
        exclusions = {}
        for y, ev in paths.get(u, {}).items():
            for kind, w in ev["excluded"].items():
                if kind in (clauses.NONE, clauses.NOW):
                    exclusions.setdefault(kind, {})[y] = w
        role = "reference" if u in required else "incomplete"
        if u in forbidden:
            role = "incorrect"
        # These are the existing hypothesis encodings for a required, optional
        # and forbidden response. The names are never used as a verdict.
        evidence = {
            "driver": u,
            "initialization": screen["initialization"],
            "conflict": screen["evidence"].get("premise_conflict"),
            "excluded": exclusions,
        }
        d = clauses.decide(clauses.variants(u)[role], evidence)
        results[u] = d | {
            "declared_use": {
                "reference": "required",
                "incomplete": "optional",
                "incorrect": "forbidden",
            }[role],
            "witnesses": exclusions,
        }
    return results


def explain(root: Path) -> dict:
    """Read a terminal decision. A provisional fit never becomes an export here."""
    decision = sealed_read(root / "decision.json")
    plan = sealed_read(root / "plan.json")
    audit = audit_integrated_contrasts.audit(root)
    if (
        decision["plan"] != plan["artifact_sha256"]
        or audit["decision"] != decision["artifact_sha256"]
        or decision["status"] not in {"selected", "abstained"}
    ):
        raise ValueError("Inconsistent integrated decision")
    selected = decision["status"] == "selected"
    output = {
        "protocol": "conditional-interpretation-1",
        "decision": decision["artifact_sha256"],
        "forecast": decision["status"],
        "status": "conditional_hypothesis" if selected else "abstain",
        "reason": decision.get("reason"),
        "training_nmse": decision.get("nmse"),
        "hypothesis": None,
    }
    if not decision.get("intake"):
        if selected:
            raise ValueError("Missing basis of selected model")
        return output
    intake = sealed_read(root / "intake.json")
    if (
        intake["artifact_sha256"] != decision["intake"]
        or intake["plan"] != decision["plan"]
        or intake["screen"]["status"] != decision["screen"]
    ):
        raise ValueError("Inconsistent intake")
    c, screen = intake["contract"], intake["screen"]
    output.update(
        screen=screen["status"],
        assumptions=screen["assumptions"] + c.get("assumptions", []),
        declared_paths=c.get("required_paths", []),
        forbidden_paths=c.get("forbidden_paths", []),
        reasons=screen["reasons"],
    )
    if screen["status"] == "conflict":
        if selected:
            raise ValueError("Model selected despite specification conflict")
        return output | {"conflict": screen["evidence"]}
    info = _inputs(c, screen)
    output["inputs"] = info
    output["unconfirmed_inputs"] = [
        u for u, d in info.items() if d["confidence"] == "unresolved"
    ]
    if not selected:
        return output
    model = sealed_read(root / "model.json")
    if (
        model["artifact_sha256"] != decision["model"]
        or model["plan"] != decision["plan"]
        or model["contract"] != c
        or model["id"] != decision["id"]
        or model["id"] not in audit["graphs"]
        or model["status"] != "selected"
    ):
        raise ValueError("Selected model is not the locked export")
    spec, fit = model["spec"], model["fit"]
    # These routes describe the fitted hypothesis. They cannot change a judgement.
    output["hypothesis"] = {
        "model": model["artifact_sha256"],
        "id": model["id"],
        "variable_types": spec["graph"]["variable_types"],
        "formula": spec["formula"] | {"parameters": fit["parameters"]},
        "routes": {
            u: {
                y: _witness(fit["effective_sources"], u, y, set()) for y in c["targets"]
            }
            for u in info
        },
        "quantitative_review": audit["graphs"][model["id"]],
    }
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("decisions", type=Path, nargs="+")
    args = cli.parse_args()
    if len({p.name for p in args.decisions}) != len(args.decisions):
        cli.error("Expected distinct run names")
    results = {p.name: explain(p) for p in args.decisions}
    sealed_write(args.out, {"cases": results})
    for name, result in results.items():
        print(name, result["status"], result.get("unconfirmed_inputs", []))
