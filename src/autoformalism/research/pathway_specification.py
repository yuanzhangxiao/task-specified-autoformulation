"""Propose changes to individual input clauses and audit their fitted alternatives."""

from __future__ import annotations


def revise(
    rules: dict[str, str], probes: list[dict], endpoints: dict[str, str] | None = None
) -> list[dict]:
    """Amend a ban only on a contradiction. Keep weaker suggestions separate.

    Operates on a complete panel of paired driver/output probes. The endpoint
    identifies the disputed relationship, with no assumption about its truth.
    A generic input obligation is existential over all observed outputs.
    """
    rows = []
    for driver, original in rules.items():
        if original not in {"required", "forbidden"}:
            raise ValueError("Expected a binary input clause")
        endpoint = (endpoints or {}).get(driver)
        entries = [
            p
            for p in probes
            if p["driver"] == driver and (endpoint is None or p["target"] == endpoint)
        ]
        if not entries:
            raise ValueError("Expected any output or one specified endpoint")
        proven = [
            e["target"] for e in entries if "independent" in e["evidence"]["excluded"]
        ]
        status = {e["decision"]["forecast_status"] for e in entries}
        if proven:
            suggestion, confidence = "required", "conditional_deduction"
        elif "support_response" in status:
            suggestion, confidence = "required", "numerical_support"
        elif status == {"prefer_omission"}:
            suggestion, confidence = "forbidden", "numerical_support"
        else:
            suggestion, confidence = None, "unresolved"
        rows.append(
            {
                "input": driver,
                "endpoint": endpoint,
                "original": original,
                "proposed": "required" if proven else original,
                "action": (
                    "replace_prohibition" if original == "forbidden" else "support"
                )
                if proven
                else "defer",
                "witness_targets": proven,
                "confidence": confidence,
                "if_forced_to_choose": suggestion,
            }
        )
    return rows


def audit_probe(entry: dict, names: list[str], aliases: dict) -> dict:
    """Keep every fitted vector, with a separate check of the proposed explanation."""
    decision = entry["decision"]
    checks, vectors = {}, {}
    for family, record in entry["alternatives"].items():
        vectors[family] = record["all"]
        checks[family] = record["witness_checks"]
    preferred = decision["preferred"]
    return {
        "target": aliases[entry["target"]],
        "input": aliases[entry["driver"]],
        "signal_order": ["1"] + [aliases[n] for n in names],
        "initial": {"output": "observed", "z": 0},
        "relaxations": {
            "forbid_response": "require_response"
            if "independent" in entry["evidence"]["excluded"]
            else None,
            "only_current_value": "allow_history"
            if "current_only" in entry["evidence"]["excluded"]
            else None,
            "drop_uniform_order": decision["revise_direction"],
            "scalar": decision["revise_scalar"],
        },
        "vectors": vectors,
        "contrasts": checks,
        "scores": {k: v["omitted_nmse"] for k, v in entry["alternatives"].items()},
        "evidence": entry["evidence"],
        "decision": decision,
        "supported_contrasts": [
            f
            for f in preferred
            if checks[f]
            and all(c["same_sign"] and c["within_bound"] for c in checks[f])
        ],
    }
