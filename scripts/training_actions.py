"""Route a training decision without turning a failed fit into a proof.

The controller sees only the trainer's per-equation records, the interpretation
screen and schedule opportunities. It has no access to omitted outcomes.
"""

from __future__ import annotations

from math import isfinite

PROTOCOL = "training-actions-1"

# Machine-readable dispatch keys are stable across tasks. Actions represent
# the next permissible step, never an extension of a spent fitting budget.
ACTIONS = {
    "selected": "evaluate_locked_model",
    "model_data_incompatible": "revise_equations_or_initialization",
    "insufficient_data": "request_informative_comparison",
    "numerically_unresolved": "recover_same_equations",
    "specification_conflict": "review_interpretation_and_data",
    "structure_rejected": "repair_structure",
    "empirical_mismatch": "compare_revision_with_unchanged_refit",
    "feature_warning": "review_feature_tolerance",
    "trial_rejected": "keep_previous_candidate",
    "unsupported": "review_search_scope",
    "eligible": "retain_for_selection",
}


def _route(kind: str, scope: str, basis: str, **extra) -> dict:
    return {
        "status": kind,
        "scope": scope,
        "evidence": basis,
        "action": ACTIONS[kind],
        **extra,
    }


def _numerical_step(row: dict) -> str:
    if row["nmse"] is None:
        return "verify_resolution_and_replay"
    if not row["numerical_agreement"]:
        return "check_independent_starts_and_protected_losses"
    return "verify_sensitivity"


def candidate(row: dict) -> dict:
    """Keep pointwise impossibility independent of the pooled objective."""
    proof = row["structural_error"]
    if (
        proof["training_only"] is not True
        or type(proof["mean_excluded"]) is not bool
        or type(proof["pointwise_excluded"]) is not bool
        or type(row["numerical_agreement"]) is not bool
        or (row["nmse"] is not None and (not isfinite(row["nmse"]) or row["nmse"] < 0))
        or any(
            not isfinite(proof[k]) or proof[k] < 0
            for k in ("mean_limit", "training_nmse_lower_bound")
        )
    ):
        raise ValueError("Invalid training evidence")
    # The exact bound is compared before rounding down in structural_error.
    floor = proof["training_nmse_lower_bound"]
    if (floor > proof["mean_limit"] and not proof["mean_excluded"]) or (
        proof["mean_excluded"]
        and (
            proof["status"] not in ("partial", "complete")
            or floor < proof["mean_limit"]
        )
    ):
        raise ValueError("Inconsistent training bound")
    audit = row.get("audit", {}).get("reasons", [])
    data = {
        "id": row["id"],
        "training_nmse": row["nmse"],
        "mean_lower_bound": floor,
        "mean_limit": proof["mean_limit"],
        "local_exclusion": proof["pointwise_excluded"],
        "fit_action": row["action"],
        "witnesses": proof.get("witnesses", {}),
        "bound_status": proof["status"],
        "retry": row.get("recovery"),
        "retry_reason": row.get("retry_reason"),
        "numerical_agreement": row["numerical_agreement"],
        "information": row["information"],
        "reasons": sorted({*row["admission"], *row["reasons"], *audit}),
    }
    action = row["action"]
    if proof["mean_excluded"]:
        return _route(
            "model_data_incompatible", "equation_family", "pooled_lower_bound", **data
        )
    if action in ("repair_path", "repair_structure"):
        return _route("structure_rejected", "candidate", "structural_check", **data)
    if action == "insufficient_excitation":
        return _route(
            "insufficient_data",
            "comparison",
            "required_contrast_unavailable",
            drivers=sorted(row["reasons"]),
            **data,
        )
    if action not in {
        "continue_fit",
        "check_numerics",
        "review_equations",
        "review_input",
        "review_constraints",
        "review_fit",
        "retain",
    }:
        raise ValueError("Unknown fit action")
    if (
        action in {"continue_fit", "check_numerics"}
        or not row["numerical_agreement"]
        or row["information"] == "unresolved"
        or row["nmse"] is None
    ):
        return _route(
            "numerically_unresolved",
            "fit",
            "numerical_checks",
            diagnostic=_numerical_step(row),
            **data,
        )
    if (
        action == "review_equations"
        and row["nmse"] <= proof["mean_limit"]
        and row["admission"] == [action]
        and row["reasons"] == ["repeated same-sign feature error"]
        and "audit" not in row
    ):
        return _route("feature_warning", "fit", "recurring_extremum_error", **data)
    if action != "retain" or row["admission"] or row["nmse"] > proof["mean_limit"]:
        return _route("empirical_mismatch", "fit", "failed_fit_checks", **data)
    if audit:
        return _route("trial_rejected", "fit", "revision_audit_failed", **data)
    return _route("eligible", "fit", "passed_admission", **data)


def _request(blockers: dict) -> list[dict]:
    """Suggest the missing evidence without prescribing an intervention value."""
    descriptions = {
        "constant": "Obtain variation in the required input.",
        "unexcited": "Obtain a trajectory with a nonzero input.",
        "no_match": "Obtain a control matched on initial observations, covariates "
        "and the other input schedules.",
        "insufficient_signal": "Check measurement precision and repeat the comparison "
        "with an informative signal.",
    }
    return [
        {"driver": u, "reason": why, "request": descriptions[why]}
        for u, why in sorted(blockers.items())
    ]


def decide(decision: dict, *, schedule: dict | None = None) -> dict:
    """Issue one operational priority and preserve the independent branch findings."""
    if decision["status"] not in {"abstained", "selected"}:
        raise ValueError("Expected a final training decision")
    selected = decision["status"] == "selected"
    reason = decision.get("reason")
    if selected and reason is not None:
        raise ValueError("Selected model with abstention reason")
    rows = [
        r
        for branch in decision.get("branches", [])
        for r in (branch["parent"], *branch["trials"])
    ]
    records = {r["id"]: candidate(r) for r in rows}
    if len(rows) != len(records):
        raise ValueError("Duplicate candidate ID")
    allowed = {
        "protocol": PROTOCOL,
        "candidates": records,
        "additional_search_calls": 0,
        "change_specification": False,
    }
    blocked = decision.get("input_opportunities", {}).get("blockers", {})
    if schedule is not None:
        if (
            "input_opportunities" in decision
            and schedule != decision["input_opportunities"]
        ):
            raise ValueError("Changed input opportunities")
        blocked = schedule["blockers"]
    if decision.get("screen") == "conflict":
        if selected or reason != "review_specification_or_data":
            raise ValueError("Inconsistent specification conflict")
        return allowed | _route(
            "specification_conflict",
            "interpreted_requirements",
            "conditional_conflict",
            reasons=decision["screen_reasons"],
        )
    if reason in {
        "unsupported_interpretation",
        "unsupported_target_domain",
        "unsupported_preparation",
    }:
        return allowed | _route("unsupported", "implementation", reason)
    if reason == "insufficient_input_evidence" and not blocked:
        raise ValueError("Missing schedule evidence for abstention")
    for item in records.values():
        if item["status"] == "insufficient_data":
            blocked = dict(blocked)
            for driver in item["drivers"]:
                blocked.setdefault(driver, "insufficient_signal")
    if blocked:
        if selected:
            raise ValueError("Selected despite insufficient data")
        return allowed | _route(
            "insufficient_data",
            "comparison",
            "required_comparison_missing",
            requests=_request(blocked),
        )
    if selected:
        key = decision["id"]
        if records.get(key, {}).get("status") != "eligible":
            raise ValueError("Selected model failed admission")
        return allowed | _route("selected", "fit", "passed_admission", selected=key)
    if reason == "no_eligible_graph" and not rows:
        return allowed | _route("unsupported", "searched_graphs", reason)
    if reason != "no_eligible_fit" or not rows:
        raise ValueError("Missing reason or fit evidence")
    if all(v["status"] == "model_data_incompatible" for v in records.values()):
        return allowed | _route(
            "model_data_incompatible",
            "examined_families",
            "pooled_lower_bounds",
            focus=sorted(records),
        )
    # A settled parent's feature warning merits separate assessment. A failed
    # child or an unsettled sibling cannot erase it or authorize a forecast.
    for kind in (
        "feature_warning",
        "numerically_unresolved",
        "empirical_mismatch",
        "structure_rejected",
        "trial_rejected",
    ):
        ids = sorted(k for k, v in records.items() if v["status"] == kind)
        if ids:
            return allowed | _route(
                kind, "candidate_set", "candidate_records", focus=ids
            )
    raise ValueError("Abstention with no supported next action")
