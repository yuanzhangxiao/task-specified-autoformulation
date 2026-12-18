"""Turn matched training probes into bounded, deterministic proposer feedback.

Nothing in this module chooses coefficients, changes the task, edits an
equation, approves a forecast or diagnoses structural impossibility.
"""

from __future__ import annotations


def _group(label: str) -> str:
    """Separate single-event levels from matched-pair guards."""
    parts = label.split("/")
    return "levels" if len(parts) == 3 else "pair/" + parts[-2]


def _outcome(arm: dict) -> dict:
    """Keep both starts visible. Never promote a lucky intermediate."""
    attempts = arm["attempts"]
    return {
        "agreement": arm["agreement"],
        "stops": [a["shot"]["stop"] for a in attempts],
        "rmse": [a.get("limits", {}).get("window_rmse") for a in attempts],
        "rejected": [a["violations"] for a in attempts],
    }


def _gaps(arms: dict, resolution: float) -> list[dict]:
    """A lost improvement on adding one protection is evidence of a tradeoff.

    Require both starts on each side, a gap larger than the channel's
    measurement floor and the actual loss of a newly protected quantity.
    """
    prior = arms["prior"]
    if not prior["agreement"]:
        return []
    before = prior["attempts"]
    worst = max(a["limits"]["window_rmse"] for a in before)
    gaps = []
    for key, block in sorted(arms.items()):
        if not key.startswith("only_") or not block["agreement"]:
            continue
        group = key.removeprefix("only_")
        common = set.intersection(*(set(a["limits"]["violations"]) for a in before))
        losses = sorted(k for k in common if _group(k) == group)
        best = min(a["limits"]["window_rmse"] for a in block["attempts"])
        if losses and best - worst > resolution:
            gaps.append(
                {
                    "group": group,
                    "regressions": losses,
                    "near_limit_in_both": sorted(
                        set(losses).intersection(
                            *(a["limits"]["near_limit"] for a in block["attempts"])
                        )
                    ),
                    "prior_upper_rmse": worst,
                    "protected_lower_rmse": best,
                }
            )
    return gaps


def _routes(paths: dict, gaps: list[dict], focus: dict) -> tuple[dict, list[str]]:
    """Suggest joint term tests only with agreeing path and refit evidence."""
    target = focus["target"]
    sensitive = {g["group"] for g in gaps}
    removal = paths["removal"]
    advice = []
    affected = []
    if removal["status"] == "scored":
        diff = removal["comparison"]
        affected = sorted(
            k for k, r in diff.items() if r["change_rmse"] == "higher_error"
        )
        if diff[target]["change_rmse"] == "lower_error" and affected:
            advice.append(
                f"Removing {removal['gain']} on {focus['driver']} → {target} helps the "
                f"{target} difference but hurts {', '.join(affected)}. "
                "Avoid deleting it in isolation."
            )
    edges = []
    for probe in paths["upstream"]:
        if probe["status"] != "scored" or probe["source"] != target:
            continue
        name = probe["target"]
        if name not in probe["comparison"]:
            continue
        verdict = probe["comparison"][name]
        edge = {
            "source": target,
            "target": name,
            **verdict,
            "at_primary_peak": {
                k: probe[k]["channels"][name]["predicted_at_focal_peak"]
                for k in ("interpolated", "observed_driver")
            },
        }
        edge["joint_review"] = bool(
            verdict["change_rmse"] == "higher_error" and "pair/" + name in sensitive
        )
        if edge["joint_review"]:
            advice.append(
                f"Refit {target} jointly with the {target} → {name} "
                f"term and compare to changing {target} alone. "
                f"Supplying measured {target} "
                f"worsened the paired {name} fit. "
                "Test a different dependence "
                "only if the joint refit still misses the protected features."
            )
        edges.append(edge)
    return {"removal_harms": affected, "substitutions": edges}, advice


def compose(evidence: dict, study: dict) -> dict:
    """Summarize one complement independently of any other decision or task."""
    if (
        evidence.get("training_only") is not True
        or evidence.get("causal_attribution") is not False
    ):
        raise ValueError("Expected descriptive training evidence")
    base = {
        "training_only": True,
        "diagnostic_only": True,
        "causal_attribution": False,
        "structural_impossibility_proven": False,
        "change_locked_decision": False,
    }
    if evidence["status"] != "selected":
        return base | {"action": "withhold", "reason": evidence["status"]}
    sel = evidence["selection"]
    (row,) = [
        r
        for r in evidence["pairs"]
        if all(r["pair"][k] == sel[k] for k in ("on", "off", "driver", "start"))
        and r["pair"]["target"] == sel["primary"]
    ]
    paths = study["paths"]
    if (paths["driver"], paths["source"], paths["target"]) != (
        sel["driver"],
        sel["target"],
        sel["primary"],
    ) or not paths["diagnostic_only"]:
        raise ValueError("Unmatched pathway evidence")
    channels = row["channels"]
    target = sel["target"]
    primary = sel["primary"]
    level = channels[primary]
    resolution = channels[target]["resolution"]
    wide = study["all_free"]
    restricted = study.get("local")
    full_agreement = wide["strict"]["agreement"]
    arms = restricted or wide
    protected = arms["strict"]
    gaps = _gaps(arms, resolution)
    routes, advice = _routes(paths, gaps, sel)
    # A refit can demonstrate feasibility even when the optimum is unresolved.
    # Require a resolved improvement on the original window, not a shifted miss.
    repaired = protected["agreement"] and all(
        a["limits"]["window_rmse"] + resolution < sel["rmse"]
        and "local_error" not in a["response"]["channels"][target]["flags"]
        for a in protected["attempts"]
    )
    persistent = protected["agreement"] and all(
        "local_error" in a["response"]["channels"][target]["flags"]
        and a["limits"]["window_rmse"] + resolution >= sel["rmse"]
        for a in protected["attempts"]
    )
    if not full_agreement and any(
        not a["violations"]
        and "limits" in a
        and a["limits"]["window_rmse"] + resolution < sel["rmse"]
        for a in wide["strict"]["attempts"]
    ):
        advice.append("Recheck the improving all-parameter checkpoint.")
    if repaired:
        action = "verify_refit"
        advice = ["Check the refitted equations before proposing edits."]
    elif not full_agreement:
        action = "continue_fitting"
        advice.append(
            "The all-parameter search is unresolved. Keep edits hypothetical."
        )
    elif not persistent:
        action = "continue_fitting"
        advice.append("Reassess partial improvements before changing the equations.")
    else:
        action = "review_interaction"
        advice.append("Refit alternative terms under the same training limits.")
    recurrence = row["unexposed_timing"].get("repeated", [])
    if any(
        {r["direction"] for r in recurrence if r["kind"] == kind} == {"early", "late"}
        for kind in ("peak", "dip")
    ):
        advice.append(
            f"Check early and late {primary} events before shifting all responses."
        )
    items = []
    for name, c in channels.items():
        if "own_peak_error" in c["flags"]:
            advice.append(
                f"Check {name} at its own extremum at {c['observed_peak_time']:g} "
                f"({c['predicted_at_observed_peak']:.4g} predicted, "
                f"{c['observed_peak']:.4g} observed)."
            )
        items.append(
            {
                "target": name,
                **{
                    k: c[k]
                    for k in (
                        "observed_at_focal_peak",
                        "predicted_at_focal_peak",
                        "observed_peak_time",
                        "observed_peak",
                        "predicted_at_observed_peak",
                        "predicted_peak_time",
                        "predicted_peak",
                        "flags",
                        "common_rmse",
                        "level_rmse",
                        "change_rmse",
                    )
                },
            }
        )
    cancellation = level["common_rmse"] > max(level["resolution"], level["change_rmse"])
    message = [
        f"Reduce the {target} difference error over "
        f"{sel['first_time']:g} to {sel['last_time']:g} "
        f"on {sel['on']} minus {sel['off']} (RMSE {sel['rmse']:.4g}).",
        f"Preserve each event and output, the {primary} response "
        "and the other paired waveforms.",
    ]
    if cancellation:
        message.append(
            f"Check {primary} levels separately. The shared error "
            f"({level['common_rmse']:.4g} RMS) "
            f"largely cancels in the difference "
            f"({level['change_rmse']:.4g} RMSE)."
        )
    for gap in gaps:
        group = gap["group"]
        subject = (
            "individual levels"
            if group == "levels"
            else "the paired " + group[5:] + " response"
        )
        message.append(
            f"Protecting {subject} alone raised window RMSE from at most "
            f"{gap['prior_upper_rmse']:.4g} to at least "
            f"{gap['protected_lower_rmse']:.4g} in these fits."
        )
    return base | {
        "action": action,
        "request_equation_revision": action == "review_interaction",
        "focus": sel,
        "primary_peak_time": row["pair"]["peak_time"],
        "other_varying_signals": row["pair"].get("changed_auxiliaries", []),
        "shared_error_dominates": cancellation,
        "channels": items,
        "repeated_timing": recurrence,
        "all_free": _outcome(wide["strict"]),
        "local_only": bool(restricted),
        "comparison": {k: _outcome(v) for k, v in sorted(arms.items())},
        "empirical_tradeoffs": gaps,
        "paths": routes,
        "feedback": " ".join(
            message + advice + ["One matched exposure cannot establish causality."]
        ),
    }
