"""Paired outcomes and work under identical opportunities for revision."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from scripts.coupled_revision import records, results

from . import policy, shapes, tally


def _state(report):
    marks = [x for x in report["landmarks"] if x["observed_pair"]]
    return {
        "adequate": sum(x["adequate"] for x in report["contrasts"]["pairs"]),
        "retained": sum(x["reversal_retained"] for x in marks),
        "successes": sum(x[0] for x in shapes.counts(report).values()),
    }


def _case(row, comparison):
    if row["status"] != comparison["status"]:
        raise ValueError("Changed revision adapter")
    origin = row["reports"]["parent"]
    final = row["reports"]["final"]
    protected = tally.score(row, "final")
    if row["status"] != "assessed":
        return {"assessed": False, "control": protected, "protected": protected}
    records.same(
        comparison["parent"],
        row["models"]["parent"]["model"],
        "Different starting points in comparison",
    )
    plain = comparison["report"]
    if shapes.lost(origin, final):
        raise ValueError("Protected final lost a measured success")
    if plain["events"].keys() != final["events"].keys():
        raise ValueError("Unmatched events")
    return {
        "assessed": True,
        "control": plain["nmse"],
        "protected": protected,
        "same_model": all(
            comparison["rule"][k] == row["models"]["final"][k]
            for k in ("model", "route", "target", "parts")
        ),
        "control_id": comparison["choice"],
        "protected_id": row["models"]["final"]["choice"],
        "control_cost": comparison["cost"],
        "protected_cost": list(policy.cost(row["models"]["final"])),
        "control_response": comparison["outcome"],
        "protected_response": row["recovery"]["outcome"],
        "control_calls": sum(q["calls"] for q in comparison["effort"].values()),
        "protected_calls": sum(q["calls"] for q in row["effort"].values()),
        "control_attempts": sum(q["attempts"] for q in comparison["effort"].values()),
        "protected_attempts": sum(q["attempts"] for q in row["effort"].values()),
        "control_metrics": _state(plain),
        "protected_metrics": _state(final),
        "control_lost": shapes.lost(origin, plain),
        "protected_lost": [],
        "control_gained": shapes.lost(plain, origin),
        "protected_gained": shapes.lost(final, origin),
        "only_control": shapes.lost(plain, final),
        "only_protected": shapes.lost(final, plain),
        "replay_sd": comparison["agreement_sd"],
    }


def paired(table, controls):
    """Tally both the features saved by the rule and those forgone."""
    if not table or set(table) != set(controls):
        raise ValueError("Missing comparison decisions")
    rows = {k: _case(row, controls[k]) for k, row in table.items()}
    both = [r for r in rows.values() if r["assessed"]]
    values = [{k: q[k] for k in ("control", "protected")} for q in rows.values()]

    def arm(key):
        return {
            "mean": fmean(r[key] for r in rows.values()),
            "attempts": sum(r[key + "_attempts"] for r in both),
            "calls": sum(r[key + "_calls"] for r in both),
            "added_terms": sum(r[key + "_cost"][2] for r in both),
            "retained": sum(r[key + "_metrics"]["retained"] for r in both),
            "adequate": sum(r[key + "_metrics"]["adequate"] for r in both),
            "successes": sum(r[key + "_metrics"]["successes"] for r in both),
            **{
                label: sum(len(r[key + "_" + label]) for r in both)
                for label in ("lost", "gained")
            },
            "variants_losing": sum(bool(r[key + "_lost"]) for r in both),
            "only": sum(len(r["only_" + key]) for r in both),
            "losses_by_feature": dict(
                Counter(e.split("/")[-1] for r in both for e in r[key + "_lost"])
            ),
        }

    return {
        "variants": len(rows),
        "assessed": len(both),
        "choices": rows,
        "changed": sum(not r["same_model"] for r in both),
        "control": arm("control"),
        "protected": arm("protected"),
        "max_gap_sd": max((r["replay_sd"] for r in both), default=None),
        "paired": results.pairs(values, "control", "protected"),
        "distinct": results.grouped(
            values, [r["group"] for r in table.values()], [("control", "protected")]
        ),
    }
