"""Compare full policies on matched inputs, including shared construction costs."""

from __future__ import annotations

from collections import Counter
from statistics import fmean

from autoformalism.research.fit_protection import lost_responses
from scripts.coupled_revision import results

from . import outcomes, policy, referrals, run, shapes, tally

POLICIES = ("primary", "keep", "aligned", "joint")


def _trial(case, alt):
    """Use the original early work and the actual response effort from this branch."""
    if not alt or "report" not in alt:
        return case
    slots = [
        s for s in case["slots"] if s["tag"].startswith(("refit", "expand"))
    ] + alt["slots"]
    counts = run.budget(slots)
    for k, value in alt["effort"].items():
        if k in outcomes.FOCUSED and counts[k] != value:
            raise ValueError("Response cost differs from its receipts")
    if "recovery" in alt:
        if counts != alt["effort"]:
            raise ValueError("Equation search cost changed")
        diagnosis = alt["recovery"]
    else:
        diagnosis = case["recovery"] | {"outcome": alt["outcome"]}
    return case | {
        "effort": counts,
        "recovery": diagnosis,
        "slots": slots,
        "issued": {"nmse": alt["report"]["nmse"]},
        "reports": case["reports"] | {"final": alt["report"]},
        "models": case["models"] | {"final": alt["rule"]},
    }


def _compare(case, both, kept):
    if case["status"] != "assessed":
        if both or kept:
            raise ValueError("Unexpected revision of unavailable equation")
        return {"assessed": False, "nmse": tally.score(case, "final")}
    if not both or both["start_rule"] != (kept or {}).get(
        "start_rule", case["models"]["simple"]
    ):
        raise ValueError("Different simplification at the joint decision")
    if both["recovery"]["focus"] != (kept or case)["recovery"]["focus"]:
        raise ValueError("Different nomination on the same model")
    after, before = both["report"], case["reports"]["final"]
    for key in ("parent", "refit", "expanded"):
        start = case["reports"][key]
        if shapes.lost(start, after) or lost_responses(start, after):
            raise ValueError("Joint decision lost a protected success")
    choice, primary = both["rule"], case["models"]["final"]
    return {
        "assessed": True,
        "changed": any(
            choice[key] != primary[key] for key in ("model", "route", "parts", "target")
        ),
        "initial": case["reports"]["parent"]["nmse"],
        "primary": before["nmse"],
        "nmse": after["nmse"],
        "start": both["start_rule"]["choice"],
        "chosen": choice["choice"],
        "outcome": both["recovery"]["outcome"],
        "terms": policy.cost(choice)[2],
        "agreement_sd": both["metrics"]["agreement_sd"],
        "gained": shapes.lost(after, before),
        "lost": shapes.lost(before, after),
        "response_gains": lost_responses(after, before),
        "response_losses": lost_responses(before, after),
    }


def _stats(table):
    burden = Counter()
    assessments = Counter()
    for q in table.values():
        for part in q["effort"].values():
            burden.update(part)
        record = referrals.reason(q)
        if record:
            assessments[record["category"]] += 1
    return {
        "scores": tally.summary(list(table.values()), "final"),
        "effort": dict(burden),
        "nominated": sum(assessments.values()),
        "categories": dict(assessments),
    }


def _matched(cohorts):
    cases = cohorts["primary"]
    groups, errors, events = [], [], []
    for name, base in cases.items():
        groups.append(base["group"])
        batch = {key: group[name]["reports"]["final"] for key, group in cohorts.items()}
        errors.append(
            {"initial": base["reports"]["parent"]["nmse"]}
            | {k: tally.score(group[name], "final") for k, group in cohorts.items()}
        )
        forecasts = {"initial": base["reports"]["parent"]} | batch
        for key in base["reports"]["parent"]["events"]:
            events.append(
                {k: fmean(r["events"][key].values()) for k, r in forecasts.items()}
            )
    pairs = [(s, "joint") for s in ("initial", "primary", "keep", "aligned")]
    return {
        "presentation": results.grouped(errors, list(cases), pairs),
        "numerical": results.grouped(errors, groups, pairs),
        "event": results.grouped(events, list(range(len(events))), pairs),
    }


def compare(table, kept, aligned, combined):
    """Retain every variant, including unchanged and unsupported models."""
    if not table or table.keys() != combined.keys() or not kept.keys() <= table.keys():
        raise ValueError("Incomplete joint comparison")
    if table.keys() != aligned.keys():
        raise ValueError("Missing matched solver comparison")
    cohorts = {k: {} for k in POLICIES}
    choices = {}
    for name, base in table.items():
        option = combined[name]
        detail = _compare(base, option, kept.get(name))
        for k, alt in zip(
            POLICIES, (None, kept.get(name), aligned[name], option), strict=True
        ):
            cohorts[k][name] = _trial(base, alt)
        row = cohorts["joint"][name]
        diagnosis = referrals.reason(row)
        choices[name] = detail | {
            "diagnosis": diagnosis,
            "calls": sum(part["calls"] for part in row["effort"].values()),
            "attempts": sum(part["attempts"] for part in row["effort"].values()),
        }
    return {
        "choices": choices,
        "arms": {k: _stats(group) for k, group in cohorts.items()},
        "paired": _matched(cohorts),
        "transitions": outcomes.transitions(cohorts["joint"]),
        "max_gap_sd": max(
            (q["agreement_sd"] for q in choices.values() if q["assessed"]), default=None
        ),
        "gained": sum(len(v.get("gained", [])) for v in choices.values()),
        "lost": sum(len(v.get("lost", [])) for v in choices.values()),
    }
