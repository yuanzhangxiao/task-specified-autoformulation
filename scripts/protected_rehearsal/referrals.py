"""Separate unmet responses from improvements that also broke another check."""

from __future__ import annotations

from collections import Counter

from . import policy


def _describe(pair):
    return {
        "predicted": pair["predicted"],
        "waveform_rmse": pair["rmse"],
        "waveform_relative": pair["rmse"] / pair["rms"] if pair["rms"] else None,
        "extreme_relative": abs(pair["predicted"] / pair["observed"] - 1)
        if pair["observed"]
        else None,
        "adequate": pair["adequate"],
    }


def limits(row):
    """These tags name the implemented checks. Event and variable names are dynamic."""
    events = set(row["reports"]["parent"]["events"])
    targets = set(row["targets"])

    def classify(text):
        name, _, rest = text.partition("/")
        if name in events:
            return "event_target" if rest else "event"
        if text in targets:
            return "target"
        if len(text.split("/")) == 4 and set(text.split("/")[-2:]) <= events:
            return "other_response"
        return name

    return classify


def reason(row):
    """Use only saved attempts at the single response nominated for each variant."""
    recovery = row["recovery"]
    focus = recovery["focus"]
    if not focus:
        return None
    prior = _describe(focus)
    current = _describe(policy.match(row["reports"]["final"], focus))
    classify = limits(row)
    start = {
        "observed": focus["observed"],
        "time": focus["peak_time"],
        **{
            k: focus[k]
            for k in (
                "driver",
                "target",
                "on",
                "off",
                "mandatory",
                "changed_auxiliaries",
            )
        },
        "outcome": recovery["outcome"],
        "before": prior,
        "final": current,
    }
    cells = []
    for s in row["slots"]:
        if not s["tag"].startswith(("focused", "route")):
            continue
        for point in s["audits"]:
            pair = point.get("contrast")
            problems = point["violations"]
            both = bool(pair and pair["adequate"] and "coarse_response" not in problems)
            cells.append(
                {
                    "id": point["id"],
                    "nmse": point["nmse"],
                    "both_grids": both,
                    "response": _describe(pair) if pair else None,
                    "reasons": sorted({classify(v) for v in problems}),
                    "violations": problems,
                }
            )
    adequate = [r for r in cells if r["both_grids"]]
    ok = [r for r in adequate if not r["violations"]]
    if bool(ok) != current["adequate"] or prior["adequate"]:
        raise ValueError("Disagreement between response choice and checkpoints")
    if ok:
        category = "repaired"
    elif adequate:
        category = "other_checks"
    elif any(r["response"] for r in cells):
        category = "response_still_missed"
    else:
        category = "no_verified_trial"
    return start | {
        "category": category,
        "tested": len(cells),
        "met": len(adequate),
        "qualified": len(ok),
        "other_checks": sorted({k for r in adequate for k in r["reasons"]}),
        "best_passing_response": min(adequate, key=lambda r: r["nmse"], default=None),
        "attempts": cells,
    }


def summarize(table):
    records = {k: v for k, c in table.items() if (v := reason(c))}
    unresolved = [q for q in records.values() if q["category"] == "other_checks"]
    return {
        "count": len(records),
        "choices": records,
        "categories": dict(Counter(q["category"] for q in records.values())),
        "blocked_variants": dict(
            Counter(c for q in unresolved for c in q["other_checks"])
        ),
        "checks": sum(q["tested"] for q in records.values()),
        "both_grids": sum(q["met"] for q in records.values()),
        "accepted": sum(q["qualified"] for q in records.values()),
    }
