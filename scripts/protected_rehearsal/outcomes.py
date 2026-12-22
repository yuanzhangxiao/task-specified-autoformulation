"""Audit paired responses and the secondary solver after selection."""

from __future__ import annotations

from collections import Counter

from . import referrals, run, shapes, tally

FOCUSED = ("focused", "route")


def transitions(table, stage="final"):
    """Count changes on the same interventions. Report contemporaneous changes."""
    counts = {"fixed": Counter(), "changed": Counter()}
    for row in table.values():
        if row["status"] != "assessed":
            continue
        old = row["reports"]["parent"]["contrasts"]["pairs"]
        new = row["reports"][stage]["contrasts"]["pairs"]
        for a, b in zip(old, new, strict=True):
            keys = (
                "driver",
                "on",
                "off",
                "target",
                "start",
                "observed",
                "rms",
                "peak_time",
                "changed_auxiliaries",
                "mandatory",
                "informative",
            )
            if any(a[k] != b[k] for k in keys):
                raise ValueError("Cannot compare different measured responses")
            c = counts["changed" if a["changed_auxiliaries"] else "fixed"]
            c["total"] += 1
            c["initial"] += a["adequate"]
            c["after"] += b["adequate"]
            c["gained"] += b["adequate"] and not a["adequate"]
            c["lost"] += a["adequate"] and not b["adequate"]
            if a["adequate"] and b["adequate"]:
                c["increased_rmse"] += b["rmse"] > a["rmse"]
                c["reduced_rmse"] += b["rmse"] < a["rmse"]
    return {k: dict(q) for k, q in counts.items()}


def _cost(slots):
    budget = run.budget(slots)
    return {
        k: sum(budget[t][k] for t in FOCUSED)
        for k in ("slots", "attempts", "calls", "audits", "integrations")
    }


def _pair(key, old, new):
    """Verify identical opportunities, including the number of refits before edits."""
    if not old["recovery"]["focus"]:
        if new != {"outcome": old["recovery"]["outcome"]}:
            raise ValueError("Unexpected alternative without a nominated response")
        return old, {
            "nominated": False,
            "primary_nmse": tally.score(old, "final"),
            "aligned_nmse": tally.score(old, "final"),
        }
    previous = [s for s in old["slots"] if s["tag"].startswith(FOCUSED)]
    if (
        [s["tag"] for s in previous] != [s["tag"] for s in new["slots"]]
        or run.budget(previous) != new["original"]
        or run.budget(new["slots"]) != new["effort"]
    ):
        raise ValueError(f"Different opportunities in {key}")
    for stage in ("parent", "simple"):
        if shapes.lost(old["reports"][stage], new["report"]):
            raise ValueError(f"Aligned solver lost a protected feature in {key}")
    case = old | {
        "reports": old["reports"] | {"final": new["report"]},
        "issued": {"nmse": new["report"]["nmse"]},
        "models": old["models"] | {"final": new["rule"]},
        "recovery": old["recovery"] | {"outcome": new["outcome"]},
        "slots": new["slots"],
    }
    a, b = referrals.reason(old), referrals.reason(case)
    trial = {
        "nominated": True,
        **{
            k: a[k]
            for k in ("driver", "target", "on", "off", "time", "observed", "mandatory")
        },
        "primary_nmse": tally.score(old, "final"),
        "aligned_nmse": tally.score(case, "final"),
        "primary_effort": _cost(previous),
        "aligned_effort": _cost(new["slots"]),
        "agreement_sd": new["metrics"]["agreement_sd"],
        "aligned_choice": new["rule"]["choice"],
        "primary_choice": old["models"]["final"]["choice"],
        "same_parameters": all(
            new["rule"][k] == old["models"]["final"][k]
            for k in ("model", "route", "parts", "target")
        ),
    }
    for label, r in (("primary", a), ("aligned", b)):
        for k in ("outcome", "category", "met", "qualified", "tested"):
            trial[label + "_" + k] = r[k]
        trial[label + "_response"] = r["final"]["predicted"]
        trial[label + "_relative_rmse"] = r["final"]["waveform_relative"]
    return case, trial


def paired(table, aligned):
    """Compare complete policies without picking a separate solver per case."""
    if not table or table.keys() != aligned.keys():
        raise ValueError("Missing response comparison")
    choices, cases = {}, {}
    for name, row in table.items():
        cases[name], choices[name] = _pair(name, row, aligned[name])
    tested = [q for q in choices.values() if q["nominated"]]
    out = {
        "variants": len(choices),
        "nominated": len(tested),
        "choices": choices,
        "changed": sum(not q["same_parameters"] for q in tested),
        "max_gap_sd": max((q["agreement_sd"] for q in tested), default=None),
        "transitions": transitions(cases),
    }
    for label, rows in (("primary", table), ("aligned", cases)):
        budget = Counter()
        for q in tested:
            budget.update(q[label + "_effort"])
        out[label] = {
            "scores": tally.summary(list(rows.values()), "final"),
            "effort": dict(budget),
            "categories": dict(Counter(q[label + "_category"] for q in tested)),
            "outcomes": dict(Counter(q[label + "_outcome"] for q in tested)),
            "met": sum(q[label + "_met"] for q in tested),
            "passed": sum(q[label + "_qualified"] for q in tested),
        }
    return out
