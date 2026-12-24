"""Test placement and recheck the old linear-versus-saturating measurement."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from scripts.formal_evaluation import identity as ids

from . import evaluate, placement, selection
from . import measurement as m


def expanded(context, original: dict, added: dict) -> dict:
    """Add one family to the old saturation side without adjusting its test."""
    if original["issue"]:
        return {"issue": original["issue"]}
    if added["warnings"] or not added["curves"]:
        return {"issue": "placement_unavailable"}
    menu, channel, sd = context
    w = m.Window(**original["location"])
    value = menu.value(w, added["curves"][w.event_index][channel])
    error = abs(value - original["observed"]) / sd
    return {
        "issue": None,
        "after": value,
        "previous": original["status"],
        "status": m.agreement(
            original["error_single"], min(original["error_rival"], error), m.PRIMARY
        ),
    }


def compare(context, requested, before, after, obs, task, recipient, prior):
    menu, name, sd = context
    forecasts = m.field(menu, name, sd, before, after)
    rule = m.Test(**requested) if requested else None
    test = evaluate.measure(menu, m.result(menu, rule, forecasts), obs, recipient, sd)
    original = prior["contrasts"]["fitted"]["saturating"]["choices"]["all"]
    first = prior["models"]["fitted"]["saturating"]
    extra = evaluate.forecasts(task, after, obs)
    return {
        "placement": test,
        "expanded": expanded(context, original, after),
        "after": extra,
        "all_targets": evaluate.rank(first, extra),
        "recipient": evaluate.rank(first, extra, recipient),
    }


def summarize(data):
    summary = {}
    for cohort in ("frozen", "earlier", "combined"):
        panels = [
            v
            for v in data.values()
            if cohort == "combined" or v["extra"] == (cohort == "earlier")
        ]
        summary[cohort] = {}
        for split in evaluate.SPLITS:
            group = [v[split] for v in panels]
            selected = [q["placement"] for q in group]
            valid = [q for q in selected if not q["issue"]]
            old = [q["expanded"] for q in group if not q["expanded"]["issue"]]
            summary[cohort][split] = {
                "local": dict(Counter(d["issue"] or d["status"] for d in selected)),
                "disjoint": sum(q["disjoint"] for q in valid),
                "changed": sum(q["previous"] != q["status"] for q in old),
                "supported": len(old),
                "global": dict(
                    Counter(q["all_targets"]["practical"] or "missing" for q in group)
                ),
            }
    return summary


def run(root: Path, issued: str, main: str):
    decision, forecast, _, earlier = evaluate.read(root, main)
    method, base, routes, sets, train, _ = evaluate.load(root, decision, forecast)
    tests, additions = placement.verify(
        root, issued, base["fits"], method, routes, train, sets["val"][0][ids.DIGEST]
    )
    evidence = {}
    curves = {}
    for split, (index, public, models) in sets.items():
        obs = evaluate.observations(method, split, index, public)
        for key, route in routes.items():
            name = route["case"]
            task = method["tasks"][name]
            context = selection.make_menu(route, task, public)
            new = additions[split][key]
            before = models[key]["saturating"]["fitted"]
            after = new["fitted"]
            rec = compare(
                context,
                tests[key],
                before,
                after,
                obs[name],
                task,
                route["role"]["recipient"],
                earlier[split][key],
            )
            evidence.setdefault(
                key, {"extra": bool(route["extra"]), "optimum": new["optimum"]}
            )[split] = rec
            curves.setdefault(key, {})[split] = (
                [r[context[1]] for r in after["curves"]] if after["curves"] else None
            )
    refs = {"trial": issued, "main": main, "code": ids.sha(Path(__file__))}
    dest = root / "review"
    trace = ids.write(dest / "placement_traces.json", {"refs": refs, "curves": curves})
    return ids.write(
        dest / "placement.json",
        {
            "refs": refs,
            "traces": trace[ids.DIGEST],
            "panels": evidence,
            "counts": summarize(evidence),
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("issued")
    cli.add_argument("score")
    a = cli.parse_args()
    print(run(a.folder, a.issued, a.score))
