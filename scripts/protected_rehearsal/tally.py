"""All variants and all events stay visible, including non-improvements."""

from __future__ import annotations

from collections import Counter
from statistics import fmean, median

import numpy as np

from scripts.coupled_revision import results

from . import policy, run, shapes

COMPARISONS = [
    ("parent", "refit"),
    ("refit", "expanded"),
    ("expanded", "simple"),
    ("refit", "simple"),
    ("simple", "final"),
    ("parent", "final"),
]


def score(row, stage):
    return row["issued"]["nmse"] if stage == "final" else row["reports"][stage]["nmse"]


def rare_targets(reports):
    """Expose every scored output on each pair with a designated rare contrast."""
    groups = []
    for report in reports:
        seen = {}
        for pair in report["contrasts"]["pairs"]:
            key = pair["driver"], pair["on"], pair["off"]
            seen.setdefault(key, []).append(pair)
        for g in seen.values():
            if any(p["mandatory"] for p in g):
                if len({p["target"] for p in g}) != len(g):
                    raise ValueError("Repeated output on a rare contrast")
                groups.append(g)
    return {
        "groups": len(groups),
        "complete": sum(all(p["adequate"] for p in g) for g in groups),
        "outputs": sum(len(g) for g in groups),
        "adequate": sum(p["adequate"] for g in groups for p in g),
    }


def summary(cases: list, stage: str):
    tests = [q["reports"][stage] for q in cases if q["status"] == "assessed"]
    values = [score(q, stage) for q in cases]
    events = [
        fmean(a.values()) for q in cases for a in q["reports"][stage]["events"].values()
    ]
    pairs = [p for r in tests for p in r["contrasts"]["pairs"]]
    rare = [p for p in pairs if p["mandatory"]]
    reversals = [e for r in tests for e in r["landmarks"] if e["observed_pair"]]
    flags = Counter()
    seen = Counter()
    for q in tests:
        for label, (ok, total) in shapes.counts(q).items():
            seen[label] += total
            flags[label] += ok
    models = [q["models"][stage] for q in cases if q["models"][stage] is not None]
    costs = [policy.cost(item) for item in models]
    return {
        "variants": len(values),
        "assessed": len(tests),
        "mean": fmean(values),
        "median": median(values),
        "max": max(values),
        "events": len(events),
        "event_average": fmean(events),
        "event_p90": float(np.quantile(events, 0.9)),
        "event_max": max(events),
        "repeated": sum(len(q["repeated"]) for q in tests),
        "reversals": len(reversals),
        "retained": sum(bool(v["reversal_retained"]) for v in reversals),
        "features": {k: [flags[k], n] for k, n in seen.items()},
        "features_total": sum(seen.values()),
        "features_ok": sum(flags.values()),
        "pairs": len(pairs),
        "correct_sign": sum(p["sign_ok"] for p in pairs),
        "informative": sum(p["informative"] for p in pairs),
        "adequate": sum(p["adequate"] for p in pairs),
        "with_aux": sum(bool(p["changed_auxiliaries"]) for p in pairs),
        "rare": len(rare),
        "rare_adequate": sum(p["adequate"] for p in rare),
        "rare_outputs": rare_targets(tests),
        "added_states": sum(q[0] for q in costs),
        "added_links": sum(q[1] for q in costs),
        "added_terms": sum(q[2] for q in costs),
        "operations": sum(q[3] for q in costs),
        "without_new_terms": sum(q[2] == 0 for q in costs),
        "kept_parent": sum(m["choice"] == "parent" for m in models),
    }


def detail(c):
    reports = c["reports"]
    focus = c["recovery"]["focus"]
    scores = {k: score(c, k) for k in run.STAGES}
    base, last = reports["parent"], reports["final"]
    item = {
        "variant_mean": scores,
        "events": len(c["events"]),
        "group": c["group"],
        "method": c["method"],
        "status": c["status"],
        "fallbacks": sum(e["fallback"] for e in c["events"]),
        "result": c["recovery"]["outcome"],
        "practical": results.compare(scores["parent"], scores["final"])["practical"],
        "revision": c["models"]["final"]["choice"] if c["models"]["final"] else None,
        "paths": c["final_graph"]["paths"],
        "necessary_conditions": c["final_graph"]["necessary_conditions"],
        "attempts": sum(a["attempts"] for a in c["effort"].values()),
        "calls": sum(a["calls"] for a in c["effort"].values()),
    }
    if c["status"] != "assessed":
        return item
    a, b = [policy.cost(c["models"][k]) for k in ("expanded", "simple")]
    return item | {
        "avoided_terms": a[2] - b[2],
        "simplified": b < a,
        "cost": list(policy.cost(c["models"]["final"])),
        "changed": (c["models"]["parent"] != c["models"]["final"]),
        "nominated": None
        if not focus
        else {
            "before": focus,
            "after": policy.match(last, focus),
        },
        "contrasts": [
            sum(p["adequate"] for p in v["contrasts"]["pairs"]) for v in (base, last)
        ],
        "captured": [
            sum(k[0] for k in shapes.counts(v).values()) for v in (base, last)
        ],
    }


def effort(cases: list):
    totals = {}
    for stage in ("refit", "expand", "focused", "route"):
        slots = [s for c in cases for s in c["slots"] if s["tag"].startswith(stage)]
        tests = [t for s in slots for t in s["audits"]]
        yes = [t for t in tests if not t["violations"]]
        extra = [t for t in yes if t.get("added_checks")]
        guards = [
            t for t in extra if any(x.startswith("feature/") for x in t["added_checks"])
        ]
        unique = [
            t
            for t in guards
            if all(x.startswith("feature/") for x in t["added_checks"])
        ]
        totals[stage] = {
            **dict(sum((Counter(c["effort"][stage]) for c in cases), Counter())),
            "variants_attempted": sum(
                c["effort"][stage]["attempts"] > 0 for c in cases
            ),
            "admitted": len(yes) - len(extra),
            "failed": len(tests) - len(yes) + len(extra),
            "with_new_failure": len(extra),
            "lost_shape": len(guards),
            "shape_alone": len(unique),
            "status": dict(Counter(s["status"] for s in slots)),
            "reasons": dict(
                Counter(
                    reason.split("/")[0]
                    for t in tests
                    for reason in [*t["violations"], *t.get("added_checks", [])]
                )
            ),
        }
    profiles = [v for c in cases for k, v in c["profiles"].items() if k != "pool"]
    graphs = [c["recovery"].get("graph") for c in cases if c["recovery"].get("graph")]
    sensitivity = [
        c["recovery"].get("refit") for c in cases if c["recovery"].get("refit")
    ]
    return {
        "stages": totals,
        "calls": sum(t.get("calls", 0) for t in totals.values()),
        "attempts": sum(t.get("attempts", 0) for t in totals.values()),
        "audits": sum(t.get("audits", 0) for t in totals.values()),
        "grid_probes": sum(c.get("probe_count", 0) for c in cases),
        "origin_replays": 2 * sum(c["status"] == "assessed" for c in cases),
        "screens": dict(
            sum((Counter(v.get("costs", {})) for v in profiles), Counter())
        ),
        "unknown_screen_costs": sum("costs" not in v for v in profiles),
        "response_sensitivity": sum(q["jacobian"] for q in sensitivity),
        "response_derivative_replays": sum(q["extra"] for q in sensitivity),
        "graph_screens": sum(v["screen_replays"] for v in graphs),
        "graph_referrals": len(graphs),
        "legal": sum(q["legal"] for q in graphs),
        "ranked": sum(len(q["ranked"]) for q in graphs),
        "excluded": dict(sum((Counter(v["excluded"]) for v in graphs), Counter())),
        "routes": dict(
            Counter(
                s["offer"]["route"]["kind"]
                for c in cases
                for s in c["slots"]
                if s.get("offer") and s["calls"]
            )
        ),
    }


def summarize(table):
    if not table:
        raise ValueError("Empty numerical study")
    cases = list(table.values())
    overview = {k: detail(v) for k, v in table.items()}
    rows = [v["variant_mean"] for v in overview.values()]
    panels = [q["group"] for q in cases]
    event_scores = [
        {
            stage: fmean(c["reports"][stage]["events"][q["id"]].values())
            for stage in run.STAGES
        }
        for c in cases
        for q in c["events"]
    ]
    rollouts = [x["detail"] for x in cases if x["status"] == "assessed"]
    full = [q for q in overview.values() if q["status"] == "assessed"]
    return {
        "training_only": True,
        "variants": len(cases),
        "events": len(event_scores),
        "groups": len(set(panels)),
        "assessed": len(full),
        "stages": {s: summary(cases, s) for s in run.STAGES},
        "presentation": results.grouped(rows, list(table), COMPARISONS),
        "unique": results.grouped(rows, panels, COMPARISONS),
        "by_event": results.grouped(
            event_scores, range(len(event_scores)), COMPARISONS
        ),
        "attempts": effort(cases),
        "choices": overview,
        "verification": {
            "models": sum(x["unique_replays"] for x in rollouts),
            "max_gap_sd": max(
                (p["agreement_sd"] for x in rollouts for p in x["stats"].values()),
                default=None,
            ),
            "parent_gap_sd": max((x["parent_gap_sd"] for x in rollouts), default=None),
            "max_score_gap": max(q["score_gap"] for q in cases),
            "max_forecast_gap_sd": max(
                (x["single_event_gap_sd"] for x in rollouts), default=None
            ),
            "fallbacks": sum(q["fallbacks"] for q in overview.values()),
        },
        "simpler": sum(v["simplified"] for v in full),
        "saved_terms": sum(v["avoided_terms"] for v in full),
        "outcomes": dict(Counter(v["result"] for v in overview.values())),
        "paths": dict(Counter(v["paths"] for v in overview.values())),
        "necessary_conditions": dict(
            Counter(v["necessary_conditions"] for v in overview.values())
        ),
    }
