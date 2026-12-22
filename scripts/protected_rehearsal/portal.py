"""Compare complete model trajectories and give reproducible links to the evidence."""

from __future__ import annotations

from statistics import fmean

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.research.integrated_forecast import inputs
from scripts.coupled_revision import equations, records

from . import audit, effects, predict, run, tables


def _alternative(root, ref, case, control):
    """Simulate the independently selected control without post-start measurements."""
    rule = control.get("rule")
    for k in run.STAGES:
        if rule == case["models"][k]:
            return [e["forecast"][k] for e in case["events"]]
    tag = ref["public"]
    snapshot = sealed_read(root / "source" / tag / "snapshot.json")
    if snapshot["artifact_sha256"] != ref["snapshot"]:
        raise ValueError("Different training parent")
    record = snapshot["value"]["parent"]
    proof = sealed_read(root / "models" / tag / "base/constraints.json")["value"]
    designs = [inputs(e | {"targets": e["observed"]}) for e in case["events"]]
    team, _ = predict.bind(record, rule, proof, designs)
    rows, _ = predict.simulate(record, team, rule, designs, case["scales"])
    errors = audit._score(
        [dict(e, trajectory_id=e["id"], targets=e["observed"]) for e in case["events"]],
        rows,
        case["scales"],
    )
    records.same(
        control["report"]["events"], errors["events"], "Control rollout differs"
    )
    return rows


def _unique(rows):
    """Share identical stage values in the offline interactive report."""
    lookup = {}
    for k, item in rows.items():
        match = next((i for i, v in lookup.items() if item == v), None)
        lookup[k] = item if match is None else match
    return lookup


def _event(event, other):
    return {
        "id": event["id"],
        "time": event["time"],
        "observed": event["observed"],
        "forecast": _unique(event["forecast"] | {"control": other}),
        "flags": event["flags"],
        "fallback": event["fallback"],
    }


def _summaries(case, control):
    reports = dict(
        case["reports"], control=control.get("report", case["reports"]["parent"])
    )
    return {
        k: {
            "nmse": q["nmse"],
            "events": q["events"],
            "per_target": q["per_target"],
            "repeated": q.get("repeated", []),
            "pair_count": len(q.get("contrasts", {}).get("pairs", [])),
            "adequate": sum(
                p["adequate"] for p in q.get("contrasts", {}).get("pairs", [])
            ),
        }
        for k, q in reports.items()
    }


def _models(case, control):
    if case["status"] != "assessed":
        return {}
    return _unique(case["detail"]["equations"] | {"control": control["equations"]})


def _raw(case, control, other):
    if case["status"] != "assessed":
        # The unchanged model still has numerical event scores in the control.
        return [row | {"arm": "control"} for row in tables.traces("", case, "parent")]
    copy = {
        **case,
        "reports": {"control": control["report"]},
        "detail": {"equations": {"control": control["equations"]}},
        "events": [
            e | {"forecast": {"control": a}}
            for e, a in zip(case["events"], other, strict=True)
        ],
    }
    return list(tables.traces("", copy, "control"))


def _compare(pairs, control, focus, arm="control"):
    added = []
    index = None
    group = control.get("report", {}).get("contrasts", {}).get("pairs", [])
    for i, (q, alt) in enumerate(zip(pairs, group, strict=True)):
        fields = (
            "driver",
            "target",
            "off",
            "on",
            "peak_time",
            "observed",
            "start",
            "mandatory",
            "informative",
            "rms",
            "changed_auxiliaries",
        )
        if any(q[k] != alt[k] for k in fields):
            raise ValueError("Control contrast differs")
        if focus and all(q[k] == focus[k] for k in fields):
            index = i
        added.append(
            q
            | {
                "forecasts": q["forecasts"]
                | {arm: {k: v for k, v in alt.items() if k not in q}}
            }
        )
    if focus and index is None:
        raise ValueError("Lost intervention referral")
    return added, index


def _other_effects(root, ref, case, pairs, alt, curves):
    """Reuse an exact replay, or cross the same histories for a different solver."""
    for key in (*effects.COMPARE, "aligned", "continued"):
        if key in case["models"] and alt["rule"] == case["models"][key]:
            return [q["effects"][key] for q in pairs], 0
    folder = ref["public"]
    snapshot = sealed_read(root / "source" / folder / "snapshot.json")
    if snapshot["artifact_sha256"] != ref["snapshot"]:
        raise ValueError("Different parent for secondary sensitivity")
    proof = sealed_read(root / "models" / folder / "base/constraints.json")
    mixed = effects.evaluate(
        snapshot["value"]["parent"],
        proof["value"],
        case
        | {
            "events": [
                e | {"forecast": dict.fromkeys(effects.COMPARE, q)}
                for e, q in zip(case["events"], curves, strict=True)
            ],
            "models": dict.fromkeys(effects.COMPARE, alt["rule"]),
            "reports": dict.fromkeys(effects.COMPARE, alt["report"]),
        },
    )
    return [q["final"] for q in mixed["pairs"]], mixed["queries"]


def supplement(root, ref, case, pairs, result, arm="aligned"):
    """Add an independently assessed arm to the display, never to the choices."""
    alt = {
        "rule": case["models"]["final"],
        "report": case["reports"]["final"],
        "equations": case["detail"].get("equations", {}).get("final"),
    } | result
    curves = _alternative(root, ref, case, alt)
    if arm in case["reports"]:
        raise ValueError("A control cannot overwrite an existing stage")
    roster, _ = _compare(pairs, alt, case["recovery"]["focus"], arm)
    measurements, count = _other_effects(root, ref, case, pairs, alt, curves)
    for r, probe in zip(roster, measurements, strict=True):
        r["effects"] = r["effects"] | {arm: probe}
    eq = case["detail"].get("equations", {})
    display = case | {
        "models": case["models"] | {arm: alt["rule"]},
        "reports": case["reports"] | {arm: alt["report"]},
        "detail": case["detail"] | {"equations": eq | {arm: alt["equations"]}},
        "events": [
            e | {"forecast": e["forecast"] | {arm: q}}
            for e, q in zip(case["events"], curves, strict=True)
        ],
    }
    return display, roster, count


def present(case, name, tag, info, comparison, pairs, traces, control, other):
    """Keep assumptions, successful and failed attempts and every measured clock."""
    groups, active = _compare(pairs, control, case["recovery"]["focus"])
    tests = {}
    for q in [*traces, *_raw(case, control, other)]:
        tests.setdefault(q["event"], {}).setdefault(q["target"], {})[q["arm"]] = {
            k: v
            for k, v in q.items()
            if k not in ("variant", "target", "event", "scale", "arm")
        }
    events = [_event(e, p) for e, p in zip(case["events"], other, strict=True)]
    return {
        "name": name,
        "tag": tag,
        "summary": info,
        "targets": case["targets"],
        "stage": _summaries(case, control),
        "features": tests,
        "events": events,
        "responses": groups,
        "referral": active,
        "control": comparison,
        "equations": _models(case, control),
        "raw_equations": case["detail"].get("original_equations"),
        "models": case["models"] | {"control": control.get("rule")},
        "graph": case["final_graph"],
        "initial_graph": case["original_graph"],
        "attempts": case["slots"],
        "checks": case["detail"].get("stats", {}),
        "reason": case["reason"],
        "anchors": case["anchors"],
        "pool": case["profiles"].get("pool", []),
        "graph_trials": case["recovery"].get("graph"),
        "ports": case["detail"].get("ports", []),
        "levels": case["detail"].get("levels", []),
        "scales": case["scales"],
    }


def examples(cases):
    """Choose examples for display only, with a method independent of labels."""
    picks = []

    def trace(c, title, reverse=False):
        u = c["stage"]
        _, event, target = max(
            (
                (-1 if reverse else 1)
                * (u["parent"]["events"][e][k] - u["final"]["events"][e][k]),
                e,
                k,
            )
            for e in u["parent"]["events"]
            for k in c["targets"]
        )
        return {"title": title, "tag": c["tag"], "event": event, "target": target}

    def gain(c):
        return (
            c["summary"]["variant_mean"]["parent"]
            - c["summary"]["variant_mean"]["final"]
        )

    best = max(cases, key=gain)
    if gain(best) > 0:
        picks.append(trace(best, "Largest variant gain"))
    saved = max(cases, key=lambda c: c["summary"].get("avoided_terms", 0))
    if saved["summary"].get("avoided_terms", 0) > 0:
        picks.append(trace(saved, "Most terms saved"))
    pairs = [(c, i, p) for c in cases for i, p in enumerate(c["responses"])]

    def pair(title, filtered):
        if filtered:
            c, i, _ = max(
                filtered, key=lambda x: x[2]["forecasts"]["parent"]["error_sd"]
            )
            picks.append({"title": title, "tag": c["tag"], "pair": i})

    for title, arm in (
        ("Graph repair", "graph_repaired"),
        ("Focused refit", "refit_repaired"),
    ):
        pair(
            title,
            [
                (c, i, p)
                for c, i, p in pairs
                if c["summary"]["result"] == arm and c["referral"] == i
            ],
        )
    pair(
        "Rare response still missed",
        [
            (c, i, p)
            for c, i, p in pairs
            if p["mandatory"] and not p["forecasts"]["final"]["adequate"]
        ],
    )
    pair(
        "Rare response retained",
        [
            (c, i, p)
            for c, i, p in pairs
            if p["mandatory"]
            and p["forecasts"]["final"]["adequate"]
            and p["changed_auxiliaries"]
        ],
    )

    def lost_points():
        for c in cases:
            for e, targets in c["features"].items():
                for target, arms in targets.items():
                    for k, m in arms["parent"].get("tests", {}).items():
                        if (
                            m["ok"]
                            and not arms["control"]["tests"][k]["ok"]
                            and arms["final"]["tests"][k]["ok"]
                        ):
                            yield (k, m, c["tag"], e, target, arms)

    lost = list(lost_points())
    if lost:

        def size(t):
            k, m, _, _, _, r = t
            val = r["control"]["tests"][k]["predicted"]
            magnitude = abs(m["observed"])
            return (
                "swing" in k,
                abs(val - m["observed"]) / (magnitude + 1e-9)
                if val is not None
                else 1.0,
            )

        k, _, tag, e, t, _ = max(lost, key=size)
        picks.append(
            {
                "tag": tag,
                "event": e,
                "target": t,
                "title": "Protected " + ("dip" if "high_swing" in k else "feature"),
                "feature": k,
            }
        )
    worst = max(
        cases,
        key=lambda c: max(
            fmean(x.values()) - fmean(c["stage"]["parent"]["events"][e].values())
            for e, x in c["stage"]["final"]["events"].items()
        ),
    )
    example = trace(worst, "A local regression", True)
    if (
        worst["features"][example["event"]][example["target"]]["final"]["nmse"]
        > worst["features"][example["event"]][example["target"]]["parent"]["nmse"]
    ):
        picks.append(example)
    return picks or [trace(cases[0], "First variant")]


def data(
    root,
    table,
    summary,
    controls,
    pairs,
    traces,
    aligned=None,
    alternatives=None,
    combined=None,
):
    source = sealed_read(root / "source/parents.json")["tasks"]
    rows = []
    comparisons = []
    if aligned:
        comparisons.append(("aligned", "alignment", aligned))
    if alternatives is not None:
        comparisons.append(("continued", "continuation", alternatives))
    if combined is not None:
        comparisons.append(("joint", "joint", combined))
    queries = dict.fromkeys((k for _, k, _ in comparisons), 0)
    for i, (name, c) in enumerate(sorted(table.items())):
        tag = f"v{i:02d}"
        other = _alternative(root, source[name], c, controls[name])
        shown = [q for q in traces if q["variant"] == tag]
        roster = pairs[name]
        for arm, key, cohort in comparisons:
            c, roster, n = supplement(
                root, source[name], c, roster, cohort.get(name, {}), arm
            )
            queries[key] += n
            shown.extend(tables.traces(tag, c, arm))
        rows.append(
            present(
                c,
                name,
                tag,
                summary["choices"][name],
                summary["controls"]["choices"][name],
                roster,
                shown,
                controls[name],
                other,
            )
        )
    for key, n in queries.items():
        summary[key]["mixed_queries"] = n
    return {
        "cases": rows,
        "examples": examples(rows),
        "key": equations.KEY,
        "stats": summary,
    }
