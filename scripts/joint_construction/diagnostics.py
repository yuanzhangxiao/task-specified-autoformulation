"""Reproduce the event scores and record where requirements first lost support.

This module is downstream of the immutable predictions. Diagnostic comparisons
only. Nothing in this file is consulted by construction, fitting or selection.
"""

from __future__ import annotations

import csv
import io
import math
from collections import Counter
from statistics import fmean, median, pstdev

from scripts.feedback_paths import graph
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_fitting import ledger

from . import bounds, deploy, panel, requirements, training


def loss(truth: dict, curve: dict, scales: dict) -> dict:
    """Independent scalar arithmetic on each complete post-start curve."""
    ids.exact(curve, set(truth))
    ids.exact(scales, set(truth))
    result = {}
    for name, v in truth.items():
        if (
            len(v) < 2
            or len(curve[name]) != len(v)
            or v[0] != curve[name][0]
            or scales[name] <= 0
            or not math.isfinite(scales[name])
        ):
            raise ValueError("Missing clock value, scale or start")
        avg = fmean(
            ((a - b) / scales[name]) ** 2
            for a, b in zip(v[1:], curve[name][1:], strict=True)
        )
        if not math.isfinite(avg):
            raise ValueError("Nonfinite error")
        result[name] = avg
    return result


def close(a: float, b: float):
    if not math.isclose(a, b, rel_tol=2e-12, abs_tol=1e-27):
        raise ValueError(f"Independent arithmetic differs ({a} vs {b})")


def events(
    name: str, decision: dict, fit: list[dict], qs: dict, answers: dict, outputs: dict
):
    """Join by slot. Reject duplication before taking any means."""
    rows = []
    schedules = {r["slot"]: r["schedule"] for r in qs["batch"]}
    truth = {r["slot"]: r for r in answers["truth"]["answers"]}
    scales = {
        k: pstdev(t for row in fit for t in row["targets"][k])
        for k in fit[0]["targets"]
    }
    for k, scale in scales.items():
        close(scale, decision["settings"]["sd"][k])
    if (
        len(schedules) != len(qs["batch"])
        or len(schedules) != deploy.EVENTS
        or len(truth) != len(answers["truth"]["answers"])
        or not schedules.keys() == truth.keys() == outputs.keys()
    ):
        raise ValueError("Changed set of events")
    choices = decision["choices"]
    ids.exact(answers["scores"], set(choices))
    for arm, rec in choices.items():
        scores = answers["scores"][arm]
        if len(scores) != len(schedules) or {r["slot"] for r in scores} != set(
            schedules
        ):
            raise ValueError("Missing or duplicated scores")
        for entry in scores:
            slot = entry["slot"]
            obs = truth[slot]
            reply = outputs[slot]
            model = reply["forecasts"][arm]
            primary = not model["curve"]["fallback"]
            if (
                entry["system"] != name
                or entry["status"] != "valid"
                or entry["event"] != obs["event"]
                or entry["fallback"] == primary
                or model["selected"] != rec["key"]
                or model["supported"] != (rec["supported"] and primary)
                or reply["design"] != ids.content_hash(schedules[slot])
                or schedules[slot]["time"] != model["curve"]["time"]
            ):
                raise ValueError("Misaligned forecast, task or support flag")
            result = loss(obs["targets"], model["curve"]["targets"], scales)
            for t, v in result.items():
                close(entry["per_output"][t], v)
            close(entry["nmse"], fmean(result.values()))
            rows.append(
                {
                    "system": name,
                    "policy": arm,
                    "model": rec["key"],
                    "grade": rec["grade"],
                    "cited_all": decision["coverage"]["cited_all_bullets"],
                    "supported": model["supported"],
                    "fit_nmse": rec["loss"],
                    "event": obs["event"],
                    "slot": slot,
                    "served": model["served"],
                    "fallback": not primary,
                    "start_outside": entry["start_outside"],
                    "input_outside": entry["command_outside"],
                    "validation_nmse": entry["nmse"],
                    "per_output": entry["per_output"],
                }
            )
    return rows


def grade(models: dict, key: str) -> str:
    return (
        panel.candidate(models[key]).grade("protected")
        if key in models
        else "ineligible"
    )


def slots(name: str, assignment: ledger.Assignment, item: dict, fit: list[dict]):
    """Track the original and final endpoints, irrespective of later selection."""
    b = assignment.brief
    needs = requirements.read(b, item["reading"]["claims"])
    obs = bounds.observe(b, fit, clean=True)
    models = item["models"]
    rows = []
    for arm, names in assignment.rosters.items():
        for key in names:
            attempt = assignment.records[key]
            structure = graph.restore(b, attempt["option"]["model"])
            screen = bounds.screen(structure, obs)
            gaps = requirements.gaps(structure, needs, obs)
            rec = item["attempts"][key]
            alt = key if rec["choice"] == "base" else key + "+"
            first, second = grade(models, key), grade(models, alt)
            if bool(rec["issues_before"]) != (first == "ineligible") or bool(
                rec["issues_after"]
            ) != (second == "ineligible"):
                raise ValueError("Unexpected fitted eligibility")
            if arm == "J" and screen["excluded"]:
                raise ValueError("Excluded joint fit")
            a = attempt["result"]["work"]
            r = rec["work"]
            rows.append(
                {
                    "system": name,
                    "arm": arm,
                    "slot": key,
                    "origin": attempt["option"]["origin"],
                    "label": attempt["option"]["label"],
                    "structure": structure.key,
                    "start": attempt["option"]["start"],
                    "missing": ",".join(
                        f"{n.kind}({n.source},{n.target})" for n in gaps
                    ),
                    "monotone_nmse_floor": screen["lower_bound"],
                    "order_reversals": len(screen["reversals"]),
                    "exact_match_excluded": screen["excluded"],
                    "first_grade": first,
                    "returned_grade": second,
                    "first_loss": models.get(key, {}).get("loss"),
                    "returned_loss": models.get(alt, {}).get("loss"),
                    "retained_pass": "supported" in (first, second),
                    "first_evaluations": a["local"] + a["rollout"],
                    "first_checks": a["audits"],
                    "additional_evaluations": r["local"] + r["rollout"],
                    "additional_checks": r["audits"],
                }
            )
    return rows


def estimates(data: list[dict], expected: int = deploy.EVENTS):
    """Always equal weight by event, then by system. Keep matched denominators."""
    view = {}
    for row in data:
        p, c, e = row["policy"], row["system"], row["event"]
        series = view.setdefault(p, {}).setdefault(c, {})
        if e in series:
            raise ValueError("Duplicated result")
        series[e] = row
    table = {}
    for policy, by_system in sorted(view.items()):
        if any(len(s) != expected for s in by_system.values()):
            raise ValueError("Incomplete result")
        systems = {}
        for c, s in by_system.items():
            items = list(s.values())
            one = items[0]
            if any(
                len({r[k] for r in items}) != 1 for k in ("model", "grade", "fit_nmse")
            ):
                raise ValueError("Changed decisions by event")
            systems[c] = {
                "model": one["model"],
                "training": one["fit_nmse"],
                "validation": fmean(r["validation_nmse"] for r in items),
                "supported": all(r["supported"] for r in items),
                "fallbacks": sum(r["fallback"] for r in items),
                "checklist": one["grade"] == "supported",
            }
        vals = [r["validation"] for r in systems.values()]
        table[policy] = {
            "systems": systems,
            "mean": fmean(vals),
            "median": median(vals),
            "train": fmean(r["training"] for r in systems.values()),
            "supported": sum(r["supported"] for r in systems.values()),
            "checklist": sum(r["checklist"] for r in systems.values()),
            "fallbacks": sum(r["fallbacks"] for r in systems.values()),
        }
    return table


def contrast(table: dict, left: str, right: str):
    """A sensitivity range leaving one system out. No independence claim."""
    a, b = (table[p]["systems"] for p in (left, right))
    keys = sorted(a.keys() & b.keys())
    if not keys:
        raise ValueError("No common tasks")
    av, bv = ([row[k]["validation"] for k in keys] for row in (a, b))
    delta = [x - y for x, y in zip(av, bv, strict=True)]
    kept = (
        [fmean(delta[:i] + delta[i + 1 :]) for i in range(len(delta))]
        if len(delta) > 1
        else []
    )
    return {
        "left": left,
        "right": right,
        "systems": keys,
        "before": fmean(av),
        "after": fmean(bv),
        "reduction": fmean(delta),
        "omit_each": dict(zip(keys, kept, strict=True)) if kept else {},
    }


def opportunities(attempts: list[dict]) -> dict:
    """Count distinct structures, separating a change in parameters from a new graph.

    Structure, exact reproduction and checklist success are different questions.
    Count a structure once if any start works. Do not assume that one of the
    tests implies any other test. No parent or unmeasured offer enters here.
    """
    samples = {}
    for r in attempts:
        members = samples.setdefault((r["system"], r["structure"]), {})
        if r["start"] in members:
            raise ValueError("Repeated fitting start")
        members[r["start"]] = r
    if not samples or len({r["arm"] for r in attempts}) != 1:
        raise ValueError("Expected one construction method")
    counts = Counter()
    for models in samples.values():
        checks = {(r["missing"], r["exact_match_excluded"]) for r in models.values()}
        if len(checks) != 1:
            raise ValueError("Structural checks varied with fitted coefficients")
        gaps, excludes = next(iter(checks))
        eligible = any(r["first_grade"] != "ineligible" for r in models.values())
        first = any(r["first_grade"] == "supported" for r in models.values())
        after = any(r["returned_grade"] == "supported" for r in models.values())
        counts.update(
            {
                "graphs": 1,
                "witness": int(not gaps),
                "exact_excluded": int(excludes),
                "both": int(not gaps and not excludes),
                "original_eligible": int(eligible),
                "original_pass": int(first),
                "original_pass_and_excluded": int(first and excludes),
                "original_pass_and_screened_in": int(
                    first and not gaps and not excludes
                ),
                "refit_pass": int(after),
                "pass_at_either": int(first or after),
                "recovered_only": int(after and not first),
                "lost_without_retention": int(first and not after),
            }
        )
    return dict(counts)


def partition(table: dict, left: str, right: str) -> list[dict]:
    """Decompose the full difference using the same systems on both sides."""
    a, b = (table[k]["systems"] for k in (left, right))
    if not a or a.keys() != b.keys():
        raise ValueError("Pairing needs two complete policy rosters")
    labels = {(a[k]["supported"], b[k]["supported"]) for k in a}
    rows = []
    for pair in sorted(labels, reverse=True):
        systems = sorted(k for k in a if (a[k]["supported"], b[k]["supported"]) == pair)
        before, after = (fmean(t[k]["validation"] for k in systems) for t in (a, b))
        rows.append(
            {
                "left": left,
                "right": right,
                "before_pass": pair[0],
                "after_pass": pair[1],
                "systems": ", ".join(systems),
                "n": len(systems),
                "before_nmse": before,
                "after_nmse": after,
                "contribution": (before - after) * len(systems) / len(a),
            }
        )
    for side, field in ((left, "before_nmse"), (right, "after_nmse")):
        close(table[side]["mean"], math.fsum(r[field] * r["n"] for r in rows) / len(a))
    return rows


def reports(src: training.Sources, pin: str):
    """Read the externally pinned result chain and verify each event independently."""
    root = src.root
    scores = ids.read(root / "scores/manifest.json", pin)
    book = ids.read(root / "lock.json", scores["lock"])
    requests = ids.read(root / "requests/manifest.json", scores["requests"])
    replies = ids.read(root / "predictions/manifest.json", scores["predictions"])
    decisions = deploy.decisions(src, book["selection"])
    tasks = ledger.load(src.original, root / "fits", panel.JOINT)
    if (
        any(
            set(t["tasks"]) != set(decisions) for t in (scores, book, requests, replies)
        )
        or scores["lock"] != requests["lock"]
        or scores["lock"] != replies["lock"]
        or replies["request"] != scores["requests"]
        or book["runtime"] != deploy.runtime(src)
    ):
        raise ValueError("Mixed studies")
    result, analysis, lookup = [], [], {}
    for assignment in tasks:
        k = assignment.key
        b, p = decisions[k]
        name = book["tasks"][k]["system"]
        if name in lookup:
            raise ValueError("Duplicated system")
        _, _, series = src.original.training(k, b, p["parent"])
        req = ids.read(root / "requests" / k / "questions.json", requests["tasks"][k])
        rsp = ids.read(root / "predictions" / k / "curves.json", replies["tasks"][k])
        truth = ids.read(root / "scores" / k / "results.json", scores["tasks"][k])
        if (
            truth["predictions"] != scores["predictions"]
            or req["lock"] != scores["lock"]
            or rsp["request"] != req[ids.DIGEST]
            or any(x["key"] != k for x in (truth, rsp, req, p))
        ):
            raise ValueError("Different event ledger")
        outcome = events(
            name, p, series["rows"], req["request"], truth, rsp["responses"]
        )
        result.extend(outcome)
        analysis.extend(slots(name, assignment, p, series["rows"]))
        nomination = ids.read(root / "fits" / k / "nominations.json", p["nominations"])
        lookup[name] = (
            b,
            p,
            nomination,
            req["request"],
            rsp["responses"],
            truth["truth"],
        )
    return result, analysis, lookup


def csv_table(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("Empty export")
    stream = io.StringIO()
    out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    for row in rows:
        safe = {
            k: (
                "'" + v
                if isinstance(v, str) and v.lstrip().startswith(("=", "-", "+", "@"))
                else v
            )
            for k, v in row.items()
        }
        out.writerow(safe)
    return stream.getvalue()


def summary(results, analysis, lookup):
    table = estimates(results)
    primary = panel.MAIN + "/primary"
    totals = sum(
        (Counter(x[2]["evidence"]["counts"]) for x in lookup.values()), Counter()
    )
    compare = [
        ("H-old", "H-protected-old"),
        ("H-old", "J/primary"),
        ("H+/primary", "J+/primary"),
        ("H-old", primary),
        ("J/primary", "J+/primary"),
        ("HJ/primary", primary),
    ]
    if panel.MAIN + "/scientific" in table:
        compare.append((primary, panel.MAIN + "/scientific"))
    return locks.plain(
        {
            "table": table,
            "counts": dict(totals),
            "contrasts": [contrast(table, *c) for c in compare],
            "origins": dict(Counter(r["origin"] for r in analysis if r["arm"] == "J")),
        }
    )
