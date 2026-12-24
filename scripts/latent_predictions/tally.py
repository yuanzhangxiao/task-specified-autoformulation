"""Descriptive denominators for prompt quality, measurements and held-out transfer."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import chain
from math import fsum
from statistics import fmean

from . import measurement as m
from . import questions, selection

MODES = ("primary", "direct")
POLICIES = (
    "all",
    "uniform",
    "four",
    *(mode + "_" + rule for mode in MODES for rule in ("verified", "measurement_only")),
)
DIRECTIONS = selection.RELATIONS


def counts(values):
    stat = Counter(values)
    return {"total": sum(stat.values()), **dict(sorted(stat.items()))}


def eligible(p: dict):
    return not p["issue"] and p["actual"] in DIRECTIONS


def prompt_quality(packets: list[dict], mode: str) -> dict:
    """Count a reused packet once per decoding condition."""
    items = [a for p in packets for a in p["attempts"][mode]]
    grades = [d["isolated"] for d in items]
    relative = [r["fraction"] for r in grades if r.get("fraction") is not None]
    result = {
        "formats": counts(r["status"] for r in items),
        "isolated": counts(r["verdict"] for r in grades),
        "mean_fraction": fmean(relative) if relative else None,
        "tokens": sum(r["tokens"] for r in items),
        "seconds": fsum(r["seconds"] for r in items),
        "prose_over_35": sum(
            any(
                len(v.split()) > 35
                for k, v in r["answer"].items()
                if k.endswith("_prediction")
            )
            for r in items
        ),
    }
    for field, names in (
        ("isolated", ("wave", "read_at", "amplitude")),
        ("field", ("input", "event", "window", "statistic")),
    ):
        pairs = []
        for packet in packets:
            rows = packet["attempts"][mode]
            for p, q in zip(rows[::2], rows[1::2], strict=True):
                if p["seed"] != q["seed"] or (p["side"], q["side"]) != (0, 1):
                    raise ValueError("Mismatched reversal")
                if any(r["status"] != "valid" for r in (p, q)):
                    pairs.append("incomplete")
                    continue
                if not all(p["answer"][k] == q["answer"][k] for k in names):
                    pairs.append("different_test")
                    continue
                key = "predicted" if field == "isolated" else field
                a, b = p["isolated"][key], q["isolated"][key]
                pairs.append(
                    "abstain"
                    if "undetermined" in (a, b)
                    else ("agree" if a == b else "disagree")
                )
        result[field + "_reversals"] = counts(pairs)
    return result


def field_quality(items: list[dict], mode: str) -> dict:
    """One trial per numerical route and draw, including failed requests."""
    observed = list(chain.from_iterable(d["trials"][mode] for d in items))
    used = [r for r in observed if not r["issue"]]
    return {
        "verdicts": counts(r["verdict"] for r in observed),
        "outcomes": counts(r["status"] for r in used),
        "matched_and_correct": sum(
            r["status"] in DIRECTIONS and r["verdict"] == "correct" for r in used
        ),
        "disjoint": sum(r["disjoint"] for r in used),
        "distinct": sum(eligible(r) for r in used),
    }


def paired_quality(rows: list[tuple], mode: str) -> dict:
    """Track legal designs across the two splits without replacing lost tests."""
    checks = Counter()
    for train, validation in rows:
        for a, b in zip(train["trials"][mode], validation["trials"][mode], strict=True):
            if a["verdict"] != "correct":
                continue
            checks[b["verdict"]] += 1
    return {"checked": sum(checks.values()), **checks}


def distribution(item: dict, policy: str):
    if policy in item["choices"]:
        return ((1.0, item["choices"][policy]),)
    rows = item["averages"][policy]
    if abs(fsum(row["probability"] for row in rows) - 1) > 1e-11:
        raise ValueError("Invalid probabilities")
    return tuple((v["probability"], v["result"]) for v in rows)


def information(series: list[tuple], policy: str, part: int) -> dict:
    """Expected counts, giving exactly one unit of mass to each comparison."""
    tally = defaultdict(float)
    sensitivity = [defaultdict(float) for _ in m.TOLERANCES]
    alignment = {k: defaultdict(float) for k in ("all_targets", "recipient")}
    for row in series:
        for probability, record in distribution(row[part], policy):
            if record["issue"]:
                tally[record["issue"]] += probability
                continue
            tally["measured"] += probability
            tally["gap"] += probability * record["gap"]
            tally["disjoint"] += probability * record["disjoint"]
            tally["distinct"] += probability * eligible(record)
            tally[record["status"]] += probability
            for bucket, value in zip(sensitivity, record["sensitivity"], strict=True):
                bucket[value] += probability
            if record["status"] not in DIRECTIONS:
                continue
            tally["one"] += probability
            for scope, output in alignment.items():
                rank = row[1][scope]
                for field in ("best", "practical"):
                    expected = rank[field]
                    outcome = (
                        (expected or "unavailable")
                        if expected not in DIRECTIONS
                        else ("agree" if expected == record["status"] else "contrary")
                    )
                    output[field + "_" + outcome] += probability
    n = len(series)
    return {
        "total": n,
        "mean_per_opportunity": tally["gap"] / n if n else None,
        "mean_given_test": tally["gap"] / tally["measured"]
        if tally["measured"]
        else None,
        "abstained": n - tally["measured"],
        **tally,
        "sensitivity": [dict(s) for s in sensitivity],
        "vs_validation": {k: dict(d) for k, d in alignment.items()},
    }


def transfer(series: list[tuple], policy: str) -> dict:
    """Measure the same train-selected rule on new schedules when supported."""
    out = defaultdict(float)
    for pair in series:
        dist = [distribution(r, policy) for r in pair]
        for (pa, a), (pb, b) in zip(*dist, strict=True):
            if pa != pb or a.get("test") != b.get("test"):
                raise ValueError("Changed a decision using validation")
            if not eligible(a):
                continue
            out["train"] += pa
            if b["issue"]:
                out["absent"] += pa
                continue
            out["repeated"] += pa
            out["same_direction"] += pa * (a["actual"] == b["actual"])
            if a["status"] in DIRECTIONS:
                out["one"] += pa
                out["same_match"] += pa * (a["status"] == b["status"])
                out["other_match"] += pa * (
                    b["status"] in DIRECTIONS and a["status"] != b["status"]
                )
    return dict(out)


def compare(
    cases: list, alternatives: list[str], phase: str, policies=POLICIES
) -> dict:
    """Separate the coordinate control and optional earlier LLM graphs."""
    pairs = [
        tuple(c["scores"][s]["contrasts"][phase][alt] for s in ("train", "val"))
        for c in cases
        for alt in alternatives
    ]
    res = {
        "n": len(pairs),
        "repeated": {p: transfer(pairs, p) for p in policies},
        "llm_transfer": {mode: paired_quality(pairs, mode) for mode in MODES},
    }
    for j, split in enumerate(("train", "val")):
        rows = [pair[j] for pair in pairs]
        res[split] = {
            "directions": {mode: field_quality(rows, mode) for mode in MODES},
            "choices": {p: information(pairs, p, j) for p in policies},
            "all_targets": counts(
                r["all_targets"]["practical"] or "invalid" for r in rows
            ),
            "receiver": counts(r["recipient"]["practical"] or "invalid" for r in rows),
        }
    return res


def totals(book: dict):
    cases = list(book["panels"].values())
    batches = list(book["questions"].values())
    groups = {r: [r] for r in questions.RIVALS}
    groups["distinct"] = [r for r in questions.RIVALS if r != "rescaled"]
    result = {}
    for group, rivals in groups.items():
        questions_ = [b for b in batches if b["rival"] in rivals]
        result[group] = {
            "questions": {mode: prompt_quality(questions_, mode) for mode in MODES}
        }
        for cohort, rows in (
            ("frozen", [r for r in cases if not r["extra"]]),
            ("earlier", [r for r in cases if r["extra"]]),
            ("combined", cases),
        ):
            result[group][cohort] = {
                phase: compare(rows, rivals, phase) for phase in selection.PHASES
            }
    return result
