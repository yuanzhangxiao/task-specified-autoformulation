"""Descriptive attribution on a scored lock. No inputs to forecast decisions."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from math import fsum, isclose
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.scratch_transfer import recount as old
from scripts.scratch_transfer import registry
from scripts.scratch_transfer.statistics import comparison

from . import profiles, recount

PROTECTED = {
    "backup": "routed",
    "invariant": "routed",
    "shield": "routed",
    "combined": "compact",
}
LINE = ("routed", "polish", "direct", "compact", "combined")
ARMS = (*profiles.PRIMARY, *PROTECTED)


def compare_responses(first, second):
    """The original primary and its diagnostics must survive adding backups."""
    if first["design"] != second["design"]:
        raise ValueError("Changed schedule")
    a, b = first["forecast"], second["forecast"]
    if a["selected"] != b["selected"] or a["issues"] != b["issues"]:
        raise ValueError("Different primary attempt")
    if not a["issues"]:
        if a != b or b["served"] != b["selected"] or b["curve"]["fallback"]:
            raise ValueError("Changed valid forecast")
    elif (
        not a["curve"]["fallback"]
        or not b["curve"]["fallback"]
        or a["supported"]
        or b["supported"]
        or a["served"] != "persistence"
        or b["served"] == b["selected"]
    ):
        raise ValueError("Invalid substitution")


def category(same, cut):
    """Separate an adopted cut from displacement of further full starts."""
    if same:
        return "shared"
    return "adopted_cut" if cut else "different_without_cut"


def _situation(before, after):
    if before is None or after is None:
        return "not_comparable"
    if before == after:
        return "equal"
    return "smaller" if tuple(after) < tuple(before) else "larger"


def _cell(folder, key, rep, rows, scores, profile, training):
    forecasts = {}
    models = {}
    design = None
    for arm in ARMS:
        tag = f"{arm}.s{rep}"
        name = f"{PROTECTED.get(arm, arm)}.s{rep}"
        table = old._locked(folder / key / tag / "forecasts.json", rows[key, tag])
        responses = table["responses"]
        measured = scores[tag]["events"]
        roles = {slot: v["design"] for slot, v in responses.items()}
        if (
            not roles
            or (design is not None and roles != design)
            or set(roles) != set(measured)
        ):
            raise ValueError("Inconsistent design rows")
        design = roles
        detail = profile[name]
        if (
            training[tag]["model"] != table["model"]
            or detail["model"] != training[name]["model"]
        ):
            raise ValueError("Different model lock")
        for slot, v in responses.items():
            f = v["forecast"]
            e = measured[slot]
            if (
                f["selected"] != detail["primary"]
                or recount.service(f) != e["route"]
                or f["supported"] != e["supported"]
                or f["issues"] != e["issues"]
            ):
                raise ValueError("Incorrect serving receipt")
        forecasts[arm] = responses
        if arm in PROTECTED:
            for slot in roles:
                compare_responses(forecasts[PROTECTED[arm]][slot], responses[slot])
        else:
            models[arm] = {
                "primary": detail["primary"],
                "size": detail["size"],
                "formal": detail["supported"],
                "boundary": detail["boundary"]["status"],
                "floor": detail["history"]["bound"]
                if detail["history"] is not None
                else None,
                "training_loss": detail["training_nmse"],
                "score": scores[tag]["nmse"],
                "failed": sum(e["fallback"] for e in measured.values()),
                "issues": dict(
                    Counter(k for e in measured.values() for k in e["issues"])
                ),
            }
    cut = training[f"compact.s{rep}"]["reduced"]

    def primary(name):
        return models[name]["primary"]

    how = category(primary("direct") == primary("compact"), cut)
    if how == "shared" and forecasts["direct"] != forecasts["compact"]:
        raise ValueError("Non-reproducible common point")
    return {
        "key": key,
        "rep": rep,
        "models": models,
        "category": how,
        "size_change": _situation(models["routed"]["size"], models["compact"]["size"]),
        "scores": {a: scores[f"{a}.s{rep}"]["nmse"] for a in ARMS},
        "events": {a: scores[f"{a}.s{rep}"]["events"] for a in ARMS},
    }


def component(records, arm, baseline, count):
    """Positive contributions are adverse. Normalize by all assignments."""
    return {
        "records": len(records),
        "systems": len({r["key"] for r in records}),
        "contribution": fsum(r["scores"][arm] - r["scores"][baseline] for r in records)
        / count,
    }


def _check(a, b):
    if not isclose(a, b, abs_tol=1e-11, rel_tol=1e-10):
        raise ValueError("Accounting mismatch")


def attribution(records):
    """The sum telescopes. The decomposition is explicitly order dependent."""
    if not records:
        raise ValueError("Need a complete issued panel")
    n = len(records)
    ordered = {
        a + "-" + b: component(records, a, b, n)["contribution"]
        for a, b in zip(LINE[1:], LINE[:-1], strict=True)
    }
    total = component(records, LINE[-1], LINE[0], n)["contribution"]
    _check(fsum(ordered.values()), total)
    groups = defaultdict(list)
    for row in records:
        groups[row["category"]].append(row)
    cuts = {k: component(rows, "compact", "direct", n) for k, rows in groups.items()}
    _check(fsum(r["contribution"] for r in cuts.values()), ordered["compact-direct"])
    return {"combined-routed": total, "sequence": ordered, "compact-direct": cuts}


def failures(records, arm):
    """All deployments affected by the same primary's rejection."""
    base = PROTECTED[arm]
    events = []
    denominator = []
    for r in records:
        a, b = r["events"][arm], r["events"][base]
        if set(a) != set(b):
            raise ValueError("Different service requests")
        for slot, event in b.items():
            alt = a[slot]
            denominator.append(event["nmse"])
            if event["route"] == "primary":
                if alt["route"] != "primary" or alt["nmse"] != event["nmse"]:
                    raise ValueError("Unchanged primary rescored differently")
                continue
            change = comparison(alt["nmse"], event["nmse"])
            events.append(
                {
                    "system": r["key"],
                    "rep": r["rep"],
                    "slot": slot,
                    "before": event["nmse"],
                    "after": alt["nmse"],
                    "route": alt["route"],
                    "issues": event["issues"],
                    **change,
                }
            )
    before = fsum(r["before"] for r in events)
    after = fsum(r["after"] for r in events)
    den = fsum(denominator)
    shift = (after - before) / len(denominator)
    _check(shift, component(records, arm, base, len(records))["contribution"])
    return {
        "all": len(denominator),
        "affected": len(events),
        "distinct_requests": len({(r["system"], r["slot"]) for r in events}),
        "systems": len({r["system"] for r in events}),
        "previous_error_share": before / den if den else None,
        "conditional_relative": after / before - 1 if before else None,
        "panel_contribution": shift,
        "route": dict(Counter(r["route"] for r in events)),
        "outcome": dict(Counter(r["outcome"] for r in events)),
        "events": events,
    }


def structure(records, arm):
    summary = defaultdict(Counter)
    totals = Counter()
    for r in records:
        a = r["models"][arm]
        if a["size"] is not None:
            totals["models"] += 1
            for k, v in zip(
                ("hidden", "processes", "parameters"), a["size"], strict=True
            ):
                totals[k] += v
        s = summary[a["boundary"]]
        s["records"] += 1
        s["affected"] += a["failed"] > 0
        s["failures"] += a["failed"]
        s["scheduled"] += len(r["events"][arm])
    return {
        "total_size": dict(totals),
        "boundary": {k: dict(v) for k, v in summary.items()},
    }


def run(root: Path, score: str, profile: str):
    """Reconstruct from independent external score and model-profile seals."""
    folder = root / "analysis"
    report = ids.read(folder / "recount.json", score)
    data = ids.read(folder / "profiles.json", profile)
    train = ids.read(folder / "training.json", report["inputs"]["assigned"])
    lock = old._locked(root / "issued/lock.json", report["inputs"]["issued"])
    rows = {(r["id"], r["arm"]): r["sha256"] for r in lock["records"]}
    if (
        data["training"] != train["training"]
        or len(rows) != len(lock["records"])
        or not set(data["systems"]) == set(train["cases"]) == set(report["cases"])
    ):
        raise ValueError("Mismatched panels")
    records = [
        _cell(
            root / "issued",
            key,
            i,
            rows,
            scores,
            data["systems"][key]["models"],
            train["cases"][key],
        )
        for key, scores in report["cases"].items()
        for i in registry.REPS
    ]
    service = {a: failures(records, a) for a in PROTECTED}
    relative = attribution(records)
    for pair, v in relative["sequence"].items():
        _check(v, report["summary"]["comparisons"][pair]["nmse"]["mean_change"])
    output = {
        "recount": score,
        "profiles": profile,
        "code": ids.sha(Path(__file__)),
        "service": service,
        "attribution": relative,
        "sizes": dict(Counter(r["size_change"] for r in records)),
        "structure": {arm: structure(records, arm) for arm in profiles.PRIMARY},
        "assignments": [{k: v for k, v in r.items() if k != "events"} for r in records],
    }
    tag = ids.write(folder / "ledger.json", output)[ids.DIGEST]
    return {
        "ledger": tag,
        "assignments": len(records),
        "size": output["sizes"],
        "affected": {k: v["affected"] for k, v in service.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("score")
    parser.add_argument("profile")
    print(json.dumps(run(**vars(parser.parse_args())), sort_keys=True))


if __name__ == "__main__":
    main()
