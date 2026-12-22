"""Summarize change, cost and paired errors without counting arms as new data."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from scripts.coupled_revision import results
from scripts.graph_release import locks
from scripts.protected_rehearsal import detached, policy, run

from . import assessment as a
from . import depth, features, turns

ARMS = (a.BEFORE, *a.POLICIES)


def rows(dest: Path, panel: str, entry: dict, name: str, scores: dict):
    """Read only decisions bound to the verified schedule-only replay."""
    ref = scores["public"]
    folder = dest / panel / "runs" / ref
    given = sealed_read(folder / "decision.json")
    if (
        given["artifact_sha256"] != scores["decision"]
        or entry["first"]["tasks"][name] != scores["decision"]
        or given["receipts"] != run.receipts(folder)
    ):
        raise ValueError("Different first-round work")
    extra = dest / "depth" / panel / "runs" / ref
    follow = sealed_read(extra / "decision.json")
    if follow["artifact_sha256"] != entry["second"]["tasks"][name] or follow[
        "receipts"
    ] != run.receipts(extra):
        raise ValueError("Different incremental work")
    expanded = depth.attach(given, follow)
    if a.arms(expanded) != scores["arms"]:
        raise ValueError("Different selection")
    source = sealed_read(entry["base"] / ref / "decision.json")
    if source["artifact_sha256"] != given["source"]:
        raise ValueError("Different parent")
    return expanded, source["result"], follow


def openings(dest, root, verified):
    obj = {}
    for key, digest in verified["inputs"]["selections"].items():
        first = sealed_read(dest / key / "manifest.json")
        second = sealed_read(dest / "depth" / key / "manifest.json")
        if (
            first["artifact_sha256"] != digest
            or second["artifact_sha256"] != verified["inputs"]["depth"][key]
        ):
            raise ValueError("Unbound comparison")
        origin = root if key == "full" else dest / "splits" / key
        obj[key] = {
            "first": first,
            "second": second,
            "base": origin / "connected" / "runs",
        }
    return obj


def _delta(before, after):
    if before is None:
        return [0, 0, 0]

    def counts(result):
        m = result["rule"]
        return [
            policy.cost(m)[2],
            len(result["equations"]["states"]),
            len(m["model"]["point"]),
        ]

    values = [v - b for v, b in zip(counts(after), counts(before), strict=True)]
    if values not in ([0, 0, 0], [1, 0, 1], [1, 1, 2]):
        raise ValueError("Unaccounted structural or parameter change")
    return values


def _training(model):
    """Additional fitting checks are always on the fitting portion only."""
    if not model:
        return {}
    r = model["report"]
    pairs = r["contrasts"]["pairs"]
    return {
        "interventions": sum(p["adequate"] for p in pairs),
        "pairs": len(pairs),
        "signs": sum(p["sign_ok"] for p in pairs),
        "reversals": sum(bool(p.get("reversal_retained")) for p in r["landmarks"]),
        "parameters": len(model["rule"]["model"]["point"]),
        "states": len(model["equations"]["states"]),
        "terms_total": policy.cost(model["rule"])[2],
    }


def _gains(stats):
    """Keep all opportunity and coverage denominators in the public ledger."""
    attempts = stats["attempts"]
    if stats["failed"] or stats["paired"]["status"] != "matched":
        raise ValueError("Incomplete event coverage requires explicit adjudication")
    totals = features.summarize(stats)
    paired = stats["paired"]
    whole, tests = features._passed(stats)
    return {
        "events": attempts,
        "fallback": len(stats["fallback"]),
        "qualified": len(whole),
        "identified": sum(v for _, v in totals.values()),
        "qualified_any": len(turns.complete(stats, any_predecessor=True)),
        "individual": len(tests),
        "tests": sum(len(t["tests"]) for t in stats["shapes"]),
        "gained": len(paired["gained"]),
        "lost": len(paired["lost"]),
        "any_gained": len(paired["any_gained"]),
        "any_lost": len(paired["any_lost"]),
        "gain_events": len({g[0] for g in paired["gained"]}),
        "loss_events": len({g[0] for g in paired["lost"]}),
        "individual_gained": paired["individual"][0],
        "individual_lost": paired["individual"][1],
    }


def comparison(stats, model, parent, item, before):
    added = _delta(parent, model)
    if stats["events"].keys() != before["events"].keys():
        raise ValueError("Unequal event sets")
    event_delta = [
        fmean(before["events"][k].values()) - fmean(row.values())
        for k, row in stats["events"].items()
    ]
    work = item.get("work", {})
    return {
        "nmse": stats["nmse"],
        "worst": stats["worst"],
        "error_lower": sum(d > 1e-10 for d in event_delta),
        "error_higher": sum(d < -1e-10 for d in event_delta),
        "terms": added[0],
        "added_states": added[1],
        "constants": added[2],
        "changed": int(item.get("selected") is not None),
        "attempted": int(bool(item.get("slots"))),
        "fits": len(item.get("slots", [])),
        **{k: work.get(k, 0) for k in ("calls", "extra", "integrations", "audits")},
        **_gains(stats),
        **_training(model),
    }


def record(row: dict, expanded: dict, parent: dict | None, follow: dict):
    before = row["scores"][a.BEFORE]
    choices = {}
    first = expanded["decisions"].get(depth.SOURCE, {}).get("selected")
    for arm in ARMS:
        which = row["arms"][arm]
        result = parent if which == a.BEFORE else expanded["choices"][which]
        decision = expanded["decisions"].get(arm, {})
        picked = decision.get("selected")
        named = first if arm == depth.SECOND and picked else picked
        mode = named["mode"] if named else "unchanged"
        measurements = comparison(
            row["scores"][which], result, parent, decision, before
        )
        choices[arm] = {
            "id": which,
            "mode": mode,
            "counts": measurements,
            "gains": (picked or {}).get("gains", {}),
            "from_second": bool(arm == depth.SECOND and follow["following"]),
        }
    return {
        "group": row["group"],
        "arms": choices,
        "public": row["public"],
        "deletion": follow.get("deletion"),
        "events": row["rows"],
    }


def collapse(entries):
    """Weight events equally within variant, variants equally within numerical panel."""
    packets = defaultdict(list)
    identities = {}
    for (_, name), row in entries.items():
        if identities.setdefault(name, row["group"]) != row["group"]:
            raise ValueError("Different numerical panel across folds")
        packets[name].append(row)
    if any(
        len(set(ids)) != len(ids)
        for cases in packets.values()
        if (ids := [x for r in cases for x in r["events"]])
    ):
        raise ValueError("Duplicated schedule across folds")
    answer = {}
    for name, packet in packets.items():
        answer[name] = {}
        for arm in ARMS:
            values = [p["arms"][arm]["counts"] for p in packet]
            answer[name][arm] = sum(q["nmse"] * q["events"] for q in values) / sum(
                q["events"] for q in values
            )
    groups = defaultdict(list)
    for name, tag in identities.items():
        groups[tag].append(answer[name])
    return answer, {
        k: {arm: fmean(q[arm] for q in v) for arm in ARMS} for k, v in groups.items()
    }


def paired(scores, arm):
    data = [results.compare(r[a.BEFORE], r[arm]) for r in scores.values()]
    diffs = [r["difference"] for r in data]
    return {
        "n": len(data),
        "mean": fmean(q[arm] for q in scores.values()),
        "delta": fmean(diffs),
        "median_delta": median(diffs),
        "practical": dict(Counter(q["practical"] for q in data)),
        "numeric": dict(Counter(q["numeric"] for q in data)),
        "smallest_improvement": min(diffs),
        "largest_improvement": max(diffs),
        "worst_deletion": (sum(diffs) - max(diffs)) / (len(diffs) - 1)
        if len(diffs) > 1
        else None,
    }


def summary(entries):
    variants, numeric = collapse(entries)
    totals = {}
    for arm in ARMS:
        attempted = [d["arms"][arm] for d in entries.values()]
        counts = Counter()
        for q in attempted:
            counts.update(
                {k: v for k, v in q["counts"].items() if k not in {"nmse", "worst"}}
            )
        totals[arm] = {
            "variants": paired(variants, arm),
            "panels": paired(numeric, arm),
            "worst": max(q["counts"]["worst"] for q in attempted),
            "counts": dict(counts),
            "modes": dict(Counter(q["mode"] for q in attempted)),
            "second": sum(q["from_second"] for q in attempted),
        }
    return totals


def build(root: Path, dest: Path, omitted: bool = False):
    scope = "omitted" if omitted else "fitted"
    verification, assessment = a.read(dest / scope)
    sources = openings(dest, root, verification)
    tasks = {}
    for (f, name), row in assessment.items():
        data = rows(dest, f, sources[f], name, row)
        tasks[f, name] = record(row, *data)
    totals = summary(tasks)
    table = {f: {k: v for (g, k), v in tasks.items() if g == f} for f in sources}
    return sealed_write(
        dest / "results" / (scope + ".json"),
        locks.plain(
            {
                "evidence": verification["artifact_sha256"],
                "source": detached._digest(Path(__file__)),
                "summary": totals,
                "tasks": table,
            }
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--dest", type=Path, required=True)
    cli.add_argument("--omitted", action="store_true")
    result = build(**vars(cli.parse_args()))
    for k, v in result["summary"].items():
        q = v["counts"]
        print(
            k,
            v["variants"]["mean"],
            q["qualified"],
            q["gained"],
            q["lost"],
            q["fits"],
            v["modes"],
        )
