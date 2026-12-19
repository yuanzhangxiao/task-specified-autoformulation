"""Evaluate the locked exploratory timing comparison without changing any choice."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release, replay, score_panel

from . import isolation, results, retrospective, score, strict, strict_score, timing


def _verify_output(baseline, after, names):
    if baseline["status"] != "forecast" or after["status"] != "forecast":
        return 0
    for n in names:
        if baseline["predicted"][n] != after["predicted"][n]:
            raise ValueError("Protected forecast changed")
    return sum(len(baseline["predicted"][n]) for n in names)


def _score_events(model, lookup, ids, source, new, target):
    """Recheck the entire omitted fold, keeping warnings and explicit failures."""
    protected = set(model["contract"]["targets"]) - {target}
    tested = 0
    issued = {}
    for i in ids:
        old = source["original"]["events"][i]
        event = replay.score(
            lookup[i],
            old["route"],
            model["fit"]["scales"],
            lambda ev: strict_score._predict(model, ev),
        ) | {"fold": old["fold"]}
        new["events"][i] = event
        tested += _verify_output(old, event, protected)
        if event["status"] == "forecast":
            issued[i] = event
    return tested, retrospective.check_omitted(
        list(lookup.values()), issued, model["contract"], model["fit"]["scales"]
    ) if issued else None


def _review(trial: dict):
    info = trial["fit"]
    return {
        "status": info["status"],
        "slot": trial["slot"],
        "evaluations": info.get("evaluations", 0),
        "jacobians": info.get("diagnostics", {}).get("jacobians", 0),
        "replays": len(info.get("diagnostics", {}).get("checks", [])),
        "audit": results._compact(trial["record"]["audit"])
        if trial["record"]
        else None,
    }


def one(root, base, path, trial, manifest, stamp, previous):
    """Reconstruct an earlier choice. Replay only after verifying the new decision."""
    _, rows = release.packet(path)
    lookup = {r["trajectory_id"]: r for r in rows}
    name = path.name
    source = sealed_read(root / "strict-scores" / f"scores-{name}.json")
    if source["plan"] != previous["plan"]:
        raise ValueError("Mismatched earlier readout")
    source = source["value"]
    current = source["strict"]
    new = {k: dict(current[k]) for k in ("fits", "events", "checks")}
    records = {}
    for key, split in stamp["cases"][name].items():
        ex, first = score._load(path, root / "study", base, key, stamp)
        second = sealed_read(root / "strict" / name / key / "isolated.json")
        step = sealed_read(trial / name / key / "timing.json")
        if (
            step["artifact_sha256"] != manifest["results"][name][key]
            or step["second"] != second["artifact_sha256"]
            or step["export"] != ex["artifact_sha256"]
            or current["fits"][key]["exact"] != step["second"]
        ):
            raise ValueError("Changed basis")
        a = second["primary"]
        if a is None:
            if step["status"] != "unchanged" or step["selected"] or step["attempts"]:
                raise ValueError("Unexpected selection")
            continue
        parent = ex["payload"]["choice"]["model"]
        prior = strict.compare(parent, first, second)["strict"]
        if (prior["id"] if prior else "original") != current["fits"][key]["chosen"]:
            raise ValueError("Different exact policy")
        chosen = timing.select(prior, step["attempts"])
        if (chosen["id"] if chosen else None) != step["selected"]:
            raise ValueError("Different timing policy")
        changed = chosen is not prior
        entry = {
            "previous": step["previous"],
            "selected": step["selected"],
            "action": step["status"],
            "changed": changed,
            "samples": 0,
            "before": results._compact(prior["audit"]) if prior else None,
            "after": results._compact(chosen["audit"]) if chosen else None,
            "attempts": [_review(x) for x in step["attempts"]],
        }
        if changed:
            m = chosen["model"]
            if (
                not isolation.unchanged_except(parent, m, second["permitted"])
                or not (
                    isolation.verify(parent, m, chosen["audit"], a["target"])["passed"]
                )
            ):
                raise ValueError("Upstream structure changed")
            new["fits"][key] = dict(current["fits"][key], chosen=chosen["id"])
            if split["omit"]:
                tested, check = _score_events(
                    m, lookup, split["omit"], source, new, a["target"]
                )
                entry["samples"] = tested
                if check:
                    new["checks"][key] = check
                else:
                    new["checks"].pop(key, None)
            else:
                entry["model"] = m
                entry["example"] = results.example(
                    {"original": parent, "timing": m}, rows
                )["models"]["timing"]
        records[name + "/" + key] = entry
    checked = score.summarize(new["events"], new["fits"]) | {"checks": new["checks"]}
    return {
        "original": source["original"],
        "strict": current,
        "timing": checked,
        "records": records,
    }


def _summarize(cases):
    records = {k: v for x in cases.values() for k, v in x["records"].items()}
    stats = {}
    ledger = {}
    for a in ("original", "strict", "timing"):
        table = {name: case[a] for name, case in cases.items()}
        selected = [
            v
            for name, case in table.items()
            for v in case["events"].values()
            if name + "/" + v["fold"] in records
        ]
        ledger[a] = selected
        pairs = [results._paired(case["original"], case[a]) for case in cases.values()]
        stats[a] = {
            "total": score_panel.total(table),
            "features": retrospective.counts(
                [q for c in table.values() for q in c["checks"].values()]
            ),
            "paired": results._matched(ledger["original"], selected),
            "pairs": {k: sum(v[k] for v in pairs) for k in pairs[0]},
            "panels": {n: c["stats"] for n, c in table.items()},
        }
    return {
        "records": records,
        "totals": stats,
        "actions": dict(Counter(v["action"] for v in records.values())),
        "exact_to_timing": results._matched(ledger["strict"], ledger["timing"]),
    }


def run(out: Path, root: Path, base: Path, trial: Path, paths: list[Path]):
    manifest, stamp = timing.verified(root, trial, paths)
    previous = sealed_read(root / "strict-scores" / "summary.json")
    if (
        previous["decisions"] != manifest["first"]
        or previous["strict"] != manifest["second"]
    ):
        raise ValueError("Changed source decisions")
    with _lock(out):
        code = [
            Path(__file__),
            Path(results.__file__),
            Path(strict_score.__file__),
            Path(score.__file__),
            Path(retrospective.__file__),
        ]
        pin = locks.pin(
            out,
            {
                "trial": manifest["artifact_sha256"],
                "previous": previous["artifact_sha256"],
            },
            {
                "timing": timing.implementation(),
                "code": {x.name: content_hash(x.read_text()) for x in code},
            },
        )
        cases = {}
        for path in sorted(paths):
            cases[path.name] = locks.stage(
                out,
                "scores-" + path.name,
                pin,
                lambda path=path: one(
                    root, base, path, trial, manifest, stamp, previous
                ),
            )
        overall = _summarize(cases)
        for arm in ("original", "strict"):
            if overall["totals"][arm]["total"] != previous["results"][arm]["total"]:
                raise ValueError("Changed earlier counts")
        table = {n: results._scored(root, n) for n in cases}
        rows = results._event_records(table)
        for entry in rows:
            r = cases[entry["packet"]]["timing"]
            v = r["events"][entry["event"]]
            entry.update(
                timing=v.get("nmse"),
                timing_status=v["status"],
                timing_model=r["fits"][entry["fold"]]["chosen"],
            )
        results._csv(out / "omissions.csv", rows)
        return sealed_write(
            out / "summary.json",
            overall | {"plan": pin, "trial": manifest["artifact_sha256"]},
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parents", "trial", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    summary = run(args.out, args.root, args.parents, args.trial, args.paths)
    print(summary["artifact_sha256"], summary["actions"], summary["exact_to_timing"])
