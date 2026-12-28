"""Account for every start and finding, independently of whether it was selected."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import (
    choices,
    decisions,
    diagnosis,
    experiment,
    forecast,
    guard,
    panels,
    priority,
)

ARMS = (*priority.ARMS, guard.NAME)


def prospect(p, summary, trials, arm, second):
    """One forecast even when the checklist cannot support an interpretation."""
    decision = summary["decisions"][p["panel"] + "/" + arm]
    chosen = decision["complete"]["primary"]
    partial = decision["declared"]
    name = chosen["key"]
    row, _ = choices.extract(p, trials, name, arm == "original")
    start = p["selection"]
    before = p["rows"][start]
    note = trials.get(name, {}).get("option", {})
    extra = partial["scientific"]
    if arm == "original":
        before = before | {"checks": before.get("coarse") or before["checks"]}
    changes = decisions.differences(before["checks"], row["checks"])
    if not changes["protected"]:
        raise ValueError("Forecast lost a supported finding")
    return {
        "method": arm,
        "entry": start,
        "chosen": name,
        "selected_from": "new"
        if name in trials
        else "same"
        if name == start
        else "other",
        "source": note.get("source"),
        "operator": note.get("family"),
        "round": (1 + int(name.split("-")[1]) // priority.WIDTH)
        if name in trials
        else None,
        "old_structure": note.get("key") in set(p["keys"].values()) if note else None,
        "starting_loss": before["loss"],
        "train": chosen["loss"],
        "coarse": row.get("original_grade", row["grade"]),
        "grade": chosen["grade"],
        "covered": p["covered"],
        "endorsement": chosen["supported"],
        "supported_any": bool(extra),
        "scientific_choice": extra["key"] if extra else None,
        "scientific_loss": extra["loss"] if extra else None,
        "in_band": bool(partial["checklist_in_band"]),
        "reference": decision["complete"]["reference"]["key"],
        "initial_n": len(p["rows"]),
        "final_n": len(partial["qualified"]),
        "band": len(partial["band"]),
        "floor": min(
            [x["loss"] for x in p["rows"].values()]
            + [v["loss"] for v in choices.protected(trials).values()]
        ),
        "hidden": row["cost"][0],
        "processes": row["cost"][1],
        "complexity": row["cost"][2],
        "initial_hidden": before["cost"][0],
        "initial_processes": before["cost"][1],
        "checks": len(row["checks"]),
        "newly_passed": len(changes["passed"]),
        "conflicts": sum(f["status"] == "conflict" for f in row["checks"]),
        "unresolved": sum(f["status"] == "unresolved" for f in row["checks"]),
        "adapted": second.get("adapt"),
        "charged": len(trials),
    }


def analyze(p: dict, summary: dict, entry: dict, obtain):
    """One subject can have several roles. Never count it twice within a cohort."""
    result = defaultdict(list)
    main = {}
    for name, info in sorted(entry.items()):
        origin = p["rows"][name]
        roles = info["roles"]
        design = {
            "parent": name,
            "operational": "primary" in roles,
            "stratum": next((v for v in roles if v in decisions.FAILURES), None),
            "route": "route" in roles,
            "starting_grade": origin["grade"],
        }
        result["interventions"].append(
            {
                **design,
                "action": info["action"],
                "menu_size": info.get("size", 0),
                **{
                    k: info.get("counts", {}).get(k, 0)
                    for k in ("emitted", "stock_regressions", "response_regressions")
                },
            }
        )
        if info["action"] != "construct":
            continue
        groups = {arm: obtain(name, arm) for arm in ARMS}
        static = groups["static"][0]
        for arm, (records, tags) in groups.items():
            identifier = design | {"method": arm}
            stats = diagnosis.summarize(origin, p["rows"], records)
            changed = diagnosis.report_hit(stats, records, static, p, tags[1])
            k = changed["best_slot"]
            r = records[k] if k else None
            changed["full_endorsement"] = bool(k and p["covered"])
            changed["coarse_pass"] = bool(
                r and r["assessment"]["original_grade"] == "supported"
            )
            result["capacity"].append(identifier | changed)
            result["attempts"].extend(
                identifier | z for z in diagnosis.trial_rows(p, name, records, static)
            )
            result["findings"].extend(
                identifier | z for z in diagnosis.finding_changes(origin, records)
            )
            if design["operational"]:
                main[arm] = (records, tags[1])
    todo = ("original", "refined") if p["panel"] == "current" else ("keep", *ARMS)
    for arm in todo:
        entries, tag = main.get(arm, ({}, {}))
        r = prospect(p, summary, entries, arm, tag)
        c = summary["choices"][p["panel"] + "/" + arm + "/forecast"]
        if (
            r["chosen"] != c["name"]
            or r["train"] != c["loss"]
            or r["endorsement"] != c["supported"]
        ):
            raise ValueError("Different locked choices")
        result["decisions"].append(r)
    return dict(result)


def tally(tables: dict):
    calls = tables["attempts"]
    subjects = [v for v in tables["interventions"] if v["action"] == "construct"]
    total = 2 * priority.WIDTH * priority.WAVES
    keys = [(v["panel"], v["system"], v["parent"]) for v in subjects]
    counts = Counter((c["panel"], c["system"], c["parent"], c["method"]) for c in calls)
    if len(keys) != len(set(keys)) or counts != {
        (*key, a): total for key in keys for a in ARMS
    }:
        raise ValueError("Unbalanced search")
    if any(v["whole"] + v["window"] != v["calls"] for v in calls):
        raise ValueError("Inconsistent charge")
    return {name: len(data) for name, data in tables.items()}


def case(args):
    root, index, info, jobs, extra, k, system, selection, reverse = args
    p = panels.read(root / "enroll", k, info)

    def obtain(name, arm):
        return choices.trials(root, index, p, name, arm, extra)

    key = p["code"] + "/full"
    item = ids.read(root / "development/selections" / key / "choices.json", selection)
    data = analyze(p, item, dict(reversed(jobs.items())) if reverse else jobs, obtain)
    label = {"system": system, "panel": p["panel"], "packet": p["token"]}
    return {name: [label | v for v in rows] for name, rows in data.items()}


def study(root: Path, lock: str, workers: int, reverse=False):
    book, _ = forecast.assigned(root, lock)
    index, parents, jobs = experiment.read(root, book["selection"])
    extra = guard.load(root, index, book["selection"], book["supplement"])
    tasks = book["tasks"]
    todo = []
    for k, v in sorted(parents.items(), reverse=reverse):
        task = tasks[v["code"] + "/full"]
        todo.append(
            (
                root,
                index,
                v,
                jobs[k],
                extra,
                k,
                task["system"],
                task["selection"],
                reverse,
            )
        )
    tables = defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(case, todo):
            for name, rows in result.items():
                tables[name].extend(rows)
    summary = tally(tables)
    dest = root / "account"
    pins = {}
    for name, rows in tables.items():
        rows.sort(
            key=lambda v: (
                v["panel"],
                v["system"],
                v.get("parent", ""),
                v.get("method", ""),
                v.get("slot", ""),
                v.get("finding", -1),
            )
        )
        pins[name] = ids.write(
            dest / (name + ".json"), locks.plain({"lock": lock, "rows": rows})
        )[ids.DIGEST]
    return ids.write(
        dest / "index.json", {"lock": lock, "tables": pins, "counts": summary}
    )[ids.DIGEST]


def load(root: Path, lock: str, pin: str):
    path = root / "account"
    manifest = ids.read(path / "index.json", pin)
    tables = {}
    for name, h in manifest["tables"].items():
        v = ids.read(path / (name + ".json"), h)
        if v["lock"] != lock:
            raise ValueError("Different training selection")
        tables[name] = v["rows"]
    if manifest["lock"] != lock or tally(tables) != manifest["counts"]:
        raise ValueError("Changed outcomes")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lock")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reverse", action="store_true")
    a = parser.parse_args()
    with _lock(a.root / "account"):
        print(study(a.root, a.lock, a.workers, a.reverse))
