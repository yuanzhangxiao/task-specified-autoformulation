"""Merge only a forecast's own protected descendants. No auxiliary challenge votes."""

from __future__ import annotations

from pathlib import Path

from scripts.flow_verifier import public
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import decisions, experiment, guard, panels, priority, solver


def source_plan(index: dict, p: dict) -> str:
    return ids.content_hash([index["plan"], p["token"], p["reading"], p["files"]])


def trials(root: Path, index: dict, p: dict, name: str, arm: str, supplement=None):
    """Require the signed schedule, charged recipes, receipts and protected ancestry."""
    key = p["panel"] + "/" + p["token"]
    calls = index["pools"][key][name]
    if arm == guard.NAME:
        if supplement is None:
            raise ValueError("Missing supplemental receipt")
        records, tags = guard.records(root, key, name, calls, supplement)
    else:
        records, tags = experiment.records(root, key, name, calls, arm)
    folder = root / "fit/cache" / p["token"]
    plan = source_plan(index, p)
    checked = {}
    for j in range(priority.WAVES * priority.WIDTH):
        basis = None
        for start in range(2):
            label = f"new-{j:02d}-{start}"
            r = records[label]
            x = r["option"]
            if x["start"] != start or basis not in (None, x["key"]):
                raise ValueError("Mismatched pair")
            basis = x["key"]
            inputs = solver.recipe(x)
            stamp = ids.content_hash([plan, inputs])
            where = (
                guard.folder(root, p["token"], stamp) if arm == guard.NAME else folder
            )
            stored = solver.receipt(where, stamp, inputs)
            if r != solver.attach(stored, x, p["rows"][name], checked):
                raise ValueError("Different charge, ancestry or result")
            if r["assessment"]:
                public.fitted(r)
            checked[label] = r
    if set(checked) != records.keys():
        raise ValueError("Incomplete schedule")
    return checked, tags


def protected(records: dict) -> dict:
    """An eligible vector can still lose an established scientific property."""
    return {
        k: r["assessment"]
        for k, r in records.items()
        if r["assessment"] and r["change"]["protected"]
    }


def merge(p: dict, name: str, records: dict) -> dict:
    """The diagnostic search on an alternative parent cannot affect a forecast."""
    if name != p["selection"] or "primary" not in p["jobs"].get(name, []):
        raise ValueError("Auxiliary intervention cannot enter selection")
    rows = p["rows"]
    if rows.keys() & records.keys():
        raise ValueError("Overwrites a fixed incumbent")
    pool = protected(records)
    result = decisions.select(rows | pool, p["covered"])
    if set(result["complete"]["qualified"]) != rows.keys() | pool.keys():
        raise ValueError("Inconsistent numerical pool")
    return result


def run(p: dict, jobs: dict, fetch, *, extended=False) -> dict:
    """Use only the registered forecast interventions."""
    if p["refined"] != decisions.select(p["rows"], p["covered"]):
        raise ValueError("Inconsistent rechecked selection")
    if p["panel"] == "current":
        if any(x["action"] != "no_edit" for x in jobs.values()):
            raise ValueError("Current endpoint requires an unregistered intervention")
        return {stage: (p[stage], {}) for stage in ("original", "refined")}
    choices = {"keep": (p["refined"], {})}
    primary = p["selection"]
    if p["refined"]["complete"]["primary"]["key"] != primary:
        raise ValueError("Different launch parent")
    trigger = jobs.get(primary, {})
    wanted = "primary" in trigger.get("roles", ()) and trigger["action"] == "construct"
    if sum("primary" in v["roles"] for v in jobs.values()) != int(
        p["rows"][primary]["grade"] in decisions.FAILURES
    ):
        raise ValueError("Missing or extra primary")
    for arm in (*priority.ARMS, guard.NAME) if extended else priority.ARMS:
        if wanted:
            records = fetch(primary, arm)
            choices[arm] = (merge(p, primary, records), records)
        else:
            choices[arm] = (p["refined"], {})
    return choices


def extract(p: dict, r: dict, name: str, coarse=False):
    """Identify a fit by arm and slot, since slot names recur across arms."""
    if name in r:
        if name in p["rows"] or name not in protected(r):
            raise ValueError("Unprotected or colliding child")
        return r[name]["assessment"], public.fitted(r[name])
    row = p["rows"][name]
    if coarse and row.get("coarse"):
        row = row | {"grade": row["original_grade"], "checks": row["coarse"]}
    obj = p["fits"].get(name)
    if obj is None and name != "parent":
        raise ValueError("Missing fitted vector")
    return row, obj


def seal(p: dict, results: dict) -> dict:
    """Store actual predictions' sources, keeping scientific alternatives distinct."""
    options, fits, summary = {}, {}, {}
    for arm, (result, r) in sorted(results.items()):
        solution = result["complete"]
        declared = result["declared"]
        label = p["panel"] + "/" + arm
        summary[label] = result
        picks = {"forecast": solution["primary"]}
        alt = declared["scientific"]
        if solution["scientific"] and solution["scientific"] != alt:
            raise ValueError("Unexplained scientific recommendation")
        if alt and alt["key"] != picks["forecast"]["key"]:
            picks["alternative"] = alt
        for purpose, item in picks.items():
            name = item["key"]
            row, model = extract(p, r, name, arm == "original")
            endorsed = p["covered"] and row["grade"] == "supported"
            if (
                row["loss"] != item["loss"]
                or row["grade"] != item["grade"]
                or (purpose == "forecast" and item["supported"] != endorsed)
                or (purpose == "alternative" and row["grade"] != "supported")
            ):
                raise ValueError("Inconsistent recommendation")
            h = "parent" if model is None else "fit-" + ids.content_hash(model)
            if model is not None:
                fits[h] = model
            options[label + "/" + purpose] = {
                "key": h,
                "name": name,
                "loss": row["loss"],
                "cost": row["cost"],
                "grade": row["grade"],
                "supported": endorsed,
                "covered": p["covered"],
                "origin": "child" if name in r else "old",
            }
    return locks.plain({"decisions": summary, "choices": options, "records": fits})


def decide(
    root: Path,
    index: dict,
    k: str,
    info: dict,
    jobs: dict,
    reverse: bool = False,
    supplement=None,
):
    p = panels.read(root / "enroll", k, info)

    def fetch(name, arm):
        records = trials(root, index, p, name, arm, supplement)[0]
        return dict(reversed(records.items())) if reverse else records

    if reverse:
        p["rows"] = dict(reversed(p["rows"].items()))
    return p, seal(p, run(p, jobs, fetch, extended=supplement is not None))
