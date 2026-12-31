"""Would any *already fitted* cold candidate have the required information?

An existence audit only. Never issue a new decision, call an optimizer or read
forecast outcomes. Compare the same cold starts with the initial and final
accuracy bands separately. The sampled activity check is descriptive.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.verification_feedback import decisions

from . import training

LEVELS = ("declared", "qualified", "active", "supported", "within_band")


def requirements(tables: dict) -> dict[str, tuple[frozenset[str], ...]]:
    """Read complete alternative source sets, including empty requirements."""
    if not tables:
        raise ValueError("No target tables")
    result = {}
    for target, table in tables.items():
        if (
            table["status"] != "screened"
            or table["noncomparable_pairs"]
            or not table["minimal"]
        ):
            raise ValueError("Unresolved screening assumption")
        alternatives = []
        for group in table["minimal"]:
            if any(not name.startswith("history:") or not name[8:] for name in group):
                raise ValueError("Unsupported source type")
            alternatives.append(frozenset(name[8:] for name in group))
        result[target] = tuple(alternatives)
    return result


def covers(edges: set[tuple[str, str]], groups: dict) -> bool:
    """All targets must be covered, with any one minimal set for each."""
    for target, options in groups.items():
        visible = training.cone(edges, target)
        if not any(option <= visible for option in options):
            return False
    return True


def inspect(
    pool: dict, roster: dict, groups: dict, incumbent: float, covered: bool
) -> dict:
    """Count nested conditions at the assignment level without re-ranking."""
    if not math.isfinite(incumbent) or incumbent < 0 or type(covered) is not bool:
        raise ValueError("Invalid incumbent")
    trials, costs = pool["trials"], pool["costs"]
    if costs.keys() != roster.keys() or set(trials) != {
        k for k, cost in costs.items() if not cost["issues"]
    }:
        raise ValueError("Unmatched initial starts")
    counts = dict.fromkeys(LEVELS, 0)
    for key, cost in costs.items():
        model = roster[key]["model"]
        legal = training.edges(model)
        if not covers(legal, groups):
            continue
        counts["declared"] += 1
        if key not in trials:
            continue
        candidate = trials[key]
        result = candidate["result"]
        if (
            candidate["option"]["model"] != model
            or cost["loss"] != result["loss"]
            or not math.isfinite(cost["loss"])
            or cost["loss"] < 0
            or result["issues"]
        ):
            raise ValueError("Mismatched qualified candidate")
        counts["qualified"] += 1
        active = training.active(result)
        if not active <= legal:
            raise ValueError("Activity outside recorded topology")
        if not covers(active, groups):
            continue
        counts["active"] += 1
        if cost["assessment"] != "supported" or not covered:
            continue
        counts["supported"] += 1
        counts["within_band"] += int(cost["loss"] <= decisions.ceiling(incumbent))
    return counts


def aggregate(rows: list[dict]) -> dict:
    """Each assignment counts at most once per nested condition."""
    return {
        "assignments": len(rows),
        **{k: sum(r["counts"][k] > 0 for r in rows) for k in LEVELS},
        "within_final_band": sum(r["final_band"] > 0 for r in rows),
        "empty_later_cleared": sum(
            not r["counts"]["declared"] and not r["final"] for r in rows
        ),
    }


def run(
    source: Path, pin: str, base: Path, combined: Path, dest: Path, *, verify=False
):
    """Reconcile to the original trajectory audit before publishing counts."""
    if any(
        dest.resolve().is_relative_to(x.resolve()) for x in (source, base, combined)
    ):
        raise ValueError("Need separate output")
    report = p.load(source / "report.json", pin)
    plan = p.load(source / "plan.json", report["plan"])
    lock = p.load(combined / "training/lock.json", plan["training"])
    if plan["code"]["training.py"] != p.sha(Path(training.__file__)):
        raise ValueError("Changed graph reader")
    header = {
        "source": pin,
        "script": p.sha(Path(__file__)),
        "ceiling": p.sha(Path(decisions.__file__)),
    }
    stamp = p.save(dest / "plan.json", header, verify=verify)
    jobs = {}
    for job, tag in report["jobs"].items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+/s[0-9]+", job):
            raise ValueError("Invalid job")
        case, rep = job.split("/")
        entry = p.load(source / "training" / (job + ".json"), tag)
        if entry["job"] != job or entry["plan"] != report["plan"]:
            raise ValueError("Mismatched checkpoint")
        item = entry["result"]
        stages = item["stages"]
        folder = base / "fits" / job / "frozen"
        parent = ids.read(
            folder / "result.json", lock["jobs"][job]["models"]["frozen." + rep]
        )
        pool = ids.read(folder / "initial/pool.json", parent["pool"])
        roster = ids.read(folder / "initial/nominations.json", pool["nominations"])
        groups = requirements(report["systems"][case]["source_sets"])
        counts = inspect(
            pool, roster["slots"], groups, stages["initial"]["loss"], parent["covered"]
        )
        final = inspect(
            pool, roster["slots"], groups, stages["combined"]["loss"], parent["covered"]
        )
        queue = item["queue"]["counts"]
        if counts["declared"] != queue["charged"] - queue.get(
            "legacy_contradiction", 0
        ):
            raise ValueError("Minimal sources disagree with the pointwise audit")
        jobs[job] = {
            "initial": stages["initial"]["old_point"],
            "final": stages["combined"]["old_point"],
            "final_band": final["within_band"],
            "counts": counts,
        }
    summary = {
        "all": aggregate(list(jobs.values())),
        "initial_conflict": aggregate([r for r in jobs.values() if r["initial"]]),
        "final_conflict": aggregate([r for r in jobs.values() if r["final"]]),
    }
    record = {"plan": stamp, "jobs": jobs, "summary": summary}
    return {
        "seal": p.save(dest / "alternatives.json", record, verify=verify),
        **summary,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("source", type=Path)
    cli.add_argument("pin")
    for name in ("base", "combined", "dest"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    result = run(a.source, a.pin, a.base, a.combined, a.dest, verify=a.verify)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
