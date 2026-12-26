"""Evaluate the protected and operational choices without any held-out schedules."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.feedback_paths import audit, graph, issue
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.hypothesis_selection import episodes, evidence, policy, selection
from scripts.joint_fitting import ledger, run

from . import decide, requirements, training
from .training import Sources

JOINT = "7e97aec1099a9402ce75cd7f5757af11d7025d99c6934d16fb6ba7bc3dd65e89"
MAIN = "HJ+"
GROUPS = ("H", "J", "HJ", "H+", "J+", MAIN)
HISTORICAL = ("F", "D", "H", "H-protected")


def candidate(row: dict) -> policy.Candidate:
    return policy.Candidate(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in row.items()}
    )


def endpoints(
    task: ledger.Assignment, folder: Path, pins: dict, plan: str
) -> tuple[dict, dict]:
    """Keep each original and its same-structure endpoint, including failures."""
    if set(task.records) != set(pins):
        raise ValueError("Incomplete roster of recovered trials")
    records = dict(task.records)
    summaries = {}
    for slot, base in task.records.items():
        item = ids.read(folder / task.key / (slot + ".json"), pins[slot])
        if (
            item["plan"] != plan
            or item["base"] != base[ids.DIGEST]
            or item["physical"] != task.physical(slot)
            or item["slot"] != slot
            or item["key"] != task.key
        ):
            raise ValueError("Different recovery inputs")
        run._validate(base["result"], item["result"], item["diagnostic"])
        result = item["result"]
        summaries[slot] = {
            "receipt": item[ids.DIGEST],
            "choice": item["diagnostic"]["from"],
            "issues_before": base["result"]["issues"],
            "issues_after": result["issues"],
            "work": item["diagnostic"]["added"],
        }
        if item["diagnostic"]["from"] != "base":
            records[slot + "+"] = {
                "option": base["option"],
                "result": result,
                "base": item["base"],
                "recovery": item[ids.DIGEST],
            }
    return records, summaries


def assess(
    task: ledger.Assignment, rows: list[dict], records: dict, previous: dict
) -> dict:
    """Rerun the same tests on each eligible point. Verify the historical choices."""
    claims = previous["reading"]["claims"]
    old = previous["models"]
    models = {"parent": candidate(old["parent"])} if "parent" in old else {}
    probe = any(c["kind"] == "adaptation" for c in claims)
    brief = task.brief
    for name, record in records.items():
        result = record["result"]
        if result["issues"]:
            continue
        model = graph.restore(brief, record["option"]["model"])
        checks = episodes.replay(brief, task.data, rows, model, result) if probe else []
        models[name] = selection.examine(
            previous["earlier"],
            claims,
            name,
            result["loss"],
            audit.Profile.revised(brief, record),
            model,
            result["theta"],
            evidence.nonnegative(brief, model, rows),
            checks,
        )
    for k in task.rosters["H"]:
        if (k in old) != (k in models) or (
            k in models and locks.plain(asdict(models[k])) != old[k]
        ):
            raise ValueError("Changed historical eligibility or support")
    pool = [models[k] for k in ["parent", *task.rosters["H"]] if k in models]
    for rule in ("original", "protected"):
        prior = previous["selected"][rule]["H"]
        if any(prior[k] != v for k, v in policy.choose(pool, rule).items()):
            raise ValueError("Changed historical hybrid selection")
    return models


def policies(groups: dict, historical: dict) -> dict:
    """Optional separate alternatives keep their own denominators."""
    choices = {k + "-old": v for k, v in historical.items()}
    for arm in GROUPS:
        row = groups[arm]
        for purpose in ("reference", "primary", "scientific"):
            if row[purpose] is not None:
                choices[arm + "/" + purpose] = row[purpose]
    return choices


def entry(
    src: Sources,
    task: ledger.Assignment,
    receipt: dict,
    folder: Path,
    prior: dict,
    joint: dict,
):
    key = task.key
    previous = ids.read(
        src.selection / "selected" / key / "selection.json", prior["tasks"][key]
    )
    source = src.root / "fits" / key
    roster = ids.read(source / "roster.json", joint["tasks"][key])
    n = ids.read(source / "nominations.json", roster["nominations"])
    coverage = requirements.coverage(task.brief, previous["reading"])
    if (
        previous["key"] != key
        or previous["plan"] != prior["plan"]
        or roster["key"] != key
        or n["reading"] != previous["reading"]
        or n["coverage"] != coverage
        or n["settings"] != task.data.info
        or n["key"] != key
        or n["plan"] != joint["plan"]
        or any(
            task.records[k]["plan"] != n[ids.DIGEST]
            or task.records[k]["option"] != n["slots"][k]
            for k in task.rosters["J"]
        )
    ):
        raise ValueError("Changed joint construction or grading")
    _, _, series = src.original.training(key, task.brief, n["parent"])
    records, summaries = endpoints(task, folder, receipt["tasks"][key], receipt["plan"])
    models = assess(task, series["rows"], records, previous)
    covered = coverage["cited_all_bullets"]
    groups = decide.groups(task.rosters, models, covered)
    historical = {}
    for label in HISTORICAL:
        arm = label.split("-")[0]
        choice = previous["selected"][
            "protected" if label.endswith("-protected") else "original"
        ][arm]
        k = choice["key"]
        historical[label] = decide.label(
            candidate(previous["models"][k]) if k in previous["models"] else None,
            covered,
        )
    if historical["H"] != groups["H"]["reference"]:
        raise ValueError("Numerical comparison failed")
    choices = policies(groups, historical)
    chosen = {d["key"] for d in choices.values()} - {"parent", "numerical_only"}
    _, old = issue.read_trials(src.original.folder / "fits" / key, previous["training"])
    exports = {k: (records[k] if k in records else old[k]) for k in sorted(chosen)}
    if any(rec["result"]["issues"] for rec in exports.values()):
        raise ValueError("Numerical rejection selected")
    return locks.plain(
        {
            "key": key,
            "packet": n["packet"],
            "parent": n["parent"],
            "settings": n["settings"],
            "nominations": n[ids.DIGEST],
            "public": task.brief.task.model_dump(mode="json"),
            "coverage": coverage,
            "reading": n["reading"],
            "rosters": task.rosters,
            "models": {k: asdict(v) for k, v in models.items()}
            | {k: previous["models"][k] for k in chosen - set(models)},
            "attempts": summaries,
            "groups": groups,
            "choices": choices,
            "records": exports,
        }
    )


def protocol(recovery: str, verification: str):
    return {
        "joint": JOINT,
        "recovery": recovery,
        "verification": verification,
        "primary": MAIN + "/primary",
        "previous": training.PRIOR,
        "history": selection.plan(training.READING),
        "sources": {
            p.name: ids.sha(p) for p in (Path(__file__), Path(decide.__file__))
        },
    }


def select(
    src: Sources, folder: Path, recovery: str, verification: str, reverse: bool = False
):
    prior = ids.read(src.selection / "selected/manifest.json", training.PRIOR)
    rec = ids.read(folder / "manifest.json", recovery)
    checked = ids.read(folder / "both-verified.json", verification)
    joint = ids.read(src.root / "fits/manifest.json", JOINT)
    if (
        prior["plan"] != ids.content_hash(selection.plan(training.READING))
        or joint["plan"] != ids.content_hash(src.protocol())
        or rec["plan"] != ids.content_hash(run.method())
        or rec["joint"] != JOINT
        or rec["history"] != selection.FITS
        or rec["tasks"].keys() != joint["tasks"].keys()
        or checked["manifest"] != recovery
        or checked["audits"].keys() != rec["physical"].keys()
    ):
        raise ValueError("Unverified fitting source or changed protocol")
    out = src.root / "selected"
    assignments = ledger.load(src.original, src.root / "fits", JOINT)
    with _lock(out):
        tag = ids.write(out / "plan.json", protocol(recovery, verification))[ids.DIGEST]
        packets = {}
        for task in sorted(assignments, key=lambda a: a.key, reverse=reverse):
            item = entry(src, task, rec, folder, prior, joint)
            dest = out / task.key / "selection.json"
            packets[task.key] = ids.write(dest, {"plan": tag, **item})[ids.DIGEST]
            print(
                task.key,
                {
                    g: (
                        len(x["supported"]),
                        x["decision"],
                        round(x["primary"]["loss"], 6)
                        if x["primary"]["loss"] is not None
                        else None,
                    )
                    for g, x in item["groups"].items()
                },
                flush=True,
            )
        return ids.write(out / "manifest.json", {"plan": tag, "tasks": packets})[
            ids.DIGEST
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("recovery_dir", type=Path)
    p.add_argument("recovery")
    p.add_argument("verification")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    print(
        select(
            Sources.at(a.base, a.root),
            a.recovery_dir,
            a.recovery,
            a.verification,
            a.reverse,
        )
    )
