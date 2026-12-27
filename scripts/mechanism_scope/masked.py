"""Replay nominations and selection with the names and scientific text hidden."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from scripts.feedback_paths import audit, integrate
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.joint_construction import replay, training
from scripts.process_evidence import determine, masking, study

from . import ablation, comparison, evaluation, reading, refit, review


def stripped(claim, *extra):
    """Only an opaque reference number and typed coordinates survive."""
    return {k: claim[k] for k in ("citation", "source", "target", "kind", *extra)}


def mask(case):
    b, series = replay.rename(case.brief, case.rows)
    evidence = {v: [stripped(c) for c in case.bound[v]] for v in ("process", "strict")}
    evidence["triggers"] = case.bound["triggers"]
    records = {
        k: {
            "option": {"model": r["option"]["model"]},
            "result": {
                name: r["result"][name]
                for name in ("issues", "theta", "loss")
                if name in r["result"]
            },
        }
        for k, r in case.records.items()
    }
    return replace(
        case,
        key="masked",
        brief=b,
        data=integrate.Data.prepare(b, series),
        rows=series,
        records=records,
        bound=evidence,
        binding="",
        old={},
    )


def scores(detail):
    return {
        k: [
            v["pattern"],
            v["loss"],
            [[c["kind"], c["status"], c["veto"]] for c in v["findings"]],
        ]
        for k, v in detail.items()
    }


def check_one(case, item, previous, parent, job, fits):
    plain = masking.anonymous(case.brief, case.rows, case.records, case.bound)
    if any(plain[k] != job[k] for k in plain):
        raise ValueError("Names changed the hypotheses")
    other = mask(case)
    scope = item["scope"]
    roles = {k: scope[k] for k in ("formal", "inputs")} | {
        k: [stripped(c, "role") for c in scope[k]] for k in ("checks", "clauses")
    }
    assignment, trace = ablation.slots(
        fits, roles, ablation.provenance(other, fits), bool(job["contrasts"])
    )
    if assignment != item["members"] or trace != item["assignments"]:
        raise ValueError("Masking changed the fitting slots")
    pool, records = {}, {}
    # The parent was compiled in the previous study. Supply its signed
    # structural evidence, numerical score and mathematical complexity.
    old = previous["models"]
    if "parent" in old:
        rec = old["parent"]["strict"]
        pool["parent"] = {
            "strict": rec
            | {"findings": [stripped(c, "status", "veto") for c in rec["findings"]]}
        }
    for name, row in (case.records | fits).items():
        if row["result"]["issues"]:
            continue
        record = {
            "option": {
                k: v for k, v in row["option"].items() if k in ("model", "readout")
            },
            "result": {
                f: row["result"][f] for f in ("theta", "edges", "loss", "issues")
            },
        }
        records[name] = record
        row = determine.evaluate(
            other.brief, other.data, other.rows, record, name, other.bound
        )
        pool[name] = {"strict": asdict(row["strict"])}
    history = {"models": pool, "groups": previous["groups"]}
    grades, _ = comparison.grade(other, parent, roles, history, records)
    new = locks.plain(scores({k: asdict(m) for k, m in grades.items()}))
    if new != scores(item["models"]):
        raise ValueError("Masking changed the active graph or scientific test")
    groups = comparison.choose(
        history, grades, assignment, scope["coverage"]["cited_all_bullets"]
    )
    if locks.plain(groups) != item["groups"]:
        raise ValueError("Masking changed the decision")
    return {
        "candidates": len(new),
        "revisions": len(trace),
        "proposals": ids.content_hash(plain),
        "decisions": ids.content_hash(groups),
        "grades": ids.content_hash(new),
    }


def run(base: Path, root: Path, selection: str):
    src = training.Sources.at(base, root)
    entries = evaluation.decisions(src, selection)
    cases = study.enroll(base, base / reading.SOURCES, reading.PUBLIC_NOMINATIONS)
    fits = study.load_fits(root, cases, refit.MATCHED, reading.PUBLIC_NOMINATIONS)
    parents = ids.read(src.original.replay / "edges.json", audit.PARENT_SIGNS)["tasks"]
    tasks = {}
    for k, (b, item) in sorted(entries.items()):
        previous = review.restored(root, k)
        parent = audit.Profile.parent(b, parents[k])
        tasks[k] = check_one(cases[k], item, previous, parent, *fits[k])
        print(k[:5], tasks[k]["candidates"], flush=True)
    return ids.write(
        root / "masked.json",
        {
            "selection": selection,
            "sources": study.fingerprint((masking, replay)),
            "source": ids.sha(Path(__file__)),
            "tasks": tasks,
        },
    )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("selection")
    a = cli.parse_args()
    print(run(a.base, a.folder, a.selection))
