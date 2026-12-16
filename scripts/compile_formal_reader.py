"""Ask about named relationships and freeze contracts without a reference key."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.research import formal_relations as rel
from autoformalism.research import interpretation_decision as admission
from autoformalism.staged_topology import content_hash
from scripts import run_formal_reader as run
from scripts import score_clause_reader as preview


def fingerprint(*modules) -> dict:
    """Bind changes in decisions to the code that produced them."""
    return {
        Path(m.__file__).name: content_hash(Path(m.__file__).read_text())
        for m in modules
    }


def plan(root: Path) -> tuple[dict, dict, dict]:
    tasks = run.cases(root)
    readings = run.interpret(root, tasks, run.first(root, tasks))
    work = {k: rel.questions(t["data"], readings["tasks"][k]) for k, t in tasks.items()}
    idx = run.prepare(
        root / "bind",
        work,
        fingerprint(run, rel, run.lang),
        readings["artifact_sha256"],
    )
    return tasks, readings["tasks"], idx


def freeze(root: Path, tasks: dict, readings: dict, idx: dict) -> dict:
    """No keys, labels or reference formalizations in either generation phase."""
    replies = run.read(root / "bind", idx)
    contracts = {}
    for key, t in tasks.items():
        r = readings[key]
        parsed = rel.translate(t["data"], r, replies.get(key, {}))
        contracts[key] = rel.compile_contract(r, parsed)
    return sealed_write(
        root / "contracts.json",
        {
            "plan": idx["artifact_sha256"],
            "source": content_hash(Path(__file__).read_text()),
            "tasks": contracts,
        },
    )


def documents(root: Path, frozen: dict) -> dict:
    """Compare only the new claim interpretation, holding prior policy fixed."""
    cases, docs, _, _ = run.old.inputs(run.old.ROOT, "archive")
    sources = fingerprint(
        preview,
        preview.previous,
        preview.common_construction,
        admission,
        run.lang.clauses,
        run.lang.clauses.prior,
    )
    records = {}
    for k, (release, text, rows) in cases.items():
        doc = docs["reviewed/" + k]
        answers = deepcopy(doc["answers"])
        contract = frozen["tasks"]["documents/" + k]
        bindings = rel.legacy(contract, doc["data"]["channels"])
        if set(bindings) != set(doc["spans"]):
            raise ValueError("The underlying extracted claims have changed")
        notes = []
        for slot, part in bindings.items():
            msg = admission.conflict(doc["data"], doc["spans"][slot], part["relation"])
            if msg:
                notes.append(f"{slot} suspended. {msg}.")
                bindings[slot] = {"relation": rel.UNKNOWN}
        admission._recheck_claims(doc, answers, bindings, notes)
        result = preview._interpret(
            root / "documents", sources, k, text, rows, answers, bindings
        )
        records[k] = {
            "text": content_hash(text),
            "release": release,
            "targets": doc["data"]["channels"]["targets"],
            "clauses": doc["data"]["lines"],
            "decision": result,
            "raw": {"extract": answers, "resolve": bindings},
            "corrections": notes,
        }
    return sealed_write(
        root / "documents/interpretations.json",
        {"formal": frozen["artifact_sha256"], "sources": sources, "tasks": records},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=run.ROOT)
    cli.add_argument("--freeze", action="store_true")
    args = cli.parse_args()
    tasks, readings, idx = plan(args.root)
    print(
        idx["artifact_sha256"], {k: len(v) for k, v in idx["map"].items()}, flush=True
    )
    if args.freeze:
        record = freeze(args.root, tasks, readings, idx)
        print(record["artifact_sha256"], flush=True)
        print(documents(args.root, record)["artifact_sha256"])
