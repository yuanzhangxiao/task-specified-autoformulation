"""Repeat the response policy after protecting provisional gains."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric, protocol, records, review
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.shape_screen import assemble

from . import alignment, audit, frontier, policy, predict, response, run, search, shapes

PLAN = Path("docs/PHASE_C_SIMPLIFICATION_CONTINUATION.md")
FOLDER = "continuation"


def pick(folder, record):
    """Keep all prior committed refits, then change only the simplification rule."""
    if record["status"] != "assessed":
        return [], None
    options = frontier.recover(folder, record)
    identity = frontier.inspect(options)["features"]["choice"]
    (chosen,) = (q for q in options if q["id"] == identity)
    stages = record["stages"]
    if identity == stages["simple"]["id"]:
        return [], identity
    refs = alignment._anchors(folder, record)
    if stages["simple"]["id"] != stages["refit"]["id"]:
        refs.pop()
    records.same(refs[-1], stages["refit"], "Must start after final refit")
    if identity != refs[-1]["id"]:
        if policy.guard(chosen["review"], refs):
            raise ValueError("Invalid commitment at simplification")
        refs.append(chosen)
    return refs, identity


def repeat(job, proof, record, refs):
    """Rerank all eligible edits on the current model and replay the winners."""
    grid, study = job.grid, job.study
    requests = [inputs(x) for x in study.rows]
    draft = record | {"stages": record["stages"] | {"simple": refs[-1]}}
    initial = predict.rule(draft, "simple")
    start = audit._check(study, proof, requests, refs[-1], initial, grid)
    choice, slots, recovery = response.recover(job, proof, refs)
    prior = [r for r in record["slots"] if r["tag"].startswith(("refit", "expand"))]
    total = run.budget(prior + slots)
    draft |= {
        "stages": draft["stages"] | {"final": choice},
        "recovery": recovery,
    }
    rule = predict.rule(draft, "final")
    replay = (
        start
        if rule == initial
        else audit._check(study, proof, requests, choice, rule, grid)
    )
    if rule != initial:
        team, _ = predict.bind(study.record, rule, proof, requests)
        coarse = numeric.replay(team, choice["model"], grid["check"])
        assessment = replace(study, team=team).report(choice["model"], coarse)
        pair = policy.match(assessment, recovery["focus"])
        if not pair["adequate"] or policy.guard(
            choice["review"], refs, focus=recovery["focus"]
        ):
            raise ValueError("Unverified response repair")
    final = choice["review"]["report"]
    for item in refs:
        parent = item["review"]["report"]
        if review.lost(parent, final) or shapes.lost(parent, final):
            raise ValueError("A committed success was lost")
    return {
        "rule": rule,
        "report": final,
        "equations": replay["equations"],
        "metrics": replay["metrics"],
        "start_metrics": start["metrics"],
        "start_rule": initial,
        "effort": total,
        "slots": slots,
        "recovery": recovery,
    }


def _one(root, public, name, ref, ledger, pin):
    folder, key = protocol.assignment(root / FOLDER, pin, ref)
    source, _ = protocol.assignment(root / "revision", ledger["plan"], ref)
    original = run.load(root, ref, ledger, name)
    with _lock(folder):
        if (folder / "decision.json").is_file():
            run.check_folder(folder, key)
        refs, choice = pick(source, original)
        result = None
        if refs:
            _, _, proof, study = run.case(root, public, name, ref)
            job = search.Search(study, folder, key, original["grid"])
            result = repeat(job, proof, original, refs)
        else:
            assemble.read_public(public / name, ref["public"])
        entry = sealed_write(
            folder / "decision.json",
            locks.plain(
                {
                    "key": key,
                    "source": original["artifact_sha256"],
                    "receipts": run.receipts(folder),
                    "choice": choice,
                    "alternate": result,
                }
            ),
        )
    print("continued", name, choice, result is not None, flush=True)
    return entry["artifact_sha256"]


def identity():
    return {
        "tools": audit.identity(),
        "procedure": run.identity("alignment", "frontier", "continuation"),
        "policy": content_hash(PLAN.read_text()),
        "shortlist": content_hash(
            Path("docs/PHASE_C_SIMPLIFICATION_AUDIT.md").read_text()
        ),
    }


def study(root: Path, public: Path, workers: int = 1):
    if workers < 1:
        raise ValueError("Need a positive worker count")
    refs, ledger = run.roster(root)
    out = root / FOLDER
    cold.separate(out, [public])
    with _lock(out):
        code = identity()
        pin = locks.pin(out, {"primary": ledger["artifact_sha256"]}, code)
        tasks = execute(
            _one,
            {k: (root, public, k, r, ledger, pin) for k, r in refs.items()},
            workers,
        )
        if code != identity() or (refs, ledger) != run.roster(root):
            raise ValueError("Continuation dependencies changed")
        return sealed_write(out / "manifest.json", {"plan": pin, "tasks": tasks})


def read(root, refs, ledger, tradeoff):
    out = root / FOLDER
    pin = cold.check_plan(out, {"primary": ledger["artifact_sha256"]}, identity())
    index = sealed_read(out / "manifest.json")
    if index["plan"] != pin or index["tasks"].keys() != refs.keys():
        raise ValueError("Different continuation roster")
    alternatives = {}
    for name, ref in refs.items():
        folder, key = protocol.assignment(out, pin, ref)
        q = run.check_folder(folder, key, index["tasks"][name])
        option = tradeoff["choices"][name]
        chosen = option and option["features"]["choice"]
        changed = bool(option and chosen != option["simple"]["choice"])
        if (
            q["source"] != ledger["tasks"][name]
            or q["choice"] != chosen
            or changed != (q["alternate"] is not None)
        ):
            raise ValueError("Different continuation starting points")
        if changed:
            alternatives[name] = q["alternate"]
    return alternatives


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--public", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(study(args.root, args.public, args.workers)["artifact_sha256"])
