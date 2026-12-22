"""Apply one feature-retaining shortlist rule and aligned response optimizer."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.fit_protection import lost_responses
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import numeric, placement, protocol, review
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.shape_screen import assemble

from . import (
    alignment,
    audit,
    continuation,
    nominate,
    policy,
    predict,
    response,
    run,
    search,
    shapes,
    wiring,
)

PLAN = Path("docs/PHASE_C_JOINT_RESPONSE_PLAN.md")
FOLDER = "joint"


def prefix(item: dict) -> dict:
    """Expose only information available at the end of equation search."""
    slots = [s for s in item["slots"] if s["tag"].startswith(("refit", "expand"))]
    receipts = item["receipts"]
    return {
        "status": "assessed",
        "grid": item["grid"],
        "stages": {k: item["stages"][k] for k in run.STAGES if k != "final"},
        "anchors": item["anchors"],
        "profiles": item["profiles"],
        "slots": slots,
        "receipts": {
            s["tag"]: receipts[s["tag"]] for s in slots if s["tag"] in receipts
        },
    }


def _attempt(job, refs, focus, ranked, tag, offer=None):
    """Bind the solver coordinates to this model before generating any checkpoint."""
    system = response.Transform(
        job.study, job.grid, refs[-1], ranked, offer, tag != "focused0"
    )
    design = {
        "tag": tag,
        "offer": offer,
        "coords": list(system.coords),
        "log_span": system.logs.tolist(),
        "steps": system.steps.tolist(),
    }
    item = job.save(
        tag,
        [design, focus, ranked, [r["id"] for r in refs], refs[-1]["model"]],
        lambda: alignment._fit(job, refs, focus, ranked, design),
    )
    return item["slot"] | design, item["choices"]


def recover(job: search.Search, proof: dict, refs: list[dict]):
    """Stop after a successful refit. Only a remaining failure opens graph search."""
    study, grid, current = job.study, job.grid, refs[-1]
    start = current["review"]["report"]
    focus = policy.missing(start, study.rows, study.team.law.targets)
    info = {"focus": focus, "refit": None, "graph": None}
    if focus is None:
        return current, [], info | {"outcome": "no_failed_informative_response"}
    basis = current["model"]
    scope = [focus, basis, [c["id"] for c in refs]]
    info["refit"] = job.save(
        "sensitivity", scope, lambda: nominate.coordinates(study, grid, basis, focus)
    )
    ranked = info["refit"]["ranked"]
    slots = []
    if ranked:
        for k in range(2):
            if k and not any(
                response._span(study.team, j, basis["point"][j]) > 0
                for j in ranked[: placement.BLOCK + 1]
            ):
                break
            log, valid = _attempt(job, refs, focus, ranked, f"focused{k}")
            slots.append(log)
            if valid:
                return (
                    policy.simplest(valid),
                    slots,
                    info | {"outcome": "refit_repaired"},
                )

    info["graph"] = job.save(
        "graph-ranking",
        scope,
        lambda: nominate.shortlist(study, proof, grid, basis, focus),
    )
    possible = []
    for i, offer in enumerate(info["graph"]["attempts"]):
        log, valid = _attempt(job, refs, focus, ranked, f"route{i}", offer)
        slots.append(log)
        possible.extend(valid)
    if possible:
        chosen = policy.simplest(possible)
        wiring.admissible(
            study.team, study.record, proof, chosen["route"], focus["target"]
        )
        return chosen, slots, info | {"outcome": "graph_repaired"}
    if not info["graph"]["legal"]:
        why = "no_legal_route"
    elif info["graph"]["attempts"]:
        why = "no_qualifying_repair"
    else:
        why = "unresolved_screen"
    return current, slots, info | {"outcome": why}


def apply(job, proof, record, source):
    """Simplify from the original pool. Perform a new, independent response search."""
    refs, chosen = continuation.pick(source, record)
    if not refs:
        refs = alignment._anchors(source, record)
    if not chosen or refs[-1]["id"] != chosen:
        raise ValueError("Simplifier and chosen starting point differ")
    best = record["stages"]["expanded"]["review"]["report"]
    start = refs[-1]["review"]["report"]
    if shapes.lost(best, start) or lost_responses(best, start):
        raise ValueError("An expansion success was lost in simplification")
    final, slots, recovery = recover(job, proof, refs)
    focus = recovery["focus"]
    view = record | {
        "stages": record["stages"] | {"simple": refs[-1], "final": final},
        "recovery": recovery,
    }
    rule = predict.rule(view, "final")
    study = job.study
    schedules = [inputs(row) for row in study.rows]
    check = audit._check(study, proof, schedules, final, rule, job.grid)
    report = final["review"]["report"]
    for item in refs:
        old = item["review"]["report"]
        if review.lost(old, report) or shapes.lost(old, report):
            raise ValueError("Lost a committed success")
    if final["id"] != chosen:
        team, _ = predict.bind(study.record, rule, proof, schedules)
        coarse = numeric.replay(team, final["model"], job.grid["check"])
        other = replace(study, team=team).report(final["model"], coarse)
        if not policy.match(other, focus)["adequate"] or policy.guard(
            final["review"], refs, focus=focus
        ):
            raise ValueError("Unverified joint response")
    return {
        "start_rule": predict.rule(view, "simple"),
        "start_report": start,
        "rule": rule,
        "report": report,
        "metrics": check["metrics"],
        "equations": check["equations"],
        "graph": check["graph"],
        "anchors": [r["id"] for r in refs],
        "slots": slots,
        "effort": run.budget(record["slots"] + slots),
        "recovery": recovery,
    }


def _one(root, public, name, ref, ledger, pin):
    folder, key = protocol.assignment(root / FOLDER, pin, ref)
    source, _ = protocol.assignment(root / "revision", ledger["plan"], ref)
    original = run.load(root, ref, ledger, name)
    with _lock(folder):
        if (folder / "decision.json").is_file():
            run.check_folder(folder, key)
        result = None
        if original["status"] == "assessed":
            _, _, proof, study = run.case(root, public, name, ref)
            job = search.Search(study, folder, key, original["grid"])
            result = apply(job, proof, prefix(original), source)
        else:
            assemble.read_public(public / name, ref["public"])
        entry = sealed_write(
            folder / "decision.json",
            locks.plain(
                {
                    "key": key,
                    "source": original["artifact_sha256"],
                    "receipts": run.receipts(folder),
                    "result": result,
                }
            ),
        )
    state = result["recovery"]["outcome"] if result else "unchanged"
    print("joint", name, state, flush=True)
    return entry["artifact_sha256"]


def identity():
    return {
        "procedure": run.identity("joint"),
        "simplifier": continuation.identity(),
        "solver": alignment.identity(),
        "policy": content_hash(PLAN.read_text()),
    }


def experiment(root: Path, public: Path, workers: int):
    if workers < 1:
        raise ValueError("Need a positive worker count")
    refs, ledger = run.roster(root)
    directory = root / FOLDER
    cold.separate(directory, [public])
    with _lock(directory):
        code = identity()
        pin = locks.pin(directory, {"primary": ledger["artifact_sha256"]}, code)
        jobs = {k: (root, public, k, v, ledger, pin) for k, v in refs.items()}
        outputs = execute(_one, jobs, workers)
        if identity() != code or (refs, ledger) != run.roster(root):
            raise ValueError("Changed joint study")
        return sealed_write(
            directory / "manifest.json", {"plan": pin, "tasks": outputs}
        )


def read(root, refs, ledger):
    directory = root / FOLDER
    pin = cold.check_plan(directory, {"primary": ledger["artifact_sha256"]}, identity())
    index = sealed_read(directory / "manifest.json")
    if index["plan"] != pin or index["tasks"].keys() != refs.keys():
        raise ValueError("Joint study roster differs")
    results = {}
    for name, ref in refs.items():
        folder, key = protocol.assignment(directory, pin, ref)
        q = run.check_folder(folder, key, index["tasks"][name])
        if q["source"] != ledger["tasks"][name]:
            raise ValueError("Joint decisions refer to another rehearsal")
        results[name] = q["result"]
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--public", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(experiment(args.root, args.public, args.workers)["artifact_sha256"])
