"""Exploratory support from other events, followed by one fixed-equation refit."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_write
from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import protocol, records
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.protected_rehearsal import detached, run, search

from . import cohort, experiment, features, fit, rank, select

PLAN = Path("docs/PHASE_C_FEATURE_STOPPING.md")
SOURCE = "single_edit"
SUPPORTED = "supported"
SECOND = "second"


def identity() -> dict:
    return {
        "algorithm": detached._digest(Path(__file__)),
        "audit": detached._digest(Path(cohort.__file__)),
        "plan": detached._digest(PLAN),
        "source": experiment.identity(),
    }


def removal(before: dict, after: dict) -> dict:
    """Worst change in mean error after deleting any one event, keeping the fit."""
    a, b = (r["events"] for r in (before, after))
    if not a or a.keys() != b.keys():
        raise ValueError("Mismatched training events")
    changes = []
    for event, outputs in a.items():
        if not outputs or outputs.keys() != b[event].keys():
            raise ValueError("Mismatched outputs")
        changes.append(fmean(v - b[event][k] for k, v in outputs.items()))
    if not all(map(math.isfinite, changes)):
        raise ValueError("Nonfinite loss")
    n = len(changes)
    lower = (math.fsum(changes) - max(changes)) / (n - 1) if n > 1 else None
    return {
        "events": n,
        "improved": sum(v > 1e-10 for v in changes),
        "worst_deletion": lower,
        "supported": lower is not None and lower > 1e-10,
    }


def _screen(study, grid, chosen, references, coarse):
    """Obtain deletion data from each original replay grid."""
    current = chosen["rule"]
    check, secondary = fit.replay(study, current["model"], grid)
    if check["problems"] or not secondary:
        raise ValueError("Unverified first revision")
    records.same(check["report"], chosen["report"], "Changed first revision")
    deletion = {
        "fine": removal(references[-1], check["report"]),
        "check": removal(coarse, secondary),
    }
    return current | {"review": check}, secondary, deletion


def _refit(study, proof, job, original, parent, references, coarse):
    """Only coefficients may change. Preserve both the original and the new fit."""
    scope = [parent["model"], parent["route"], content_hash(locks.plain(references))]
    screen = job.save(
        "ranking", scope, lambda: rank.screen(job.study, proof, job.grid, parent)
    )
    groups = screen["groups"]
    slots = {}

    def get(i, mode, objective):
        if mode != "refit" or objective != "shape":
            raise ValueError("Second structural change prohibited")
        key = select.tag(i, mode, objective)
        if key not in slots:
            group = groups[i]
            slots[key] = job.save(
                key,
                [scope, group],
                lambda: fit.attempt(
                    job.study,
                    job.grid,
                    parent,
                    references,
                    coarse,
                    group,
                    mode,
                    objective,
                    "second-" + key,
                )
                | {"tag": key},
            )
        return slots[key]

    decision = select.decide(groups, get, references[-1]["nmse"], "refit")
    details = {"search": decision, "cost": screen["cost"], "extra": 0}
    selected = decision["selected"]
    if selected is None:
        return details, None
    cohort._check_cost(parent, selected["rule"], "refit")
    payload = experiment._inspect(
        study, proof, selected, references, coarse, job.grid, screen, False
    )
    check, secondary = fit.replay(job.study, selected["rule"]["model"], job.grid)
    if check["problems"] or not secondary:
        raise ValueError("Inconsistent secondary replay")
    # In references, the last two entries are the start and first accepted repair.
    failures = features.guard(references[-2], payload["report"])
    failures += ["check/" + q for q in features.guard(original, secondary)]
    return details | {
        "original_violations": failures,
        "extra": check["integrations"],
    }, (None if failures else payload)


def _decide(panel, name, folder, key, prior, first):
    if not first:
        return {"first": None, "following": None}
    ref = panel.refs[name]
    saved, _, proof, study, anchors = experiment.baseline(
        panel.root,
        panel.public,
        name,
        ref,
        panel.prior["plan"],
        panel.prior["tasks"][name],
    )
    study, _, proof, _, references, original = experiment.restore(
        study, proof, saved, anchors, False
    )
    grid = saved["prefix"]["grid"]
    ident = first["rule"]["choice"]
    local = experiment._bind(study, proof, first["rule"])
    current, coarse, deletion = _screen(
        local, grid, prior["choices"][ident], references, original
    )
    if first["mode"] != "refit" and not all(d["supported"] for d in deletion.values()):
        return {"first": None, "following": None, "deletion": deletion}
    references.append(current["review"]["report"])
    details, second = _refit(
        study,
        proof,
        search.Search(local, folder, key, grid),
        original,
        current,
        references,
        coarse,
    )
    return {"first": ident, "following": second, "deletion": deletion, **details}


def _job(panel, name, dest, pin):
    _, prior, _, _ = cohort.case(panel, name)
    selected = prior["decisions"].get(SOURCE, {}).get("selected")
    folder, key = protocol.assignment(dest, pin, panel.refs[name])
    with _lock(folder):
        if (folder / "decision.json").exists():
            val = run.check_folder(folder, key)
        else:
            val = sealed_write(
                folder / "decision.json",
                locks.plain(
                    {
                        "key": key,
                        "source": prior["artifact_sha256"],
                        **_decide(panel, name, folder, key, prior, selected),
                        "receipts": run.receipts(folder),
                    }
                ),
            )
    if val["source"] != prior["artifact_sha256"]:
        raise ValueError("Changed first-round decision")
    return val["artifact_sha256"]


def extend(panel: cohort.Panel, dest: Path, workers: int) -> dict:
    if panel.rename or not panel.compare:
        raise ValueError("Expected comparison on original coordinates")
    cold.separate(dest, [panel.root, panel.public, panel.dest])
    with _lock(dest):
        code = identity()
        pin = locks.pin(dest, {"original": panel.ledger["artifact_sha256"]}, code)
        tasks = execute(_job, {k: (panel, k, dest, pin) for k in panel.refs}, workers)
        if code != identity():
            raise ValueError("Changed stopping study")
        return sealed_write(dest / "manifest.json", {"plan": pin, "tasks": tasks})


def read(panel: cohort.Panel, dest: Path, ledger: dict, name: str) -> dict:
    folder, key = protocol.assignment(dest, ledger["plan"], panel.refs[name])
    review = run.check_folder(folder, key, ledger["tasks"][name])
    if review["source"] != panel.ledger["tasks"][name]:
        raise ValueError("Different first-round fit")
    return review


def attach(prior: dict, extra: dict) -> dict:
    """Append the two new, separately costed choices to a reviewed panel."""
    if extra["source"] != prior["artifact_sha256"]:
        raise ValueError("Different incident")
    choices = prior["choices"].copy()
    outputs = prior["decisions"].copy()
    offer = outputs.get(SOURCE, {"slots": [], "work": {}, "selected": None})
    first = offer["selected"] if extra["first"] else None
    if first and first["rule"]["choice"] != extra["first"]:
        raise ValueError("Unverified first repair")
    supported = offer | {"selected": first}
    outputs[SUPPORTED] = supported
    result = supported.copy()
    if "search" in extra:
        update = extra["search"]
        result["slots"] = supported["slots"] + [
            "second-" + tag for tag in update["slots"]
        ]
        result["work"] = {
            k: v + update["work"][k] for k, v in supported["work"].items()
        }
    if entry := extra["following"]:
        if first is None or extra["search"]["selected"]["rule"] != entry["rule"]:
            raise ValueError("Unverified second repair")
        choices[entry["rule"]["choice"]] = entry
        result["selected"] = extra["search"]["selected"]
    outputs[SECOND] = result
    return prior | {"decisions": outputs, "choices": choices}
