"""Controlled comparison of what to fit after the same initial ODE models."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.orion_training import public_rows

from . import (
    basis,
    blocked,
    construct,
    flow,
    flow_revision,
    flow_search,
    flow_solve,
    flow_terms,
    guard,
    guard_replay,
    language,
    locks,
)
from .search import Problem
from .topology import Graph

ARMS = ("prefix", "breadth", "revision", "transfer")
PARENTS = 8
EXTRA = 4


def implementation():
    return {
        "comparison": locks.revision("allocation", "blocked"),
        "flow": flow.implementation(),
        "guard": guard.implementation(),
        "prefix": PARENTS,
        "extra": EXTRA,
        "arms": list(ARMS),
    }


def _slot(root: Path, name: str, pin: str, op):
    """Keep wall time in a separate sidecar, outside all decision inputs."""
    start = perf_counter()
    fresh = not (root / (name + ".json")).exists()
    value = locks.stage(root, name, pin, op)
    if fresh:
        sealed_write(
            root / (name + "-time.json"),
            {"seconds": perf_counter() - start, "parent": pin},
        )
    return value


def _guard(choice: dict, c: dict, prompt: str, train: list) -> dict:
    if choice["route"] == "abstain":
        return {"route": "abstain", "checks": [], "reason": choice["reason"]}
    clauses = guard._clauses(prompt, c)
    design = [inputs(r) for r in train]
    checks = []
    for i, m in enumerate([choice["model"], *choice["alternatives"]]):
        try:
            result = guard._alternative(choice, m, i, c, clauses, design)
        except guard_replay.FAILURES as error:
            result = {"verdict": "abstain", "reasons": [guard._reason(error)]}
        checks.append(result)
    if any(v["verdict"] != "pass" for v in checks):
        return {"route": "abstain", "reason": "review_forecast_guard", "checks": checks}
    return {"route": choice["route"], "reason": choice["reason"], "checks": checks}


def allocate(roster: list, edits: list, order: list) -> dict:
    """Same number of new fit slots, retaining the option to keep a parent."""
    if sorted(order) != list(range(len(edits))):
        raise ValueError("Expected a permutation of the residual pool")
    if len(roster) > PARENTS + EXTRA:
        raise ValueError("Unexpected initial pool")
    parent = roster[:PARENTS]
    h = min(len(roster) - len(parent), EXTRA, len(edits))
    slots = {
        "prefix": [],
        "breadth": roster[PARENTS : PARENTS + h],
        "revision": edits[:h],
        "transfer": [edits[i] for i in order[:h]],
    }
    for extra in slots.values():
        group = parent + extra
        if len(set(map(flow_revision.signature, group))) != len(group):
            raise ValueError("Duplicate proposal in a fit budget")
    return slots


def _roster(root: Path, pin: str, prompt: str, train: list[dict]) -> dict:
    c = language.interpret(prompt, train)
    if c["independent_gaussian_sd"] or c["error_bounds"]:
        raise ValueError("Registered comparison is noise-free without error law")
    cuts = construct.compile_evidence(c, train)
    if "impossible" in cuts.report or "excluded" in cuts.report:
        raise ValueError("Contradictory public design in allocation comparison")
    problem = Problem(Graph(), (), cuts.required, cuts.forbidden, cuts.statistical)
    info = flow_terms.geometry(c, train, basis.settings(train, c))
    data, records = flow_solve.prepare(c, info, train)
    screens = [
        _slot(
            root,
            "local-" + rule,
            pin,
            lambda mode=rule: flow_search.proposals(train, c, info, cuts, mode),
        )
        for rule in flow_terms.POLICY["conventions"]
    ]
    roster = flow._roster(screens)
    public = content_hash([prompt, train])

    def attempt(proposal):
        if not problem.eligible(flow_search.graph(proposal["equations"])):
            raise ValueError("Invalid nominated support")
        model = proposal | {"contract": c, "settings": info}
        return _slot(
            root,
            "fit-" + content_hash(proposal),
            content_hash([pin, model]),
            lambda: flow._refine(model, data, records),
        )

    prefix = roster[:PARENTS]
    parents = [attempt(o) for o in prefix]
    parent_key = content_hash([pin, parents])
    edits = _slot(
        root,
        "edits",
        parent_key,
        lambda: {"list": flow_revision.revisions(parents, problem, train)},
    )["list"]
    rank = _slot(
        root,
        "order",
        content_hash([parent_key, edits]),
        lambda: blocked.order(edits, train, info),
    )
    slots = allocate(roster, edits, rank["order"])
    counts = {k: len(v) for k, v in slots.items()}
    chosen = {}
    keys = [content_hash(m) for m in prefix]
    seen = set(keys)
    for arm, extra in slots.items():
        trials = [*parents, *(attempt(x) for x in extra)]
        extra_keys = [content_hash(x) for x in extra]
        seen.update(extra_keys)
        decision = flow._choose(trials, problem, c, records, screens)
        pick = sealed_write(
            root / (arm + ".json"),
            locks.plain(
                {
                    "plan": pin,
                    "public": public,
                    "engine": "continuous",
                    "semantics": content_hash(flow.implementation()),
                    "arm": arm,
                    "slots": [*keys, *extra_keys],
                    "fit_receipts": list(map(content_hash, trials)),
                    **decision,
                }
            ),
        )
        check = locks.stage(
            root,
            arm + "-guard",
            pick["artifact_sha256"],
            lambda ch=pick: _guard(ch, c, prompt, train),
        )
        selected = flow_revision.signature(pick["model"]) if pick["model"] else None
        chosen[arm] = {
            "decision": pick["artifact_sha256"],
            "guard": content_hash(check),
            "route": check["route"],
            "reason": check["reason"],
            "primary": selected,
            "work": pick["work"],
            "extra": len(extra),
            "selected_extra": selected in {flow_revision.signature(x) for x in extra},
        }
    return {
        "plan": pin,
        "public": public,
        "training_ids": [r["trajectory_id"] for r in train],
        "initial_pool": len(roster),
        "prefix": len(prefix),
        "residual_pool": len(edits),
        "omission_scores_unavailable": rank["incomplete"],
        "residual_extras_shared": len(
            set(rank["order"][: counts["transfer"]]) & set(range(counts["revision"]))
        ),
        "extra_slots": counts,
        "unique_fits": len(seen),
        "choices": chosen,
    }


def fit(root: Path, prompt: str, rows: list) -> dict:
    train = public_rows(prompt, rows)
    with _lock(root):
        code = implementation()
        pin = locks.pin(root, {"public": content_hash([prompt, train])}, code)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = _roster(root, pin, prompt, train)
        if code != implementation():
            raise ValueError("Changed study")
        return sealed_write(root / "receipt.json", locks.plain(result))


def read(root: Path, saved: dict, arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError("Unknown allocation")
    receipt = sealed_read(root / "receipt.json")
    plan = sealed_read(root / "plan.json")
    choice = sealed_read(root / (arm + ".json"))
    guard_record = sealed_read(root / (arm + "-guard.json"))
    if (
        saved != receipt
        or plan["artifact_sha256"] != saved["plan"]
        or choice["arm"] != arm
        or choice["plan"] != saved["plan"]
        or choice["public"] != saved["public"]
        or plan["code"] != implementation()
        or choice["artifact_sha256"] != saved["choices"][arm]["decision"]
        or guard_record["plan"] != choice["artifact_sha256"]
        or content_hash(guard_record["value"]) != saved["choices"][arm]["guard"]
        or guard_record["value"]["route"] != saved["choices"][arm]["route"]
    ):
        raise ValueError("Changed arm")
    for slot, receipt_id in zip(choice["slots"], choice["fit_receipts"], strict=True):
        if (
            content_hash(sealed_read(root / ("fit-" + slot + ".json"))["value"])
            != receipt_id
        ):
            raise ValueError("Fit changed")
    return choice
