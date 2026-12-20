"""Greedy, one-term graph changes with common budgets and restartable trials."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.orion_grouped import cold

from . import edits, flow, optimize, ranking

ARMS = ("refit", "broad", "staged")
ROUNDS = 6
WIDTH = 2


def identity():
    """Only the fitting program and its upstream primitives belong to a search."""
    files = [
        Path(__file__),
        *[Path(m.__file__) for m in (edits, flow, optimize, ranking)],
    ]
    return {
        "parent": cold.identity(),
        "files": {p.name: content_hash(p.read_text()) for p in files},
    }


def config(source: str, parent: dict, arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError("Unknown family policy")
    return {
        "source": source,
        "parent": parent["artifact_sha256"],
        "arm": arm,
        "rounds": ROUNDS,
        "width": WIDTH,
        "cap": optimize.CAP,
    }


def offered(
    arm: str, visit: int, blocked: set[str], previous: int
) -> tuple[int, tuple[str, ...]]:
    """Grade by the total number of factors. An exhausted tier opens the next."""
    if arm == "refit":
        return 0, ()
    if arm not in ("staged", "broad") or visit < 0:
        raise ValueError("Unsupported proposal policy")
    tier = 3 if arm == "broad" else max(previous, min(3, 1 + visit // 2))
    while True:
        pool = tuple(
            k
            for k, (_, inds) in edits.MENU.items()
            if k not in blocked and len(inds) <= tier
        )
        if len(pool) >= WIDTH or tier == 3:
            return tier, pool
        tier += 1


def _loss(trial):
    info = trial["audit"]
    return np.inf if "failure" in info else info["training_nmse"]


def _summary(arm, entry, initial, selected, archive):
    return {
        "arm": arm,
        "initial": initial,
        "selected": selected,
        "records": archive,
        "entered": len(entry),
        "counts": {
            "calls": sum(t["calls"] for t in entry),
            "attempted": len(entry),
            "failed": sum("failure" in t["audit"] for t in entry),
            "solved": sum(t["solved"] for t in archive),
            "screened": sum(t["screened"] for t in archive),
            "worst_local_gap": max((t["gap"] for t in archive), default=0.0),
        },
    }


def _run(folder, key, arm, panel, point, locked):
    def stage(tag, parent, fn):
        return locks.stage(folder, tag, content_hash([key, parent]), fn)

    tier = 0
    attempts = []
    records = []
    initial = stage("initial", None, partial(panel.audit, (), point))
    if "failure" in initial:
        raise ValueError(f"Unverified initial fit: {initial}")
    terms = ()
    blocked = set()
    selected = {"point": point.tolist(), "terms": [], "audit": initial, "id": "initial"}
    for visit in range(ROUNDS):
        prefix = f"round-{visit:02d}"
        tier, pool = offered(arm, visit, set(terms) | blocked, tier)
        proposal = {"screened": 0, "solved": 0, "local_gap": []}
        old = selected["id"]
        if arm == "refit":
            starts = [(terms, point), (terms, optimize.start(point, locked, visit))]
        elif pool:
            proposal = stage(
                prefix + "-rank",
                [selected, pool],
                partial(
                    ranking.propose,
                    panel.grid,
                    panel.y,
                    point,
                    terms,
                    optimize.live(point, locked),
                    pool,
                    WIDTH,
                ),
            )
            starts = [
                ((*terms, chosen), np.r_[point, 0.0]) for chosen in proposal["chosen"]
            ]
            blocked.update(proposal["chosen"])
        else:
            break
        scored = {}
        for i, (support, init) in enumerate(starts):
            tag = f"{prefix}-{i}"
            trial = stage(
                tag,
                [old, support, init.tolist()],
                partial(panel.fit, support, init, locked),
            )
            attempts.append(trial)
            passed = "failure" not in trial["audit"]
            scored[tag] = {
                "terms": list(support),
                "loss": _loss(trial) if passed else None,
                "calls": trial["calls"],
                "status": trial["audit"].get("failure", "passed"),
            }
            if _loss(trial) < _loss(selected) - 1e-12 * max(1.0, _loss(selected)):
                selected = {
                    "id": tag,
                    **{k: trial[k] for k in ("point", "terms", "audit")},
                }
        if selected["id"] != old:
            point = np.array(selected["point"])
            terms = tuple(selected["terms"])
            blocked.clear()
        records.append(
            {
                "before": old,
                "after": selected["id"],
                "tier": tier,
                "scores": scored,
                "solved": proposal["solved"],
                "screened": proposal["screened"],
                "gap": max(proposal["local_gap"], default=0.0),
            }
        )
    return _summary(arm, attempts, initial, selected, records)


def export(parent: dict, point: list[float], terms: list[str]) -> dict:
    names = edits.names(tuple(terms))
    return {
        "parameters": dict(zip(names, point, strict=True)),
        "terms": terms,
        "equations": edits.describe(tuple(terms)),
        **{k: parent[k] for k in ("input", "target", "orientation", "scales")},
    }


def result(root: Path, source: str, parent: dict, arm: str) -> dict:
    """Require all prior steps to match their seals before permitting prediction."""
    pin = cold.check_plan(root, config(source, parent, arm), identity())
    receipt = sealed_read(root / "choice.json")
    if receipt["plan"] != pin:
        raise ValueError("Invalid plan")
    selected = receipt["choice"]["selected"]
    if receipt["model"] != export(parent, selected["point"], selected["terms"]):
        raise ValueError("Inconsistent graph export")
    if any(
        Path(name).name != name or not name.endswith(".json")
        for name in receipt["history"]
    ):
        raise ValueError("Invalid search path")
    for name, digest in receipt["history"].items():
        if sealed_read(root / name)["artifact_sha256"] != digest:
            raise ValueError("Changed training checkpoint")
    return receipt


def fit(folder: Path, source: str, rows: list[dict], parent: dict, arm: str) -> dict:
    data, locked, p = optimize.basis(rows, parent)
    with _lock(folder):
        code = identity()
        pin = locks.pin(folder, config(source, parent, arm), code)
        if not (folder / "choice.json").exists():
            panel = optimize.Panel(data)
            history = _run(folder, pin, arm, panel, p, locked)
            selected = history["selected"]
            checkpoints = {
                path.name: sealed_read(path)["artifact_sha256"]
                for path in sorted(folder.glob("*.json"))
                if path.name != "plan.json"
            }
            if identity() != code:
                raise ValueError("Search changed while running")
            sealed_write(
                folder / "choice.json",
                {
                    "plan": pin,
                    "training_only": True,
                    "choice": history,
                    "history": checkpoints,
                    "model": export(parent, selected["point"], selected["terms"]),
                    "scientific_assessment": "unresolved",
                },
            )
        return result(folder, source, parent, arm)
