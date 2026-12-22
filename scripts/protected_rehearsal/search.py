"""Commit protected refits first, then explore and simplify an equation family."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from autoformalism.staged_topology import content_hash
from scripts.coupled_revision import effort, protocol, trial

from . import policy, shapes


@dataclass
class Search:
    study: shapes.Study
    folder: Path
    key: str
    grid: dict

    def save(self, tag: str, scope: object, build: Callable) -> dict:
        """Tie every attempt to the grid, input, source code and preceding choices."""
        digest = content_hash([self.key, self.grid, tag, scope])
        return trial.save(self.folder, tag, digest, build)


def origin(study: shapes.Study, grid: dict) -> dict:
    model = study.team.initial()
    check = study.review(model, grid)
    if check["problems"]:
        raise ArithmeticError("Original failed replay " + str(check["problems"]))
    return {"id": "parent", "model": model, "review": check}


def _profile(search, label, inc, expand, previous):
    def run():
        data = protocol.screen(
            search.study, search.grid, inc, expand=expand, old=previous
        )
        data.pop("packet", None)
        return data

    return search.save(f"{label}-ranking", [inc["model"], previous, expand], run)


def screen_slot(row: dict, refs: list[dict]) -> tuple[dict, list[dict]]:
    """Record exactly which old-policy passers were rejected by the extra checks."""
    options = {q["id"]: q for q in row["admitted"]}
    audits, accepted = [], []
    for a in row["slot"]["audits"]:
        extra = []
        if not a["violations"]:
            q = options.pop(a["id"])
            extra = policy.guard(q["review"], refs)
            if not extra:
                accepted.append(q)
        audits.append(a | {"added_checks": extra})
    if options:
        raise ValueError("Checkpoint not bound to a slot")
    return row["slot"] | {"audits": audits}, accepted


def round_of_fits(
    search: Search,
    label: str,
    refs: list[dict],
    slots: list[int],
    history: set | None,
    previous: list,
) -> tuple[list[dict], list[dict], list[dict], dict]:
    """The provisional first expansion is allowed to seed a second proposal."""
    study, grid = search.study, search.grid
    inc, base = refs[-1], refs[0]
    screen = _profile(search, label, inc, history is None, previous)
    cards = protocol.cards(screen, "bank") if history is None else [None] * len(slots)
    logs, options = [], []
    for j, item in zip(slots, cards, strict=True):
        tag = f"{label}-slot{j}"
        if history is None and not item:
            logs.append(
                {
                    "tag": tag,
                    "status": "no_eligible_equation",
                    "calls": 0,
                    "audits": [],
                    "term": None,
                }
            )
            continue
        term = item["term"] if item else None
        m, coords = effort.coordinates(
            study.team, inc["model"], screen["refit"], j, term, history
        )
        if history is not None and coords:
            history.add(effort.fingerprint(m, j, coords))
        fit = search.save(
            tag,
            [m, coords, [q["id"] for q in refs], trial.LIMIT],
            lambda point=m, col=coords, slot=j, name=tag: effort._attempt(
                study, grid, base, inc, point, col, slot, trial.LIMIT, name
            ),
        )
        record, admitted = screen_slot(fit, refs)
        logs.append(record | {"term": term, "from": inc["id"]})
        options.extend(admitted)
    info = {k: screen[k] for k in ("costs", "activation") if k in screen}
    return logs, options, [q["term"] for q in screen["bank"]], info


def equations(search: Search, base: dict) -> tuple[dict, list, list, dict]:
    """Return all committed references and both versions of the expansion choice."""
    stages = {"parent": base}
    reports, history, refs, profiles = [], set(), [base], {}
    for i, slots in enumerate((protocol.FIRST, protocol.WIDE, protocol.FINAL)):
        label = f"refit{i}"
        log, admitted, _, info = round_of_fits(search, label, refs, slots, history, [])
        profiles[label] = info
        reports.extend(log)
        if admitted:
            refs.append(min(admitted, key=policy.error))
    stages["refit"] = refs[-1]
    pool, previous, provisional = [refs[-1]], [], refs.copy()
    for i, slots in enumerate((protocol.WIDE, protocol.FINAL)):
        label = f"expand{i}"
        log, admitted, previous, info = round_of_fits(
            search, label, provisional, slots, None, previous
        )
        profiles[label] = info
        reports.extend(log)
        pool.extend(admitted)
        if admitted:
            provisional.append(min(admitted, key=policy.error))
    stages["expanded"] = min(pool, key=policy.error)
    stages["simple"] = policy.simplest(pool)
    if stages["simple"]["id"] != refs[-1]["id"]:
        refs.append(stages["simple"])
    profiles["pool"] = [
        {"id": v["id"], "nmse": policy.error(v), "cost": list(policy.cost(v))}
        for v in pool
    ]
    return stages, reports, refs, profiles
