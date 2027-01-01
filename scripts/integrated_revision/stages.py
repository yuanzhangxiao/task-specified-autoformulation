"""The same deterministic continuation of each independently formed pool."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.formal_evaluation import identity as ids
from scripts.function_revision import policy, runner, trials
from scripts.graph_release import locks
from scripts.model_discovery import pipeline
from scripts.protected_functions import arms, opportunity, single
from scripts.robust_transfer import backup, menu
from scripts.scratch_transfer import training

from . import archive, checks
from .intervals import Intervals


@dataclass(frozen=True)
class Turn:
    """Explicit offline language exchange, absent in deterministic controls."""

    profile: dict
    prior: dict
    reply: tuple[Path, str] | None


def _scientific(problem, pool, home, plan, verify):
    directory = home / "scientific"
    if not verify:
        directory.mkdir(parents=True, exist_ok=True)
    out = pipeline.decide(problem, pool, directory, plan, False, "static", verify)
    pin = p.save(directory / "decision.json", locks.plain(out), verify=verify)
    return ids.read(directory / "decision.json", pin)


def _library(problem, base, home, plan, verify):
    path = home / "library"
    if not verify:
        path.mkdir(parents=True, exist_ok=True)
    row = runner._ordinary(base)
    if row is None or "readout" in row["fit"]["option"]:
        extra = runner._unsupported(row, None)
    else:
        ledger = trials.Ledger(problem, path, p.digest([plan, base[p.SEAL]]), verify)
        extra = policy.revise_rate(ledger, trials.parent(problem, row), None)
    body = {"parent": base[p.SEAL], "covered": problem.context.program.covered, **extra}
    pin = p.save(path / "decision.json", locks.plain(body), verify=verify)
    return ids.read(path / "decision.json", pin), training.screen_at(path, body)


def intervention(problem, home, plan, lib, screen, turn, verify):
    """Route to structure, recovery or a conditional scalar term before fitting."""
    site = opportunity.review(problem, lib, screen)
    selected = lib["selected"]
    invited = arms.groups(site.details)["routed"]
    kind = "library" if invited == "language" and not turn else invited
    path = home / "routed"
    stage = p.save(
        path / "offer.json",
        locks.plain(
            {
                "plan": plan,
                "library": lib[p.SEAL],
                "invited": invited,
                "kind": kind,
                "site": site.details,
                "evidence": site.evidence,
            }
        ),
        verify=verify,
    )
    response = single._receive(
        path,
        turn.profile if turn else None,
        screen,
        site,
        kind,
        stage,
        {"language": turn.prior} if turn else {},
        turn.reply if turn else None,
        verify,
        problem.data.brief,
    )
    tag = p.save(
        path / "request.json",
        {"offer": stage, "replies": response["replies"] if response else None},
        verify=verify,
    )
    ledger = trials.Ledger(problem, path, tag, verify)
    slots, ranking = single._start(ledger, site, selected, kind, response, lib["slots"])
    winner = arms._arm(selected, lib["covered"], slots, response)
    body = {
        "request": tag,
        "invited": invited,
        "kind": kind,
        "answer": response,
        "options": ranking,
        "attempts": slots,
        "decision": winner,
    }
    digest = p.save(path / "result.json", locks.plain(body), verify=verify)
    return ids.read(path / "result.json", digest)


def _state(strategy):
    if not strategy:
        return None
    entry = strategy["selected"][strategy["forecast"]]
    fit = entry["fit"]
    return fit["option"] | {
        "addition": None,
        "result": fit["result"],
        "review": entry["assessment"],
    }


def _evidence(problem, table, lib, route):
    ev = Intervals(problem.data)
    stages = {
        "initial": _state(table.get("initial")),
        "revision": _state(table.get("revision")),
        "library": lib["selected"],
        "routed": route["decision"]["selected"],
    }
    output = {}
    before = None
    for stage, point in stages.items():
        finding = checks.collect(ev, point)
        losses = []
        if before and point and "model" in before and "model" in point:
            losses = checks.preservation(ev, before, point)
        output[stage] = {
            "diagnostic": finding,
            "regressions": losses,
            "identity": backup.identity(point) if point else None,
            "loss": point["result"]["loss"] if point else None,
            "supported": menu.supported(problem, point),
        }
        before = point
    return output


def _work(base, lib, route):
    revision = base["strategies"].get(base["primary"], {})
    rows = {
        "revision": {
            "starts": revision.get("charged", 0),
            "calls": revision.get("numerical_calls", 0),
        },
        "library": lib["effort"],
        "routed": route["decision"]["extra"],
    }
    for label, cap in (("revision", 20), ("library", 7), ("routed", 3)):
        s = rows[label]
        if not (0 <= s["starts"] <= cap and 0 <= s["calls"] <= s["starts"] * 108):
            raise ValueError("Exceeded continuation budget")
    return rows


def advance(problem, home, pool, registration, *, prior=None, verify=False, turn=None):
    """Use only the current fitting problem. Later stages cannot see rivals."""
    plan = p.save(
        home / "entry.json",
        {
            "registration": registration,
            "eligible": p.digest(pool["trials"]),
            "function_profile": turn.profile if turn else None,
        },
        verify=verify,
    )
    reuse = bool(prior and pool["trials"] == prior.pool["trials"])
    if reuse:
        base = prior.archive
        lib = prior.library
        if (
            lib["parent"] != base[p.SEAL]
            or lib["mode"] != "library"
            or lib["language"]
            or base["inputs"] != problem.identity
            or base["pool"] != prior.pool[p.SEAL]
            or base["language"]["policy"] != "static"
        ):
            raise ValueError("Ineligible previous scientific choice")
        screen = training.screen_at(prior.folder.parent.parent / "library", lib)
    else:
        base = _scientific(problem, pool, home, plan, verify)
        lib, screen = _library(problem, base, home, plan, verify)
    route = intervention(problem, home, plan, lib, screen, turn, verify)
    b = archive.Parent(
        problem,
        pool,
        menu.commitments(screen, lib),
        route["decision"]["selected"],
        route["attempts"],
    )
    if b.point:
        backup.authenticate(problem, b.point)
    report = {
        "entry": plan,
        "original_reused": reuse,
        "base": base[p.SEAL],
        "library": lib[p.SEAL],
        "route": route[p.SEAL],
        "invited": route["invited"],
        "kind": route["kind"],
        "work": _work(base, lib, route),
        "stages": _evidence(problem, base["strategies"], lib, route),
        "prior": [backup.name(v) for v in b.keep],
        "parent": backup.name(b.point),
    }
    digest = p.save(home / "chain.json", locks.plain(report), verify=verify)
    return b, digest
