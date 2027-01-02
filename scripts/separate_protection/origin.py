"""Immutable sources for a training-only continuation, including prior proofs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

from scripts.boundary_portfolio import choose, continuation, continue_panel, panel
from scripts.boundary_portfolio import method as previous
from scripts.boundary_portfolio import single as constructor
from scripts.discovery_llm import protocol as p
from scripts.graph_release import locks
from scripts.information_revision import upstream
from scripts.joint_admission import admit, fit, history
from scripts.joint_admission import method as old


def require(ok):
    if not ok:
        raise ValueError("Training identity, history or prior model changed")


@dataclass(frozen=True)
class Initial:
    service: dict
    lock: str
    history: tuple | None
    charges: dict


def _commitments(problem, location, raw, parent, guarded, service):
    """Reopen an accepted joint design without importing any other fit into it."""
    q = service["selected"]
    meta = raw["completion"]
    require(
        p.digest(parent) == meta["parent"]
        and p.digest(guarded) == meta["incumbent"]
        and q["admissible"]
        and q["boundary"]["verified"]
    )
    spec, recipe = continue_panel.selected(SimpleNamespace(source=location), raw, q)
    base = parent["selected"]
    judge = admit.Judge.build(problem, base["model"], guarded["selected"], base)
    ref = fit.Reference.measure(problem.data, judge.waves, guarded["selected"])
    require(
        spec["limits"] == locks.plain(asdict(ref))
        and spec["features"] == locks.plain(judge.captures)
    )
    offer, blocks = continuation.offer(q, recipe)
    return judge, offer, blocks


def archived(problem, item) -> Initial:
    """Read the exact terminal service. Only promotions need the old chart."""
    job, ancestry, receipt, home = item
    prev = p.load(home / "case.json", receipt["decision"])
    service = upstream.model(home, prev, choose.PRIMARY)
    portfolio = prev["completion"]
    check = None
    if portfolio["pool"] != choose.COPIED[0]:
        raw, services = panel.inherited(job)
        anchor, holder = ancestry
        parent, guarded, _, _ = holder.read(anchor)
        require(
            service == services[portfolio["pool"]]
            and guarded == services["guarded"]
            and not portfolio["derived"]
        )
        check = _commitments(problem, job.source, raw, parent, guarded, service)
    elif not portfolio["derived"]:
        require(service == upstream.model(home, prev, choose.COPIED[0]))
    return Initial(service, receipt["decision"], check, {})


def from_scratch(problem, packet: Path, request: Path, root: Path, verify: bool, **kw):
    """Run the automatic constructor exactly once and retain its ordinary service."""
    base = constructor.fit(packet, request, root, verify=verify, **kw)
    if base["status"] == "awaiting_responses":
        return base
    require(base["status"] == "complete")
    tag = base["pin"]
    lock = p.load(root / "lock.json", tag)
    plan = p.load(root / "plan.json", lock["plan"])
    require(
        plan["method"] == previous.version()
        and plan["inputs"] == problem.identity
        and plan["packet"] == packet.name
    )
    service = upstream.model(root, lock, choose.PRIMARY)
    portfolio = lock["portfolio"]
    check = None
    if portfolio["pool"] != choose.COPIED[0]:
        code = old.version()
        guarded, before, parent, _, _ = history.standalone(
            root / "previous",
            lock["source"],
            packet,
            problem.identity,
            code["inherited"],
            code["completion"],
        )
        raw = {"completion": lock["summary"], "models": before["models"]}
        check = _commitments(problem, root / "training", raw, parent, guarded, service)
    cost = {
        k: base[k]
        for k in ("original_completion_work", "previous_guard_work", "additional_work")
    }
    return Initial(service, tag, check, cost)
