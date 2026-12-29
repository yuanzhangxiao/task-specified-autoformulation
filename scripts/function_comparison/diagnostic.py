"""Compare the unmodified invitation rule to asking on additional stable sites."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from scripts.discovery_llm.dialogue import Dialogue
from scripts.function_revision import (
    competition,
    exchange,
    field,
    geometry,
    optimize,
    policy,
    renewal,
    screen,
    trials,
)
from scripts.verification_feedback import revise


def _explore(t, report: dict):
    """Recover a probed site by numerical evidence, without using task identifiers."""
    candidates = [
        r for r in report["diagnostic"]["locations"] if r["distinct_gain"] > 1e-12
    ]
    if not candidates:
        return None
    row = min(candidates, key=lambda r: round(r["mean"], 12))
    point = policy._at(report, report["anchor"])
    f = field.build(t.brief, point["model"], None)
    tr = geometry.trace(f, t.data, np.array(point["result"]["theta"]))
    left, right = row["axes"]
    coords = np.column_stack([tr.levels(left), tr.levels(right)])
    probes = tr.project(row["target"], screen._basis(*coords.T, left == right))
    site = screen.Site(
        tr, row["target"], row["axes"], coords, tr.panel.scores(probes), probes
    )
    if any(site.summary()[k] != row[k] for k in site.summary()):
        raise ValueError("Failed to reconstruct recorded site")
    return site


def _looser(ledger, report: dict):
    """Reopen only a failed site decision by trying a first library batch there."""
    old, inc = report["original"], policy._at(report, report["anchor"])
    try:
        site = _explore(ledger.problem.data, report)
        if site is None:
            return report, None
        bank = competition.nominate(site, list(screen.LIBRARY))
    except optimize.FAILURES as exc:
        return report | {"issue": type(exc).__name__}, None
    picks = competition.allocation(site, bank, "library")[: competition.SLOTS]
    fits = policy._run(ledger, inc, policy._unique(old, inc), picks, 1)
    best = trials.best(inc, fits)
    gate = screen.escalation(
        site,
        bank["ranked"],
        policy._design_loss(best, report["groups"]),
        stable=all(map(policy._stable, fits)),
        negative_screen=competition.negative(bank),
    )
    return report | {
        "gate": gate,
        "library": bank,
        "incumbent": best["slot"],
        "slots": report["slots"] + fits,
        "extra_location": site.summary(),
    }, site


@dataclass
class Prefix:
    """The same tasks, fitted prefix and evidence across all shape producers."""

    ledger: trials.Ledger
    primary: dict
    active: dict
    site: screen.Site | None
    previous: str
    tier: str

    def invitation(self, profile: dict) -> dict:
        if self.site is None:
            raise ValueError("No eligible invitation")
        return exchange.invitation(
            self.ledger.problem.data.brief,
            profile,
            self.previous,
            self.active["evidence"],
        )

    def library(self, *, standard: bool) -> dict:
        if self.site is not None and (not standard or self.tier == "standard"):
            return self._finish(None)
        return result(self.primary if standard else self.active, [])

    def propose(self, dialog: Dialogue) -> dict:
        """The remote plan must match the exact evidence and fit checkpoint."""
        receipt = exchange.ask(dialog, self.invitation(dialog.profile))
        return self._finish(receipt)

    def _finish(self, receipt: dict | None):
        """Mirror the frozen last three slots, including deterministic reserve."""
        if self.site is None:
            raise ValueError("No rate site")
        r = self.active
        renewed = "initial_gate" in r
        bank = r["recheck"]["library"] if renewed else r["library"]
        prior = bank["ranked"] + (r["library"]["ranked"] if renewed else [])
        extra, fresh = None, []
        if receipt:
            ops = receipt["draws"][0]["operations"]
            if ops:
                try:
                    extra = competition.nominate(self.site, ops, previous=prior)
                    fresh = competition.allocation(self.site, extra, "proposal")
                except optimize.FAILURES as exc:
                    extra = {"issue": type(exc).__name__}
        if renewed:
            reserves = renewal.reserve(self.site, bank, r["slots"][1:])
            picks = (fresh + reserves)[: competition.SLOTS]
        else:
            reserves = competition.allocation(self.site, bank, "library")
            picks = competition.late(reserves, fresh)
        anchor = policy._at(r, r["anchor"])
        priors = policy._unique(r["original"], anchor, policy._at(r, r["incumbent"]))
        # An identical slot at an identical fitted point needs only one solve.
        fits = policy._run(self.ledger, anchor, priors, picks, len(r["slots"]))
        return result(r, fits) | {"language": receipt, "extra_directions": extra}


def result(report: dict, more: list) -> dict:
    slots = report["slots"] + more
    if len(slots) > 1 + 2 * competition.SLOTS or len({r["slot"] for r in slots}) != len(
        slots
    ):
        raise ValueError("Budget violation")
    incumbent = policy._at(report, report["incumbent"])
    winner = trials.best(incumbent, more)
    return {
        "selected": winner,
        "incumbent": incumbent["slot"],
        "slots": slots,
        "language": None,
        "extra_directions": None,
        "work": {
            "starts": len(slots),
            "calls": sum(x["work"]["calls"] for x in slots),
            "audits": sum(x["work"]["audits"] for x in slots),
            "proposed_starts": sum(x["source"] == "proposal" for x in slots),
        },
    }


def prepare(ledger: trials.Ledger, original: dict, *, broader: bool = True) -> Prefix:
    """Commit the ordinary gate and any research-only departure separately."""
    primary, site = policy.first(ledger, original)
    pin = revise.record(
        ledger.root, "screen", {"plan": ledger.plan, **primary}, ledger.verify
    )
    gate = primary["gate"]
    if gate["ask"]:
        if site is None:
            raise ValueError("Incomplete standard screen")
        return Prefix(ledger, primary, primary, site, pin, "standard")
    stop = Prefix(ledger, primary, primary, None, pin, "closed")
    if not broader:
        return stop
    active = primary
    tier = "after_library"
    if gate["reason"] == "no_shared_rate_evidence":
        tier = "earlier_site"
        active, site = _looser(ledger, primary)
    elif gate["reason"] not in {"no_repeated_advantage", "library_adequate"}:
        return stop
    decision = active["gate"]
    usable = site is not None and (
        decision["ask"]
        or decision["reason"] in {"no_repeated_advantage", "library_adequate"}
    )
    if usable:
        anchor = policy._at(active, active["anchor"])
        evidence = exchange.evidence(
            ledger.problem,
            anchor,
            site,
            decision | {"ask": True, "reason": "sensitivity_only"},
            active["slots"][1:],
        )
        active = active | {"evidence": evidence}
    detail = {"ordinary": pin, "tier": tier, "active": active, "allow_request": usable}
    link = revise.record(ledger.root, "broader", detail, ledger.verify)
    return replace(
        stop,
        active=active,
        site=site if usable else None,
        previous=link,
        tier=tier if usable else "closed",
    )
