"""Bounded policy for a single optional function request after ordinary revision."""

from __future__ import annotations

import numpy as np

from scripts.discovery_llm.dialogue import Dialogue
from scripts.verification_feedback import revise

from . import competition, exchange, field, geometry, optimize, renewal, screen, trials


def _design_loss(record: dict, groups: list) -> np.ndarray:
    values = np.array(record["result"]["per_event"])
    return np.array([values[indices].mean() for indices in groups])


def _probe(t, anchor: dict):
    b = t.brief
    f = field.build(b, anchor["model"], None)
    result = anchor["result"]
    tr = geometry.trace(f, t.data, np.array(result["theta"]))
    return screen.locate(tr, result["edges"])


def _run(ledger, anchor: dict, comparisons: list, offers: list, first: int) -> list:
    return [
        ledger.attempt(
            f"rate-{i}", item["source"], anchor, comparisons, item["addition"]
        )
        for i, item in enumerate(offers, first)
    ]


def _unique(*records):
    return list({r["slot"]: r for r in records}.values())


def _stop(reason: str) -> dict:
    return {"gate": {"ask": False, "reason": reason}}


def _stable(item):
    return (
        item["progress"]["stable"]
        and item["result"] is not None
        and item["review"] is not None
    )


def first(ledger: trials.Ledger, original: dict):
    """Compare simple explanations before creating an outbox."""
    t = ledger.problem.data
    groups = geometry.designs(t.data)
    report = {
        "groups": groups,
        "original": original,
        "slots": [],
        "incumbent": "original",
    }
    if len(groups) < 3:
        return report | _stop("too_few_independent_designs"), None
    if float(_design_loss(original, groups).mean()) <= screen.ABS:
        return report | _stop("already_accurate"), None
    refit = ledger.attempt("refit", "refit", original, [original], None)
    report["slots"].append(refit)
    anchor = trials.best(original, [refit])
    report["anchor"] = report["incumbent"] = anchor["slot"]
    if not _stable(refit):
        return report | _stop("unresolved_optimization"), None
    if float(_design_loss(anchor, groups).mean()) <= screen.ABS:
        return report | _stop("refit_adequate"), None
    try:
        site, probe = _probe(t, anchor)
        report["diagnostic"] = probe
        if site is None:
            return report | _stop(probe.get("reason", "no_shared_rate_evidence")), None
        bank = competition.nominate(site, list(screen.LIBRARY))
    except optimize.FAILURES as exc:
        return report | _stop("unresolved_screen") | {
            "exception": type(exc).__name__
        }, None
    report["library"] = bank
    offers = competition.allocation(site, bank, "library")
    batch = _run(
        ledger, anchor, _unique(original, anchor), offers[: competition.SLOTS], 1
    )
    report["slots"].extend(batch)
    winner = trials.best(anchor, batch)
    report["incumbent"] = winner["slot"]
    retained = _design_loss(winner, groups)
    gate = screen.escalation(
        site,
        bank["ranked"],
        retained,
        stable=all(map(_stable, batch)),
        negative_screen=competition.negative(bank),
    )
    if winner["addition"] is not None and gate["reason"] == "no_repeated_advantage":
        try:
            update, replacement = renewal.recheck(t, site, winner)
        except optimize.FAILURES as exc:
            update, replacement = (
                {"reason": "unresolved_recheck", "exception": type(exc).__name__},
                None,
            )
        report["recheck"] = update
        if replacement is not None:
            site = replacement
            report["initial_gate"] = gate
            gate = update["gate"] | {
                "reason": "replacement_supported_after_library_fit"
            }
    report["gate"] = gate
    if gate["ask"]:
        reference = winner if "initial_gate" in report else anchor
        report["evidence"] = exchange.evidence(
            ledger.problem, reference, site, gate, batch
        )
    return report, site


def _at(report, key):
    return next(r for r in [report["original"], *report["slots"]] if r["slot"] == key)


def revise_rate(ledger: trials.Ledger, original: dict, dialog: Dialogue | None) -> dict:
    """Seal the decision before collection. Library mode receives the same budget."""
    report, site = first(ledger, original)
    seal = revise.record(
        ledger.root, "screen", {"plan": ledger.plan, **report}, ledger.verify
    )
    incumbent = _at(report, report["incumbent"])
    receipt, extra, fresh = None, None, []
    if report["gate"]["ask"]:
        anchor = _at(report, report["anchor"])
        renewed = "initial_gate" in report
        library = report["recheck"]["library"] if renewed else report["library"]
        prior = library["ranked"]
        if renewed:
            prior = prior + report["library"]["ranked"]
        if dialog is not None:
            plan = exchange.invitation(
                ledger.problem.data.brief, dialog.profile, seal, report["evidence"]
            )
            receipt = exchange.ask(dialog, plan)
            proposed = receipt["draws"][0]["operations"]
            if proposed:
                try:
                    extra = competition.nominate(site, proposed, previous=prior)
                    fresh = competition.allocation(site, extra, "proposal")
                except optimize.FAILURES as exc:
                    extra = {"issue": type(exc).__name__}
        if renewed:
            fallback = renewal.reserve(site, library, report["slots"][1:])
            offers = (fresh + fallback)[: competition.SLOTS]
        else:
            fallback = competition.allocation(site, library, "library")
            offers = competition.late(fallback, fresh)
        batch = _run(
            ledger,
            anchor,
            _unique(original, anchor, incumbent),
            offers,
            len(report["slots"]),
        )
        report["slots"].extend(batch)
        winner = trials.best(incumbent, batch)
    else:
        winner = incumbent
        if dialog and (dialog.received or dialog.folder.exists()):
            raise ValueError("No invitation was justified for this reply")
    slots = report["slots"]
    effort = {
        "starts": len(slots),
        "cap": 1 + 2 * competition.SLOTS,
        "calls": sum(r["work"]["calls"] for r in slots),
        "audits": sum(r["work"]["audits"] for r in slots),
        "cap_per_start": optimize.LIMIT,
        "proposed_starts": sum(r["source"] == "proposal" for r in slots),
        "logical_calls": int(receipt is not None),
        "http_attempts": receipt["draws"][0]["attempts"] if receipt else 0,
    }
    if effort["starts"] > effort["cap"] or len({r["slot"] for r in slots}) != len(
        slots
    ):
        raise ValueError("Duplicate or excessive fit invitations")
    return {
        "screen": seal,
        "recheck": report.get("recheck", {}).get("reason"),
        "gate": report["gate"],
        "language": receipt,
        "extra_directions": extra,
        "incumbent": incumbent["slot"],
        "slots": slots,
        "selected": winner,
        "effort": effort,
    }
