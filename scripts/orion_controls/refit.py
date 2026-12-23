"""Use all remaining general opportunities on the original coefficient graph."""

from pathlib import Path

from autoformalism.research.integrated_forecast import inputs
from scripts.coupled_revision import placement, protocol, review
from scripts.protected_rehearsal import (
    audit,
    joint,
    nominate,
    policy,
    predict,
    response,
    search,
    shapes,
)

from . import PROTOCOL


def _rounds(job: search.Search, base: dict):
    """Repeat the frozen coefficient blocks with one shared duplicate ledger."""
    first, wide, final = protocol.FIRST, protocol.WIDE, protocol.FINAL
    batches = (first, wide, final, wide, final, first, first)
    if list(map(len, batches)) != PROTOCOL["refit"]["general_blocks"]:
        raise ValueError("Unexpected fixed-structure schedule")
    refs, history, logs, profiles = [base], set(), [], {}
    for i, slots in enumerate(batches):
        label = f"refit{i}"
        log, options, _, info = search.round_of_fits(
            job, label, refs, slots, history, []
        )
        if any(s.get("term") is not None for s in log):
            raise ValueError("Unexpected equation expansion")
        profiles[label] = info
        logs.extend(log)
        if options:
            refs.append(min(options, key=policy.error))
    return refs, logs, profiles


def _focused(job: search.Search, refs: list[dict]):
    """Reproduce joint.recover up to the boundary where graph edits would begin."""
    study = job.study
    current = refs[-1]
    focus = policy.missing(
        current["review"]["report"], study.rows, study.team.law.targets
    )
    if focus is None:
        return current, [], None, {}, "no_failed_informative_response"
    m = current["model"]
    info = job.save(
        "sensitivity",
        [focus, m, [q["id"] for q in refs]],
        lambda: nominate.coordinates(study, job.grid, m, focus),
    )
    ranked = info["ranked"]
    if not ranked:
        return current, [], focus, info, "no_active_coordinates"
    logs = []
    for i in range(PROTOCOL["refit"]["focused"]):
        if i and not any(
            response._span(study.team, j, m["point"][j]) > 0
            for j in ranked[: placement.BLOCK + 1]
        ):
            break
        log, accepted = joint._attempt(job, refs, focus, ranked, f"focused{i}")
        logs.append(log)
        if accepted:
            return policy.simplest(accepted), logs, focus, info, "refit_repaired"
    return current, logs, focus, info, "no_qualifying_refit"


def select(study: shapes.Study, proof: dict, folder: Path, key: str) -> dict:
    """Run an independent refit without reading any selected expansions."""
    try:
        job = search.Search(study, folder, key, study.grid())
        base = job.save("starting-model", None, lambda: search.origin(study, job.grid))
    except ArithmeticError as exc:
        return {
            "eligible": False,
            "rule": None,
            "graph": None,
            "status": "unchanged",
            "reason": str(exc),
            "slots": [],
            "report": None,
            "details": {},
        }
    refs, logs, profiles = _rounds(job, base)
    final, focused, focus, screen, reason = _focused(job, refs)
    logs.extend(focused)
    report = final["review"]["report"]
    m = final["model"]
    if (
        m["terms"]
        or final.get("route") is not None
        or len(m["point"]) != len(base["model"]["point"])
    ):
        raise ValueError("Structure changed in coefficient-only control")
    if any(
        review.lost(r["review"]["report"], report)
        or shapes.lost(r["review"]["report"], report)
        for r in refs
    ):
        raise ValueError("Committed success lost")
    if final is not refs[-1] and policy.guard(final["review"], refs, focus=focus):
        raise ValueError("Failed response check")
    view = {"status": "assessed", "grid": job.grid, "stages": {"final": final}}
    rule = predict.rule(view, "final")
    checked = audit._check(
        study, proof, [inputs(r) for r in study.rows], final, rule, job.grid
    )
    details = {
        "grid": job.grid,
        "ranking": profiles,
        "response_refit": screen,
        "metrics": checked["metrics"],
        "anchors": [r["id"] for r in refs],
        "cost": list(policy.cost(final)),
    }
    return {
        "eligible": True,
        "rule": rule,
        "graph": checked["graph"],
        "report": report,
        "slots": logs,
        "status": "refitted" if final is not base else "retained",
        "reason": reason,
        "details": details,
    }
