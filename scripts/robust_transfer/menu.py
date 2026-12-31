"""Three fixed opportunities each for polishing, opening a link and reducing."""

from __future__ import annotations

from dataclasses import asdict

from scripts.function_revision import policy
from scripts.graph_release import locks
from scripts.protected_functions import diagnosis

from . import models, solver, surgery

ARMS = ("polish", "direct", "compact")


def commitments(report: dict | None, library: dict) -> list[dict]:
    """Use only accepted decisions on the shared path to the routed winner."""
    if report is None:
        return [] if library["selected"] is None else [library["selected"]]
    origin = report["original"]
    anchor = policy._at(report, report["anchor"]) if "anchor" in report else origin
    interim = policy._at(report, report["incumbent"])
    return policy._unique(origin, anchor, interim, library["selected"])


def supported(problem, point) -> bool:
    return bool(
        point
        and problem.context.program.covered
        and point["review"]["grade"] == "supported"
    )


def _summary(search, parent, slots):
    chosen = solver.choose(parent, slots)
    if supported(search.problem, parent) and not supported(search.problem, chosen):
        raise ArithmeticError("Lost protected reading")
    t = search.problem.data
    return {
        "slot": chosen["slot"] if chosen is not parent else None,
        "attempts": [r["slot"] for r in slots],
        "changed": chosen is not parent,
        "size": solver.size(chosen),
        "floor": models.floor(t, chosen["model"]),
        "loss": chosen["result"]["loss"],
        "supported": supported(search.problem, chosen),
        "calls": sum(r["work"]["calls"] for r in slots),
        "audits": sum(r["work"]["audits"] for r in slots),
    }


def calculate(
    search: solver.Search,
    parent: dict | None,
    prior: list[dict],
    *,
    compact_only: bool = False,
) -> dict:
    """Run a shared ledger. The compact arm can inspect only the first direct fit."""
    t = search.problem.data
    if parent is None or "model" not in parent:
        return {"status": "readout" if parent else "absent", "arms": {}, "slots": {}}
    if parent["result"]["issues"]:
        raise ValueError("Unqualified baseline")
    base = surgery.Seed.parent(parent)
    before = diagnosis.audit(t, base.model, parent["result"]["loss"])
    if before["status"] != "checked":
        raise ValueError("Unsupported exact-history experiment")
    pre = models.floor(t, base.model)
    if any(pre[y] != obs["bound"] for y, obs in before["by_target"].items()):
        raise ValueError("Inconsistent structural screen")
    add, cap = surgery.direct(search.problem, base, before)
    shared = add is base
    polish = []
    if not compact_only:
        first, stage = search.trial("base-0", base, parent, prior)
        polish.append(first)
    if shared and not compact_only:
        candidate, second = first, stage
    else:
        candidate, second = search.trial(
            "base-0" if shared else "link-0", add, parent, prior
        )
    # Rank before *any* of the two later control starts are evaluated.
    smaller, cuts = surgery.smaller(search.problem, second, candidate["initializer"])
    short = [candidate]
    direct = [candidate]
    for i in range(2):
        if not compact_only:
            original = surgery.blend(t, stage, i)
            control = search.trial(f"base-{i + 1}", original, parent, prior)[0]
            polish.append(control)
        if not compact_only or i >= len(smaller):
            if shared and not compact_only:
                full = control
            else:
                prefix = "base" if shared else "link"
                full = search.trial(
                    f"{prefix}-{i + 1}", surgery.blend(t, second, i), parent, prior
                )[0]
            direct.append(full)
        short.append(
            search.trial(f"cut-{i + 1}", smaller[i], parent, prior)[0]
            if i < len(smaller)
            else full
        )
    included = (
        {"compact": short}
        if compact_only
        else dict(zip(ARMS, (polish, direct, short), strict=True))
    )
    slots = {v["slot"]: v for row in included.values() for v in row}
    by_arm = {k: _summary(search, parent, row) for k, row in included.items()}
    physical = {v["receipt"]: v["work"] for v in slots.values()}
    return locks.plain(
        {
            "status": "eligible",
            "size": solver.size(parent),
            "before": before,
            "proposal": asdict(add) if not shared else None,
            "cap": cap,
            "cuts": cuts,
            "arms": by_arm,
            "slots": slots,
            "physical": {
                "starts": len(physical),
                "calls": sum(w["calls"] for w in physical.values()),
                "audits": sum(w["audits"] for w in physical.values()),
                "screen_rollouts": sum(s["rollout"] for s in (*cap, *cuts)),
                "ablation_rollouts": sum(len(v["ablation"]) for v in slots.values()),
            },
        }
    )


def choice(panel: dict, parent: dict | None, arm: str) -> dict | None:
    """Restore a registered decision without transfer across methods."""
    if arm not in ARMS:
        raise ValueError("Unknown graph treatment")
    if not panel["arms"]:
        return parent
    row = panel["arms"][arm]
    if row["slot"] is None:
        return parent
    if row["slot"] not in row["attempts"]:
        raise ValueError("Unallocated replacement")
    selected = panel["slots"][row["slot"]]
    if not selected["admissible"]:
        raise ValueError("Unqualified replacement")
    return selected
