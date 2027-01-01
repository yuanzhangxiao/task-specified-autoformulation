"""A common numerical work ledger with explicit charges and independent choices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from scripts.discovery_llm import protocol as p
from scripts.feedback_paths import graph
from scripts.flow_verifier import public
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.model_discovery import fit
from scripts.process_evidence import loss
from scripts.verification_feedback import solver

from . import catalogue
from .intervals import Intervals


@dataclass(frozen=True)
class Original:
    """Checked cache only for a verified exact replay of the initial problem."""

    folder: Path
    pool: dict
    archive: dict
    library: dict


def bind(s, a, menu):
    root = s.base / "frozen/initial"
    pool = a.before.pool
    catalogue.match(menu, root, pool)
    return Original(root, pool, a.base, a.library)


def _prior(original, slots):
    prior = {}
    if not original:
        return prior
    pool = original.pool
    if slots.keys() != pool["costs"].keys():
        raise ValueError("Changed archived numerical menu")
    for name, v in slots.items():
        recipe = solver.recipe(v)
        tag = ids.content_hash([pool["nominations"], recipe])
        old = pool["costs"][name]
        if old["stamp"] != tag:
            raise ValueError("Changed initial recipe")
        stamp = p.digest(recipe)
        if stamp in prior and prior[stamp] != old:
            raise ValueError("Inconsistent earlier duplicate")
        prior[stamp] = old
    return prior


def _reuse(root, record, recipe):
    stamp = record["stamp"]
    raw = ids.read(root / "receipts" / (stamp + ".json"), record["receipt"])
    solver.check(raw, recipe, stamp)
    if (
        raw["diagnostic"]["calls"] != record["calls"]
        or raw["result"]["issues"] != record["issues"]
        or raw["result"].get("loss") != record["loss"]
    ):
        raise ValueError("Changed cost or result")
    return raw


def _endpoint(row, origin):
    result = row["result"]
    return {
        "stamp": row["plan"],
        "receipt": row[ids.DIGEST],
        "from_archive": origin,
        "issues": result["issues"],
        "calls": row["diagnostic"]["calls"],
        "loss": result.get("loss"),
        "assessment": row["assessment"] and row["assessment"]["grade"],
    }


def fit_all(problem, home, registration, menu, arms, original=None, *, verify):
    """Seal all slates first. Never share an estimate between distinct recipes."""
    tag = p.save(home / "menu.json", menu, verify=verify)
    ev = Intervals(problem.data)
    prior = _prior(original, menu["original"]["slots"])
    # Check every realized variant, including alternate parameter starts.
    active = {}
    config = {}
    for arm in arms:
        slots = menu["arms"][arm]
        start = p.save(
            home / arm / "starts.json",
            {"plan": registration, "menu": tag, "slots": slots},
            verify=verify,
        )
        config[arm] = start
        if len(slots) > 40:
            raise ValueError("Unexpected nonlinear budget")
        for slot, x in slots.items():
            m = graph.restore(problem.data.brief, x["model"])
            if (
                arm != "unchanged"
                and catalogue.test_offer(problem, ev, m) != "eligible"
            ):
                raise ValueError("Rejected before numerical fitting")
            recipe = solver.recipe(x)
            if (
                set(recipe) != {"model", "start"}
                or type(recipe["start"]) is not int
                or recipe["start"] not in (0, 1)
            ):
                raise ValueError("Improper initial information")
            key = p.digest(recipe)
            if key not in active:
                active[key] = [recipe, []]
            active[key][1].append((arm, slot))
    costs = {k: {} for k in arms}
    accepted = {k: {} for k in arms}
    book = {}
    for key in sorted(active, reverse=verify):
        recipe, offers = active[key]
        if original and key in prior:
            row = _reuse(original.folder, prior[key], recipe)
            origin = True
        else:
            stamp = ids.content_hash([registration, problem.identity, recipe])
            row = fit.receipt(problem, home / "numerical", stamp, recipe, verify)
            solver.check(row, recipe, stamp)
            origin = False
        memo = _endpoint(row, origin)
        book[key] = memo | {"charges": sorted([list(v) for v in offers])}
        for arm, slot in offers:
            costs[arm][slot] = memo
            if not memo["issues"]:
                accepted[arm][slot] = public.fitted(row)
    pools = {}
    for arm in arms:
        if costs[arm].keys() != menu["arms"][arm].keys():
            raise ValueError("Missing initial outcomes")
        if original and arm == "unchanged" and accepted[arm] != original.pool["trials"]:
            raise ValueError("Original initial pool not reproduced")
        pool = {
            "plan": registration,
            "nominations": config[arm],
            "budget_per_start": loss.LIMIT,
            "charged": len(costs[arm]),
            "computed": len({r["stamp"] for r in costs[arm].values()}),
            "costs": costs[arm],
            "eligible": len(accepted[arm]),
            "trials": accepted[arm],
        }
        path = home / arm / "pool.json"
        verified = p.save(path, locks.plain(pool), verify=verify)
        pools[arm] = ids.read(path, verified)
    summary = {
        "plan": registration,
        "menu": tag,
        "recipes": book,
        "pools": {arm: v[ids.DIGEST] for arm, v in pools.items()},
    }
    pin = p.save(home / "receipts.json", locks.plain(summary), verify=verify)
    return pin, pools
