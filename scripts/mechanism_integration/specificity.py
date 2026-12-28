"""Matched broad edit search from the same already selected training parents."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks
from scripts.model_discovery import inputs, pipeline, protect
from scripts.verification_feedback import priority, revise, solver

from . import broad, extend, pools, prepare, registry

PLAN = ids.PROJECT / "docs/PHASE_C_REVISION_SPECIFICITY.md"


def runtime() -> dict:
    return {
        "sources": registry.runtime(),
        "implementation": ids.sha(Path(__file__)),
        "library": ids.sha(Path(broad.__file__)),
        "design": ids.sha(PLAN),
        "charge": extend.CHARGE,
    }


def baseline(base: Path, last: str, parent: str) -> tuple[dict, dict]:
    """Follow the sealed reference chain without changing or rerunning the study."""
    rows = {}
    for i in reversed(range(priority.WAVES)):
        wave = ids.read(base / f"round-{i}.json", last)
        plan = ids.read(base / f"round-{i}-plan.json", wave["plan"])
        scheduled = {k: v["option"] for k, v in wave["records"].items()}
        if scheduled != plan["slots"] or rows.keys() & scheduled.keys():
            raise ValueError("Different or duplicate numerical request")
        rows.update(wave["records"])
        last = plan["previous"]
    payload = ids.read(base / "menu.json", last)
    if payload["plan"] != parent or len(rows) != extend.CHARGE:
        raise ValueError("Changed parent or allocation")
    return payload["menu"], rows


def compare(menus: tuple[dict, dict], fits: tuple[dict, dict]) -> dict:
    """Count structural overlap and identical numerical recipes separately."""
    left, right = menus
    if left["basis"] != right["basis"] or right["claims"]:
        raise ValueError("Unmatched comparison")
    audit = {}
    keys, recipes = [], []
    same = {}
    for name, table, records in zip(("specific", "broad"), menus, fits, strict=True):
        selected = Counter()
        inputs_used = Counter()
        starts = Counter()
        for row in records.values():
            opt = row["option"]
            if opt["key"] not in table["options"] and opt["key"] != table["basis"]:
                raise ValueError("Invitation missing from its menu")
            if opt["parent"] != "root":
                raise ValueError("Matched searches cannot use new parents")
            tag = ids.content_hash(solver.recipe(opt))
            outcome = ids.content_hash(
                [row[k] for k in ("result", "assessment", "diagnostic")]
            )
            if same.setdefault(tag, outcome) != outcome:
                raise ValueError("Inconsistent outcomes for the same start")
            inputs_used[tag] += 1
            starts[(opt["key"], opt["start"])] += 1
            selected[opt["key"]] += 1
        if len(records) != extend.CHARGE or any(
            2 * starts[(key, j)] != count
            for key, count in selected.items()
            for j in (0, 1)
        ):
            raise ValueError("Different number or pairing of starts")
        keys.append(selected)
        recipes.append(inputs_used)
        audit[name] = {
            "options": len(table["options"]),
            "distinct": len(selected),
            "calls": sum(r["diagnostic"]["calls"] for r in records.values()),
            "failed": sum(r["assessment"] is None for r in records.values()),
            "families": dict(Counter(r["option"]["family"] for r in records.values())),
        }
    return {
        "menus": audit,
        "specific_claims": len(left["claims"]),
        "broad_generators": len(right["generation"]),
        "specific_options_outside": len(
            left["options"].keys() - right["options"].keys()
        ),
        "specific_invitations_outside": sorted(
            keys[0].keys() - right["options"].keys() - {right["basis"]}
        ),
        "shared_keys": len(keys[0].keys() & keys[1].keys()),
        "shared_recipes": sum((recipes[0] & recipes[1]).values()),
    }


def control(
    problem: inputs.Problem,
    initial: dict,
    basis: str,
    dest: Path,
    plan: str,
    verify: bool,
) -> tuple:
    """Seal both waves from the parent before fitting or applying the verifier."""
    name = initial["selection"]
    trial = initial["fits"][name]
    offers = broad.generate(
        problem.data, trial["option"]["model"], trial["result"]["theta"], reverse=verify
    )
    stamp = revise.record(
        dest, "offers", {"plan": plan, "basis": basis, **offers}, verify
    )
    history = {
        k: solver.run(
            problem.data,
            problem.context,
            stamp,
            dest / "cache",
            v,
            initial["rows"][name],
            {},
            verify,
        )
        for k, v in sorted(offers["slots"].items(), reverse=verify)
    }
    end = revise.record(dest, "fits", {"offers": stamp, "rows": history}, verify)
    return history, offers["catalog"], end


def work(
    root: Path, mode: str, key: str, original: dict, plan: str, verify: bool
) -> str:
    """Only triggered, signed graph parents enter this controlled experiment."""
    problem = inputs.load(*prepare.paths(root / "entry", key, mode))
    if original["inputs"] != problem.identity or not original["primary"]:
        raise ValueError("Different initial data or no model")
    source = pools.location(root / "training", mode, key)
    prior = original["strategies"]["initial"]
    other = original["strategies"][pipeline.MAIN]
    basis = prior["last"]
    record = ids.read(source / "assessment.json", basis)
    initial = record["initial"]
    triggered = revise.disposition(initial) == "construct"
    if (
        record["plan"] != original["plan"]
        or record["pool"] != original["pool"]
        or initial["selection"] != prior["forecast"]
        or prior["charged"] != 0
        or prior["selected"]
        != revise.decision(initial, initial["refined"], {})["selected"]
        or triggered != (other["action"] == "construct")
        or other["method"] != "static"
        or other["charged"] != extend.CHARGE * triggered
    ):
        raise ValueError("Expected identical parent and trigger")
    dest = pools.location(root / "specificity", mode, key)
    with _lock(dest):
        last = basis
        history = {}
        selected = initial["refined"]
        overlap = guard = None
        if triggered:
            history, menu, last = control(problem, initial, basis, dest, plan, verify)
            selected, guard = protect.choose(initial, history)
            saved_menu, reference = baseline(
                source / pipeline.MAIN, other["last"], basis
            )
            overlap = compare((saved_menu, menu), (reference, history))
        decision = locks.plain(revise.decision(initial, selected, history))
        if (
            decision["charged"] != other["charged"]
            or not decision["changes"]["protected"]
            or (not triggered and any(other[k] != v for k, v in decision.items()))
        ):
            raise ValueError("Unequal charge or changed incumbent")
        return revise.record(
            dest,
            "result",
            {
                "mode": mode,
                "packet": key,
                "original": original[ids.DIGEST],
                "basis": basis,
                "plan": plan,
                "last": last,
                "triggered": triggered,
                "guard": guard,
                "decision": decision,
                "comparison": overlap,
            },
            verify,
        )


def run(root: Path, pin: str, *, verify=False) -> str:
    """Use only the sealed training panel. Resume with the same implementation."""
    base = root / "specificity"
    if (
        base.is_symlink()
        or (base.exists() and any(p.is_symlink() for p in base.rglob("*")))
        or (verify and not (base / "lock.json").is_file())
    ):
        raise ValueError("Linked or missing study")
    codes = runtime()
    _, items = registry.models(root, pin)
    with _lock(base):
        plan = locks.pin(base, {"training": pin}, codes)
        cases = {m: {} for m in prepare.CONDITIONS}
        for k in sorted(items, reverse=verify):
            key, _, task = items[k]
            for m in sorted(task, reverse=verify):
                tag = work(root, m, key, task[m], plan, verify)
                print(m, key, tag, flush=True)
                cases[m][key] = tag
        if codes != runtime():
            raise ValueError("Search changed during the study")
        return revise.record(
            base, "lock", {"selection": pin, "plan": plan, "cases": cases}, verify
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--verify", action="store_true")
    print(run(**vars(p.parse_args())))
