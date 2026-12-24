"""Reconcile actual equation proposals, analytic coverage and graph assignments."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.latent_predictions import signatures

from . import certificate as cert
from . import competition, families, rational

BASE = "original"
AUTO = "control"
BOTH = "qwen"
ALL = "combined"


def nomination(claim: dict, row: dict) -> dict:
    """One tested formula, retaining failures and counterexamples."""
    if row["status"] != "proposed":
        return {"status": row["status"]}
    try:
        family = cert.compile_family(row["row"])
    except ValueError as e:
        return {"status": "outside_grammar", "reason": str(e)}
    result = cert.assess(claim, family)
    if result["status"] == "certified":
        if cert.restriction(claim) or signatures.compatible(claim):
            raise ArithmeticError("Inconsistent expansion target")
        result["id"] = "law_" + content_hash(family.key())[:20]
    return result


def analyze(plan: dict, raw: dict | None) -> dict:
    """Apply a single decision procedure across roles, aliases and graphs."""
    modes = competition.MODES if raw is not None else ()
    by_role = {
        role: {key: set() for key in (AUTO, *modes)}
        for role in set(plan["mapping"].values())
    }
    if raw is not None and set(raw) != {
        k for s in plan["slots"] for k in s["calls"].values()
    }:
        raise ValueError("Responses differ from registered calls")
    slots = []
    library = cert.original()
    for slot in plan["slots"]:
        claim = slot["claim"]
        if slot["old"] != signatures.compatible(claim) or bool(slot["old"]) == bool(
            slot["calls"]
        ):
            raise ValueError("Changed nomination eligibility")
        record = slot | {"restriction": cert.restriction(claim), "offers": {}}
        if not slot["old"]:
            control = cert.control(claim)
            calls = {
                AUTO: {"status": "proposed", "row": control}
                if control
                else {"status": "outside_class"}
            }
            if raw is not None:
                calls.update({mode: raw[slot["calls"][mode]] for mode in modes})
            for arm, row in calls.items():
                verdict = nomination(claim, row)
                record["offers"][arm] = verdict
                if key := verdict.get("id"):
                    fields = {f: row["row"][f] for f in ("stages", *families.FIELDS)}
                    stored = library.setdefault(key, fields)
                    if cert.compile_family(fields) != cert.compile_family(stored):
                        raise ArithmeticError("Equation key collision")
                    by_role[slot["role"]][arm].add(key)
        slots.append(record)
    for results in by_role.values():
        if modes:
            results[BOTH] = set().union(*(results[m] for m in modes))
            results[ALL] = results[BOTH] | results[AUTO]
        results[BASE] = set()
    available = {
        r: {k: sorted(ids_) for k, ids_ in v.items()} for r, v in by_role.items()
    }
    return {
        "library": library,
        "slots": slots,
        "mapping": plan["mapping"],
        "roles": available,
    }


def choices(catalogue: dict, arm: str, role: str | None = None) -> list[str]:
    """An expanded vocabulary contains the old models. Limit fits to offered roles."""
    keys = set(signatures.OPERATORS)
    for k, data in catalogue["roles"].items():
        if role is None or k == role:
            keys.update(data[arm])
    if role is not None and role not in catalogue["roles"]:
        raise ValueError("Wrong role")
    return sorted(keys)


def config():
    return [
        ids.sha(Path(p))
        for p in (__file__, cert.__file__, rational.__file__, families.PROTOCOL)
    ]


def build(root: Path, prev: Path, plan_pin: str, answer_pin: str | None) -> str:
    name = "synthesis" if answer_pin else "deterministic"
    plan = ids.read(root / "family_plan.json", plan_pin)
    seal = families.run(
        root, prev, plan["original"], "audit" if answer_pin else "build", plan_pin
    )
    if seal != (answer_pin or plan_pin):
        raise ValueError("Different registered proposals")
    answers = (
        ids.read(root / "family.json", answer_pin)["answers"] if answer_pin else None
    )
    output = analyze(plan, answers)
    where = root / name
    with _lock(where):
        pin = ids.write(
            where / "catalogue.json",
            output | {"plan": plan_pin, "answers": answer_pin, "source": config()},
        )[ids.DIGEST]
    print(len(output["library"]) - len(signatures.OPERATORS), "distinct additions")
    return pin


def read(root: Path, pin: str):
    item = ids.read(root / "catalogue.json", pin)
    if item["source"] != config():
        raise ValueError("Changed formula rules")
    return item


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("plan")
    cli.add_argument("--answers")
    args = cli.parse_args()
    print(build(args.root, args.previous, args.plan, args.answers))
