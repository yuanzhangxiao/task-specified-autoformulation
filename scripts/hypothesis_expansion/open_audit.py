"""Check independently generated equations against the frozen nonlinear claims."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import balance, balance_models, catalog, certificate, open_requests, rational
from . import open_math as om


def code() -> list[str]:
    return [
        ids.sha(Path(x))
        for x in (
            __file__,
            om.__file__,
            open_requests.__file__,
            balance.__file__,
            balance_models.__file__,
            catalog.__file__,
            certificate.__file__,
            rational.__file__,
        )
    ]


def alternative(p: om.Formula, h: om.Formula, claim: dict) -> dict:
    """Do not conflate an unsupported decomposition with a false prediction."""
    if failure := om.contradiction(p, h):
        return {"status": "contradiction", "reason": failure}
    want = claim["doubling"]
    extra = {}
    if powers := om.small_step(p, h):
        a, b, c = powers
        extra["powers"] = list(powers)
        if a * b > c or (want == certificate.TWICE and a * b != c):
            return extra | {
                "status": "contradiction",
                "reason": "incompatible_small_step",
            }
    effective = om.effective(p, h)
    if effective and effective.powers()[1] > 1:
        word = balance.certify_doubling(effective)
        if word:
            if word != want:
                return extra | {
                    "status": "contradiction",
                    "reason": "wrong_doubling",
                    "actual": word,
                }
            return extra | {"status": "different_rate_verified", "actual": word}
    witness = om.counterexample(p, h, exact=want == certificate.TWICE)
    if witness:
        return extra | {
            "status": "contradiction",
            "reason": witness["reason"],
            "example": witness,
        }
    return extra | {"status": "unresolved"}


def check(claim: dict, answer: dict) -> dict:
    """Test literal proposals only. Separate evidence from graph admission."""
    if certificate.restriction(claim) != "small_step":
        raise ValueError("Outside the registered response cohort")
    if answer["status"] != "proposed":
        return {"status": answer["status"]}
    row = answer["row"]
    try:
        p = om.parse(row["rate"], rate=True)
        h = om.parse(row["output"], rate=False)
    except om.NotProved as e:
        return {"status": "domain_unresolved", "reason": str(e)}
    except ValueError as e:
        return {"status": "outside_grammar", "reason": str(e)}
    gain = p.top.diff(om.G) * p.bottom != p.top * p.bottom.diff(om.G)
    base = {"gain_used": gain, "family": False}
    try:
        family = om.separate(p, h)
    except ValueError as e:
        base["restriction"] = str(e)
        family = None
    try:
        if family is None:
            return base | alternative(p, h, claim)
        base["family"] = True
        result = balance.assess(claim, family)
        if result["status"] == "certified":
            return (
                base
                | result
                | {
                    "id": "balance_" + balance_models.formula_key(family)[:20],
                    "control_shape": family.shape()
                    == balance.parse(balance.witness(claim)).shape(),
                }
            )
        if result["status"] == "unresolved":
            return base | result | alternative(p, h, claim)
        return base | result | {"status": "contradiction", "reason": result["status"]}
    except ValueError as e:
        return base | {"status": "unresolved", "reason": str(e)}


def inspect(db: dict, records: list, raw: dict) -> dict:
    expected = [
        i
        for i, s in enumerate(db["slots"])
        if certificate.restriction(s["claim"]) == "small_step"
    ]
    if [i["slot"] for i in records] != expected or {
        i["request"] for i in records
    } != raw.keys():
        raise ValueError("Response or slot count has changed")
    roles = {k: set() for k in db["roles"]}
    rows = []
    for r in records:
        item = db["slots"][r["slot"]]
        verdict = check(item["claim"], raw[r["request"]])
        if key := verdict.get("id"):
            roles[item["role"]].add(key)
        rows.append(r | {"result": verdict})
    return {
        "offers": rows,
        "roles": {k: sorted(v) for k, v in roles.items()},
        "counts": dict(Counter(i["result"]["status"] for i in rows)),
    }


def run(root: Path, prev: Path, answer: str):
    data = ids.read(root / "open.json", answer)
    setup = ids.read(root / "open_plan.json", data["plan"])
    earlier = ids.read(root / "balance_plan.json", setup["comparison"])
    if (
        open_requests.run(root, prev, setup["comparison"], "audit", data["plan"])
        != answer
    ):
        raise ValueError("Incorrect answer digest")
    db = catalog.read(root / "deterministic", earlier["input"])
    findings = inspect(db, setup["records"], data["answers"])
    with _lock(root):
        return ids.write(
            root / "open_audit.json", findings | {"code": code(), "answers": answer}
        )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("previous", type=Path)
    cli.add_argument("answer")
    args = cli.parse_args()
    print(run(args.root, args.previous, args.answer))
