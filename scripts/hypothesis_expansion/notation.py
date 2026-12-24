"""Sensitivity to using the equation's own argument in a single-argument map.

This is an exploratory replay, independent of the registered strict counts.
No outcomes, repairs to predictions, additional calls or re-ranking.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import balance_models, catalog, competition, loss_requests

ARGUMENT = {"drive": "x", "speed": "x", "direct": "x", "loss": "z", "readout": "z"}


def replace_bound_argument(expr: str, field: str) -> str:
    """Only substitute the unique symbol that occurs in the declared formula."""
    symbol = ARGUMENT[field]
    if not expr.isascii() or set(re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*", expr)) != {
        symbol
    }:
        return expr
    return re.sub(r"\b" + symbol + r"\b", "v", expr)


def rewrite(answer: dict) -> dict:
    if answer["status"] != "proposed":
        return answer
    return answer | {
        "row": {
            k: replace_bound_argument(v, k) if k in ARGUMENT else v
            for k, v in answer["row"].items()
        }
    }


def inspect(plan: dict, raw: dict, nonlinear: bool) -> list:
    """Test the same claims with the same parser, preserving the exact originals."""
    changed = []
    if nonlinear:
        arms = loss_requests.ARMS

        def check(claim, answer):
            return balance_models.check(claim, answer, {})
    else:
        arms = competition.MODES
        check = catalog.nomination
    for i, slot in enumerate(plan["slots"]):
        for arm in arms:
            req = slot["calls"].get(arm)
            if req is None:
                continue
            item = raw[req]
            other = rewrite(item)
            if other != item:
                before, after = (check(slot["claim"], z) for z in (item, other))
                if before["status"] == "certified":
                    raise ValueError("Refuse to edit an accepted law")
                changed.append(
                    {
                        "i": i,
                        "arm": arm,
                        "request": req,
                        "before": before,
                        "after": after,
                    }
                )
    return changed


def run(root: Path, receipt: str, secondary: str):
    initial = ids.read(root / "family.json", receipt)
    first = ids.read(root / "family_plan.json", initial["plan"])
    extra = ids.read(root / "balance.json", secondary)
    plan = ids.read(root / "balance_plan.json", extra["plan"])
    baseline = catalog.read(root / "deterministic", plan["input"])
    if baseline["plan"] != initial["plan"]:
        raise ValueError("Mismatched experiments")
    cohort = {
        "slots": [
            v | {"claim": first["slots"][v["slot"]]["claim"]} for v in plan["records"]
        ]
    }
    with _lock(root):
        return ids.write(
            root / "notation.json",
            {
                "first": receipt,
                "second": secondary,
                "implementation": [
                    ids.sha(Path(x))
                    for x in (__file__, catalog.__file__, balance_models.__file__)
                ],
                "primary": inspect(first, initial["answers"], False),
                "nonlinear": inspect(cohort, extra["answers"], True),
            },
        )[ids.DIGEST]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("first")
    cli.add_argument("second")
    a = cli.parse_args()
    print(run(a.root, a.first, a.second))
