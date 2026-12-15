"""Prepare two matched, equation-free public prompts for grouped incidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from autoformalism.llm.staged_topology import atomic_json
from autoformalism.research.grouped_incidence import Bands
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as api

GOAL = (
    "Construct a mechanistic dynamical model explaining the age-dependent "
    "incidence of cancer."
)
HINT = (
    "Consider the accumulation of molecular damage, the emergence of cancer "
    "precursors, and age-dependent changes in the tissue environment."
)
PATTERN = (
    "Explain both the rapid increase in incidence during adulthood and its "
    "slowdown at advanced ages."
)
SYSTEM = """Interpret the scientific task, then independently invent one compact,
interpretable, explicit first-order ODE. The observations are grouped population
rates, not the histories of individual people. Only the training rows are available.
Distinguish scientific assumptions from measurements. Give one falsifiable prediction.

The independent variable t is age in CENTURIES, starting at birth. A 5-year
interval has width 0.05. Use one to three nonnegative hidden states named x,
then y, then z in array order. Explain what each state represents. Write only
the right side of each derivative with respect to t. Set each initial value at
t=0 to a numeric constant or a coefficient. The output field is an instantaneous
nonnegative rate shape that must depend on the hidden dynamics. The runtime
integrates it over each age band and fits one positive output multiplier.
Do not include that multiplier. The fitted rate is per 100000 person-years.

Use up to four additional fitted coefficients named a, b, c, d. All are
positive in [0.001, 50]. Use only those you need. Explain their roles.
Prefer a simple model with few coefficients. Use t, the declared states and
coefficients, numbers, parentheses, + - * /, ** with small integer exponents,
and exp, log, sqrt, tanh, sigmoid only. Use explicit * for multiplication.
All expressions must be finite from birth. No assignment signs, state calls,
other symbols, indexed data, derivatives on right sides, or code."""
PLAN = {
    "clock": "age in centuries",
    "arms": {"p": "public", "e": "fewer cues"},
    "seeds": list(range(100, 112)),
    "fit": [25, 64],
    "select": [65, 74],
    "evaluate": [75, 84],
    "criterion": "minimum selection Poisson deviance within arm, then label",
    "refit": "refit chosen structure through age 74, then evaluate",
    "starts": 8,
    "max_nfev": 300,
    "bounds": [0.001, 50.0],
    "budget": "same budget per executable proposal in each fit",
    "corrections": "mechanical notation only, no replacement hypotheses",
}


def schema() -> dict:
    """Restrict the response structure without prescribing a specific topology."""
    text = {"type": "string"}

    def record(**fields):
        return {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }

    return record(
        interpretation=text,
        hypothesis=text,
        states={
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": record(
                name={"type": "string", "enum": ["x", "y", "z"]},
                meaning=text,
                initial=text,
                rhs=text,
            ),
        },
        output=text,
        coefficients=text,
        prediction=text,
    )


def counts(path: Path) -> Bands:
    """Read the supplied CI5 pooled counts. Ignore precomputed rates and 85+."""
    table = pd.read_csv(path, sep="\t", usecols=["age", "cases", "py"])
    table = table[table.age.between(6, 17)].sort_values("age")
    if table.age.tolist() != list(range(6, 18)):
        raise ValueError("Need exactly twelve closed five-year groups from 25 to 84")
    return Bands(table.cases.to_numpy(), table.py.to_numpy())


def packets(training: Bands) -> dict:
    """Build all messages from the eight younger groups alone."""
    if training.start != 5 or training.cases.size != 8:
        raise ValueError("Unexpected training ages")
    labels = np.arange(25, 65, 5)
    lines = [
        f"{lo}-{lo + 4} {int(cases)} {py:.0f} {rate:.4f}"
        for lo, cases, py, rate in zip(
            labels, training.cases, training.exposure, training.observed, strict=True
        )
    ]
    table = "\n".join(lines)
    result = {}
    for arm in PLAN["arms"]:
        intro = " ".join([GOAL, HINT, PATTERN] if arm == "p" else [GOAL, PATTERN])
        message = (
            intro + "\n\nPooled European cancer registry data, both sexes, 2008-2017."
            "\nAll cancers excluding C44. Ages are in years."
            "\nAge_group Cases Person_years Rate_per_100000_person_years\n" + table
        )
        for seed in PLAN["seeds"]:
            result[f"{arm}{seed - 100:02}"] = {
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": message},
                ],
                "schema": schema(),
            }
    return result


def prepare(table: Path, root: Path) -> dict:
    """Bind the full data digest locally. Only the training packet is staged."""
    d = counts(table)
    spec = PLAN | {"data": content_hash([d.cases.tolist(), d.exposure.tolist()])}
    plan = root / "design.json"
    if plan.exists() and json.loads(plan.read_text()) != spec:
        raise ValueError("Changed plan or source data")
    staged = api.prepare(
        root, packets(d.subset(0, 8)), keep_order=True, sampling=api.worker.SAMPLING
    )
    if not plan.exists():
        atomic_json(plan, spec)
    return {"requests": len(staged["requests"]), "sha256": staged["sha256"]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("table", type=Path)
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    print(json.dumps(prepare(args.table, args.root)))
