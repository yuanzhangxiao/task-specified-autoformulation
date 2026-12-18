"""Supplementary adult registry construction with the public Autoformalism engine."""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path

from jsonschema import Draft202012Validator, ValidationError

from scripts import public_age_proposals as public
from scripts import refit_incidence_profiles as refit
from scripts.deg_blood import save, sha
from scripts.deg_downturn import COUNTS
from scripts.deg_proposals import CUE, ROOT, api

ARMS = "ABC"
WINDOW = refit.Window(5, 2)


def request(arm: str, table: Path) -> dict:
    """Provide the biology and grammar without suggesting equations."""
    if arm not in tuple(ARMS):
        raise ValueError("Unknown experiment")
    data = WINDOW.data(refit.read_table(table))
    base = (
        "Construct a small dynamical model for human adult cancer incidence. "
        "Represent mutation, competition for limited tissue resources between normal "
        "and mutant cells, and malignant progression. Give normal and mutant cells "
        "separate dynamic variables. Explain the adult rise and slowdown."
    )
    if arm in "BC":
        base += CUE
    if arm == "C":
        base += (
            " Explain the decline in recorded incidence at advanced ages as well. "
            "Consider population dynamics, progression, tissue deterioration or "
            "observation. Avoid an imposed age cutoff."
        )
    rows = [f"{5 * i}-{5 * i + 4}" for i in range(5, 17)] + ["85+"]
    text = "\n".join(
        f"{age} {n:.0f} {py:.0f} {rate:.4f}"
        for age, n, py, rate in zip(
            rows, data.cases, data.exposure, data.observed, strict=True
        )
    )
    return {
        "provider": "Codex fresh context",
        "system": public.SYSTEM,
        "task": base + " Assume uniform exposure within age groups and from 85 to "
        "just before 95 for the last group. European registry totals, all sites "
        "except C44, 2008-2017.\nAge Cases PersonYears Rate\n" + text,
        "schema": public.schema(),
    }


def fit(reply: dict, table: Path) -> dict:
    """Parse expressions with the existing restricted grammar. No automatic repairs."""
    Draft202012Validator(public.schema()).validate(reply)
    spec = refit.ode.specification(reply)
    data = WINDOW.data(refit.read_table(table))
    result = refit.generated(data, WINDOW, {"spec": spec, "term": "none"}, [])
    y = result["predicted"]
    return {
        "spec": spec,
        "result": result,
        "peak_and_decline": all(a < b for a, b in pairwise(y[:-1])) and y[-1] < y[-2],
    }


def run(root: Path, table: Path, score: bool) -> None:
    """Reserve one proposal per arm and cache a checked fit per reply."""
    for arm in ARMS:
        save(root / f"{arm}.json", request(arm, table))
        if not score:
            continue
        reply = root / f"{arm}-response.json"
        save(
            root / f"{arm}-receipt.json",
            {
                "request": sha(root / f"{arm}.json"),
                "response": sha(reply),
                "data": sha(table),
                "script": sha(Path(__file__)),
                "engine": sha(Path(refit.ode.__file__)),
                "fit": sha(Path(refit.__file__)),
            },
        )
        path = root / f"{arm}-fit.json"
        if not path.exists():
            try:
                if reply.stat().st_size > 16384:
                    raise ValueError("Oversized candidate")
                data = json.loads(reply.read_bytes(), object_pairs_hook=api._unique)
                record = fit(data, table)
            except (*refit.trial.FAILURES, ValidationError) as error:
                record = {"failure": type(error).__name__}
            save(path, record)
        result = json.loads(path.read_text())
        print(
            arm,
            result.get("failure", result.get("result", {}).get("mape")),
            result.get("peak_and_decline"),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "fit"])
    cli.add_argument("--root", type=Path, default=ROOT / "construction")
    cli.add_argument("--table", type=Path, default=COUNTS)
    args = cli.parse_args()
    run(args.root, args.table, args.action == "fit")
