"""Fit only literal responses to the complete-equation question on their own links."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.latent_predictions import evaluate, signatures

from . import (
    balance,
    balance_models,
    balance_trial,
    decide,
    library_trial,
    open_audit,
    score,
    shortlist,
)


def whole(root: Path, db: dict, pin: str) -> dict:
    """Recheck every response with the current parser and proof code."""
    audit = ids.read(root / "open_audit.json", pin)
    ans = ids.read(root / "open.json", audit["answers"])
    plan = ids.read(root / "open_plan.json", ans["plan"])
    other = ids.read(root / "balance_plan.json", plan["comparison"])
    start = ids.read(root / "deterministic/catalogue.json", other["input"])
    result = open_audit.inspect(db, plan["records"], ans["answers"])
    if (
        audit["code"] != open_audit.code()
        or start["plan"] != db["plan"]
        or any(audit[k] != v for k, v in result.items())
    ):
        raise ValueError("Changed open trial")
    return result | {"answers": ans["answers"]}


def equation(answer: dict, key: str, bank: dict) -> dict:
    """Reuse verified identical maps where possible. Never reinsert a missing gain."""
    row = answer["row"]
    p = row["rate"]
    spec = bank.get(key) or {
        "drive": p.translate(str.maketrans("gxz", "1v0")),
        "loss": "0-(" + p.translate(str.maketrans("gxz", "10v")) + ")",
        "readout": row["output"].translate(str.maketrans("xz", "0v")),
    }
    f = balance.parse(spec)
    if "balance_" + balance_models.formula_key(f)[:20] != key:
        raise ValueError("Different balance from returned expression")
    return spec


def proposals(report: dict, db: dict, bank: dict) -> dict:
    """Allocate one candidate per certified attempt, no borrowing across roles."""
    groups = {k: [] for k in db["roles"]}
    library = {}
    for entry in report["offers"]:
        slot = entry["slot"]
        task = db["slots"][slot]
        ans = report["answers"][entry["request"]]
        check = open_audit.check(task["claim"], ans)
        if check != entry["result"]:
            raise ValueError("Different prediction check")
        key = check.get("id")
        if key:
            library[key] = equation(ans, key, bank)
        groups[task["role"]].append(
            {"slot": slot, "source": "whole", "arm": "unprompted", "slots": [key, None]}
        )
    return {"groups": groups, "library": library}


def run(
    root: Path,
    prev: Path,
    parent: Path,
    decision: str,
    check: str,
    study: str,
    issued: str,
    original: str,
    workers: int,
) -> str:
    folder = root / "whole"
    with _lock(folder):
        ref, data = decide.verify(root / "synthesis", prev, decision)
        loss = ids.read(root / "relaxation/study.json", study)
        if loss["split"] != "train" or loss["code"] != balance_trial.source():
            raise ValueError("Wrong nonlinear comparison")
        db = data[4]
        claims = whole(root, db, check)
        plan = ids.write(
            folder / "plan.json",
            {
                "decision": decision,
                "audit": check,
                "study": study,
                "code": library_trial.versions(),
                "source": ids.sha(Path(__file__)),
                "context": {k: loss[k] for k in ("control", "code", "split")},
                **proposals(claims, db, loss["library"]),
            },
        )
        choices, forecasts, record = library_trial.solve(
            root, folder, parent, ref, data, plan, workers
        )
        stored, method, links, sources, keys = score.load(
            root / "synthesis", prev, issued, original
        )
        if (stored, method, links, keys[-1]) != (
            ref,
            data[1],
            data[2],
            record["index"],
        ):
            raise ValueError("Different validation schedules")
        _, baseline, obs = sources["val"]
        rows = {}
        for k, link in links.items():
            case = link["case"]
            models = {n: baseline[k][n] for n in signatures.OPERATORS} | forecasts[k]
            metrics = {
                n: evaluate.forecasts(method["tasks"][case], v["fitted"], obs[case])
                for n, v in models.items()
            }
            for n in choices[k]["train"].keys() - metrics.keys():
                metrics[n] = {"nmse": None, "warnings": ["no training parameters"]}
            rows[k] = choices[k] | {"val": metrics}
        if library_trial.versions() != plan["code"] or plan["source"] != ids.sha(
            Path(__file__)
        ):
            raise ValueError("Fitting logic changed")
        return ids.write(
            folder / "scores.json",
            {
                "issued": record[ids.DIGEST],
                "previous": [issued, original],
                "rows": rows,
                "summary": shortlist.summarize(rows),
            },
        )[ids.DIGEST]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "prev", "parent"):
        parser.add_argument(arg, type=Path)
    for arg in ("decision", "check", "study", "issued", "original"):
        parser.add_argument(arg)
    parser.add_argument("--workers", type=int, default=1)
    print(run(**vars(parser.parse_args())))
