"""Score frozen training decisions and diagnose the source of remaining errors."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.open_expansion import assess, formula, search

from . import fitting, operations, panel, policies, run, screen, validity

CONTROL = "supplied"
KNOWN = "known_operation"
METHODS = (policies.BASE, *policies.POLICIES, KNOWN, CONTROL)


def identity() -> dict:
    return {
        "training": run.identity(),
        "evaluation": {
            p.name: content_hash(p.read_text())
            for p in (Path(__file__), Path(assess.__file__))
        },
    }


def reference(law: panel.Law, row: dict) -> dict:
    """Home in on argument choice by supplying only the hidden operation."""
    bank = screen.Bank.make(
        screen.from_box(row["box"]), tuple(row["evidence"]["argument_order"])
    )
    ranked = bank.rank(law.operation())
    target = law.argument()
    if bank.pair == ("v", "u") and target in screen.RATIOS:
        target = screen.RATIOS[1 - screen.RATIOS.index(target)]
    order = [r["template"] for r in ranked["ranking"]]
    if target in screen.TEMPLATES and target not in order:
        raise ArithmeticError("Missing eligible reference template")
    position = order.index(target) + 1 if target in order else None
    return {
        "operation": law.operation(),
        "expected": target,
        "rank": position,
        "table": ranked["ranking"],
    }


def controls(law: panel.Law, row: dict, train: search.Training) -> dict:
    """Use the same solver, withholding all generating coefficients."""
    rank = reference(law, row)
    shape = operations.bind(law.operation(), rank["table"][0]["template"])
    term = fitting.profile_one(train, shape)["fit"]
    if term["status"] != "fitted":
        raise ArithmeticError("Could not profile the top reference argument")
    models = {
        KNOWN: assess.single(train.problem, term),
        CONTROL: assess.control(law, train),
    }
    return {"screen": rank, "models": models}


def named(forms: list[str], operation: str) -> int:
    """Count identical expression trees, allowing spellings such as arctan/atan."""
    actual = formula.compile_form(operations.bind(operation, "X")).tree
    n = 0
    for text in forms:
        try:
            tree = formula.compile_form(operations.bind(text, "X")).tree
        except ValueError:
            continue
        n += int(tree == actual)
    return n


def candidates(entry: dict, draw: str) -> dict:
    """Recover every frozen model from its training record."""
    return {
        policies.BASE: entry["fits"]["starting"]["winner"],
        **{
            arm: result["winner"]
            for arm, result in entry["fits"]["draws"][draw].items()
        },
    }


def check_rows(i: int, box: dict) -> None:
    if (
        box["case"]["contract"]["external_inputs"] != ["u", "v"]
        or any(v["center"] != 0 or v["scale"] != 1 for v in box["slots"].values())
        or box["case"]["rows"] != panel.simulate(i)
    ):
        raise ValueError("Unmatched training rows or normalization")


def _one(i: int, entry: dict) -> dict:
    """Generate fresh schedules only in this post-selection evaluation stage."""
    box = entry["box"]
    check_rows(i, box)
    law = panel.draw()[i]
    train = search.Training.make(entry)
    oracle = controls(law, entry, train)
    fresh = panel.simulate(i, forecast=True)
    refined = panel.simulate(i, forecast=True, order=64)
    observations = np.array([r["targets"]["y"] for r in fresh])
    other = np.array([r["targets"]["y"] for r in refined])
    delta = float(np.max(np.abs(observations - other)) / box["scale"])
    layouts = tuple(assess._layout(box, fresh, k) for k in (32, 64))
    scores = {}

    def evaluate(model):
        digest = content_hash(model)
        if digest not in scores:
            result = assess._score(
                model, law, train.problem, layouts, observations, box["scale"]
            )
            if result["status"] == "ok":
                try:
                    for t in model["terms"]:
                        bad = validity.witness(layouts[1], t)
                        if bad:
                            result = {"status": "pole", "witness": bad, "nmse": None}
                            break
                except formula.DomainError:
                    result = {"status": "undefined", "nmse": None}
            scores[digest] = result
        return scores[digest]

    decisions = {}
    for j, reply in entry["draws"].items():
        models = candidates(entry, j) | oracle["models"]
        if set(models) != set(METHODS):
            raise ValueError("Missing model")
        decisions[j] = {
            "named": named(reply["forms"], law.operation()),
            "scores": {m: evaluate(model) for m, model in models.items()},
        }
    return {
        "law": asdict(law),
        "expression": law.form(),
        "reference": oracle,
        "draws": decisions,
        "simulator_max_delta": delta,
        "scale": box["scale"],
    }


def _worker(args: tuple) -> tuple[str, str]:
    folder, pin, i, key, entry = args
    value = locks.stage(
        folder, key, content_hash([pin, key, i]), lambda: _one(i, entry)
    )
    return key, content_hash(value)


def _pin(root: Path, training: dict) -> str:
    return sealed_write(
        root / "assessment" / "plan.json",
        {
            "training": training["artifact_sha256"],
            "code": identity(),
            "forecast": panel.FRESH,
            "methods": list(METHODS),
        },
    )["artifact_sha256"]


def evaluate(root: Path, workers: int) -> dict:
    training, records = run.execute(root)
    folder = root / "assessment"
    with _lock(folder):
        pin = _pin(root, training)
        jobs = [
            (folder, pin, i, k, data) for i, (k, data) in enumerate(records.items())
        ]
        index = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key, digest in pool.map(_worker, jobs):
                index[key] = digest
                print(key, "assessed", flush=True)
        return sealed_write(folder / "index.json", {"plan": pin, "items": index})


def load(root: Path) -> tuple[dict, dict]:
    training, records = run.execute(root)
    folder = root / "assessment"
    pin = _pin(root, training)
    index = sealed_read(folder / "index.json")
    if index["plan"] != pin or set(index["items"]) != set(records):
        raise ValueError("Missing or incompatible assessments")
    for i, (key, row) in enumerate(records.items()):
        entry = sealed_read(folder / (key + ".json"))
        if (
            entry["plan"] != content_hash([pin, key, i])
            or content_hash(entry["value"]) != index["items"][key]
        ):
            raise ValueError("Changed assessment")
        row["evaluation"] = entry["value"]
    return index, records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    done = evaluate(args.root, args.workers)
    print(json.dumps({"items": len(done["items"]), "sha256": done["artifact_sha256"]}))
