"""Seal training-only ODE choices before evaluating new input schedules."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import comb, isclose
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import arity, positive, run, search, subset_trial, subsets
from scripts.graph_release import locks

from . import stage, transfer

FIXED = ("small", "three_shapes", "wide")


def identity():
    return {
        "transfer": transfer.identity(),
        "search": subset_trial._identity(),
        "file": content_hash(Path(__file__).read_text()),
    }


def menus(slots: dict, ideas: dict[str, list[str]]) -> dict:
    """Filter illegal assignments and expose the same solver to every proposal."""
    choices = {k: search.menu(slots, search.families(k, 0)) for k in FIXED}
    for tag, forms in ideas.items():
        for policy in ("proposed", "combined"):
            shapes = search.families(policy, 0, tuple(forms)) if forms else ()
            choices[f"{tag}_{policy}"] = search.menu(slots, shapes)
        replacements = arity.substitutes(forms)
        matched = search.families("proposed", 0, tuple(replacements)) if forms else ()
        choices[f"{tag}_arity"] = search.menu(slots, matched)
    return choices


def fit(box: dict, ideas: dict[str, list[str]]) -> dict:
    """Fit additive input terms. No index, held-back law or new event enters here."""
    case = box["case"]
    available = menus(box["slots"], ideas)
    expressions = tuple(
        sorted({term for terms in available.values() for term in terms})
    )
    inputs = tuple(case["contract"]["external_inputs"])
    mandatory = list(case["spec"]["formula"]["parameters"])
    fixed = len(mandatory)
    if fixed != 1 + len(inputs) or set(box["slots"]) != set(inputs):
        raise ValueError(
            "Expected an affine parent with input-only candidate additions"
        )
    matrix, obs = subsets.design(
        case["rows"], case["target"], inputs, expressions, positive.RATE, box["scale"]
    )
    ids = {
        k: tuple(i for i, t in enumerate(expressions) if t in options)
        for k, options in available.items()
    }
    losses = subsets.losses(matrix, obs, fixed, ids)
    cache = {}
    out = {}
    for tag, columns in ids.items():
        result = {
            "bindings": len(columns),
            "supports": sum(comb(len(columns), m) for m in range(subsets.LIMIT + 1)),
        }
        for method, path in subsets.select(losses, columns).items():
            key = path[-1]
            terms = [expressions[i] for i in key]
            if key not in cache:
                coefficients = subsets.coefficients(
                    matrix, obs, fixed, key, losses[key]
                )
                spec = subset_trial._model(case, mandatory, terms, coefficients)
                check = positive.score(spec, case["rows"], box["scale"])
                if not isclose(check, losses[key], abs_tol=subsets.TIE, rel_tol=1e-8):
                    raise ArithmeticError(
                        "Projection disagrees with full training rollout"
                    )
                cache[key] = spec
            result[method] = {
                "model": cache[key],
                "training": [losses[s] for s in path],
                "terms": [available[tag][t] for t in terms],
            }
        out[tag] = result
    return {
        "arms": out,
        "parent": losses[()],
        "scale": box["scale"],
        "distinct_supports": len(losses),
    }


def batches(root: Path) -> dict:
    """Require all paired receipts and training manifests, including failures."""
    code = transfer.identity()
    plan = sealed_read(root / "plan.json")
    if plan["code"] != code or not plan["training_only"]:
        raise ValueError("Wrong transfer inputs")
    pairs = {}
    for j in range(len(transfer.SHIFTS)):
        directory = root / f"round-{j}"
        idx = stage.read(directory, code)
        requests = sealed_read(directory / "plan.json")
        if requests["config"] != {"plan": plan["artifact_sha256"], "round": j}:
            raise ValueError("Different sampling assignment")
        parsed = run.suggestions(directory, idx)
        subjects = []
        for i in range(transfer.N):
            args = transfer.paired(j, i)
            record = {}
            for arm, label in args.items():
                task = idx["tasks"][label]
                if task["case"] != i or task["arm"] != arm:
                    raise ValueError("Mismatched paired labels")
                if "training" in record and record["training"] != task["training"]:
                    raise ValueError("Unmatched fitting data")
                record["training"] = task["training"]
                record[arm] = parsed[label] | {"label": label}
            subjects.append(record)
        pairs[j] = {"index": idx["artifact_sha256"], "subjects": subjects}
    return pairs


def _one(job):
    path, pin, j, i, sample, other = job
    box = transfer.training(i)
    if content_hash(box) != sample["training"]:
        raise ValueError("Changed simulated observations")
    ideas = {
        a: s["forms"]
        for a, s in (
            ("catalog", sample["catalog"]),
            ("surface", sample["surface"]),
            ("reassigned", other["surface"]),
        )
    }
    key = content_hash([pin, j, i, sample, ideas])
    tag = f"r{j}-{i:02d}"
    with _lock(path / tag):
        result = locks.stage(path / tag, "result", key, partial(fit, box, ideas))
        digest = sealed_read(path / tag / "result.json")["artifact_sha256"]
    print(tag, result["distinct_supports"], flush=True)
    return tag, {"case": i, "round": j, "result": digest, "key": key, "ideas": ideas}


def select(root: Path, workers: int = 2):
    """Use previous case as the donor, cyclically within the same seed block."""
    pairs = batches(root)
    directory = root / "selection"
    code = identity()
    with _lock(directory):
        pin = locks.pin(directory, {"batches": pairs}, code)
        jobs = [
            (directory, pin, j, i, case, block["subjects"][i - 1])
            for j, block in pairs.items()
            for i, case in enumerate(block["subjects"])
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cases = dict(pool.map(_one, jobs))
        if code != identity() or pairs != batches(root):
            raise ValueError("Changed code or proposals")
        return sealed_write(directory / "summary.json", {"plan": pin, "cases": cases})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    print(select(**vars(cli.parse_args()))["artifact_sha256"])
