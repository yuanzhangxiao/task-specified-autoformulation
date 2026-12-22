"""Test argument proposals under the previously deployed training-only checks."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import process_time

import numpy as np

from autoformalism.expressions.diagnostics import ModelValidationError
from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import fit, search
from scripts.curve_families import run as legacy
from scripts.graph_release import locks

from . import bridge, export, policies, public_packets, run, screen

ARMS = ("preset_fixed", "preset_shape", "lm_fixed", "lm_shape", "combined")


def identity() -> dict:
    return {
        "input": public_packets.identity(),
        "rank": run.identity(),
        "previous_fitter": legacy.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in [Path(__file__), Path(bridge.__file__), Path(export.__file__)]
        },
    }


def bind(bank: screen.Bank, box: dict, op: str, arg: str, family: str) -> dict:
    """Pick the highest-scoring safe probe in an appointed fitting slot."""
    trials = bridge.best_probes(bank, op, arg)
    skipped = Counter()
    for score, theta in trials:
        try:
            expression = export.emit(family, theta, bank.pair, box["slots"])
            case = box["case"]
            search.append(case["spec"], case["target"], expression)
        except (ValueError, ArithmeticError, ModelValidationError) as exc:
            skipped[type(exc).__name__] += 1
            continue
        return {
            "state": "available",
            "expression": expression,
            "trial": theta,
            "proxy": score,
            "discarded": dict(skipped),
        }
    return {
        "state": "outside protected grammar or range" if trials else "no direction",
        "discarded": dict(skipped),
    }


def rank(record: dict) -> dict:
    """Rank independently of all new solver returns, keeping the graph fixed."""
    begin = process_time()
    box = record["box"]
    pair = tuple(record["evidence"]["argument_order"])
    b = bridge.bank(box, pair)
    given = policies.as_three(record["reply"]["forms"])
    ranking = {}
    menus = {}
    bound = {}
    for prefix, ops in (("lm", given), ("preset", policies.PRESET)):
        for strategy in ("fixed", "shape"):
            entries = []
            for op in ops:
                if op not in ranking:
                    ranking[op] = policies.summarize(b, op)
                pair_items = []
                for offer in policies._offers(
                    ranking[op], strategy, np.random.default_rng(0)
                ):
                    family, arg = offer["family"], offer["template"]
                    data = {"state": "unavailable"}
                    if family:
                        key = (op, arg)
                        if key not in bound:
                            bound[key] = bind(b, box, op, arg, family)
                        data = bound[key]
                    pair_items.append(offer | data | {"op": op, "source": prefix})
                entries.append(pair_items)
            menus[prefix + "_" + strategy] = [
                v for half in zip(*entries, strict=True) for v in half
            ]
    menus["combined"] = menus["preset_shape"][:3] + menus["lm_shape"][:3]
    return {
        "pair": list(pair),
        "menus": menus,
        "rankings": ranking,
        "seconds": process_time() - begin,
    }


def _lookup(folder: Path, tag: str, name: str, make):
    return locks.stage(folder, name, content_hash([tag, name]), make)


def improve(folder: Path, pin: str, record: dict, selected: dict) -> dict:
    """Cache identical fits once across arms. Keep the initial parent protected."""
    case = record["box"]["case"]
    initial = _lookup(folder, pin, "initial", partial(fit.reference, case))
    original = initial["scores"]["nmse"]
    first = initial["report"]
    cache = {}

    def one(expr):
        key = content_hash(expr)
        if key in cache:
            return key
        child = case["spec"]
        if expr is not None:
            child = search.append(child, case["target"], expr)[0]

        def checkpoint(i, make):
            return _lookup(folder, pin, f"solve-{key}-{i}", make)

        def compute():
            start = process_time()
            outcome = fit.attempt(case, child, first, first, 0, checkpoint)
            outcome["seconds"] = process_time() - start
            return outcome

        trial = _lookup(folder, pin, "trial-" + key, compute)
        shots = trial["trials"]
        cache[key] = {
            "status": trial["status"],
            "starts": len(shots),
            "nmse": trial["evaluation"]["scores"]["nmse"]
            if trial["status"] == "improved"
            else original,
            "seconds": trial["seconds"],
            "expression": expr,
            "issues": [q.get("violations", []) for q in shots],
            "reasons": trial.get("reasons", []),
        }
        return key

    refit = one(None)
    retained = {}
    for method in ARMS:
        slots = selected["menus"][method]
        if len(slots) != 6:
            raise ValueError("Mismatched transfer budget")
        offers = [
            one(t["expression"]) if t["state"] == "available" else None for t in slots
        ]
        winner = min(
            (k for k in [refit, *offers] if k is not None),
            key=lambda k: cache[k]["nmse"],
        )
        retained[method] = {
            "slots": offers,
            "winner": winner,
            "nmse": cache[winner]["nmse"],
            "starts": sum(cache[k]["starts"] for k in offers if k is not None),
        }
    return {
        "parent": original,
        "refit": cache[refit]["nmse"],
        "runs": cache,
        "arms": retained,
    }


def _phase(job: tuple):
    folder, pin, label, record, chosen = job
    path = folder / label
    with _lock(path):

        def compute():
            if chosen is None:
                return rank(record)
            return improve(path, pin, record, chosen)

        value = locks.stage(path, "result", pin, compute)
        print(label, "sealed", flush=True)
        return label, content_hash(value)


def execute(
    root: Path, parents: Path, stage: str = "read", workers: int = 1
) -> tuple[dict, dict]:
    """Store all transfer nominations before allowing a single refitting call."""
    saved, records = public_packets.load(root, parents, replies=True)
    cfg = {
        "source": saved["artifact_sha256"],
        "replies": content_hash({k: r["reply"] for k, r in records.items()}),
    }
    for task in ("rank", "fit"):
        folder = root / task
        with _lock(folder):
            pin = locks.pin(folder, cfg, identity())
            jobs = [
                (folder, content_hash([pin, k]), k, r, r.get("rank"))
                for k, r in records.items()
            ]
            if stage == task:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    items = dict(pool.map(_phase, jobs))
                sealed_write(folder / "index.json", {"plan": pin, "items": items})
            manifest = sealed_read(folder / "index.json")
            if manifest["plan"] != pin or set(manifest["items"]) != set(records):
                raise ValueError("Incomplete transfer study")
            for k, r in records.items():
                entry = sealed_read(folder / k / "result.json")
                if entry["plan"] != content_hash([pin, k]) or manifest["items"][
                    k
                ] != content_hash(entry["value"]):
                    raise ValueError("Changed transfer result")
                r[task] = entry["value"]
            cfg = {"previous": manifest["artifact_sha256"]}
            if task == stage:
                break
    return manifest, records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["rank", "fit", "read"])
    parser.add_argument("root", type=Path)
    parser.add_argument("parents", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    result, rows = execute(args.root, args.parents, args.stage, args.workers)
    print(json.dumps({"cases": len(rows), "sha256": result["artifact_sha256"]}))
