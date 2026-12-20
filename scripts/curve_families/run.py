"""Compare family policies on the same frozen graph, starts and fit budgets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import forecast_domain, recovery_admission, recovery_feedback
from scripts import orion_signed_engine as signed
from scripts import prompt_20b_transport as provider
from scripts.graph_release import locks

from . import fit, grammar, parents, prepare, search


def identity() -> dict:
    return {
        "preparation": prepare.identity(),
        "modules": {
            Path(f).name: content_hash(Path(f).read_text())
            for f in [
                __file__,
                fit.__file__,
                search.__file__,
                signed.__file__,
                forecast_domain.__file__,
                recovery_admission.__file__,
                recovery_feedback.__file__,
            ]
        },
    }


def suggestions(root: Path, index: dict) -> dict:
    """When all receipts arrive, count malformed or failed calls in the comparison."""
    path = root / "20b"
    log = provider.audit(path)
    replies = provider.responses(path)
    tags = {r["label"] for r in index["tasks"].values() if "label" in r}
    if set(log) != tags or any(v["status"] == "pending" for v in log.values()):
        raise ValueError("Incomplete 20B batch. No partial comparison.")
    out = {}
    for key in sorted(tags):
        forms, diagnostics = grammar.read(replies[key]) if key in replies else ([], {})
        receipt = path / "generate-responses" / (key + ".json")
        out[key] = {
            "forms": forms,
            "slots": diagnostics,
            "provider": log[key],
            "receipt": content_hash(receipt.read_text()),
        }
    return out


def matched(
    folder: Path, pin: str, box: dict, initial: dict, arm: str, idea: dict
) -> dict:
    """An arm gets at most three sequential revisions and two solves per visit."""
    case = box["case"]
    spec = case["spec"]
    baseline = initial["report"]
    current = initial
    history = []
    used = set()
    extra = tuple(idea.get("forms", ()))
    full = search.menu(box["slots"], search.families("wide", 0))
    for visit in range(search.ROUNDS):
        if arm in search.GENERATED and not extra:
            break
        shapes = search.families(arm, visit, extra)
        pool = search.menu(box["slots"], shapes)
        step = content_hash(
            [pin, arm, idea, visit, spec, sorted(used), current["scores"]]
        )
        record = {
            "visit": visit,
            "families": shapes,
            "available": len(pool),
            "additional_bindings": len(pool.keys() - full.keys()),
        }
        child = spec
        selected = None
        if arm != "refit":
            plan = locks.stage(
                folder,
                f"rank-{visit}",
                step,
                lambda spec=spec, pool=pool: search.rank(
                    parents.engine(case, spec), pool, used
                ),
            )
            record["rank"] = plan
            selected = plan["chosen"]
            if selected is None:
                history.append(
                    record | {"status": "no new local direction", "trials": []}
                )
                continue
            expr = selected["expression"]
            child, key = search.append(spec, case["target"], expr)
            if key != selected["gain"] or expr not in pool:
                raise ValueError("Unbound proposal")
            used.add(expr)
            record["outside_wide_syntax"] = expr not in full
        key = content_hash([step, child])

        def stage(i, fn, visit=visit, key=key):
            return locks.stage(folder, f"solve-{visit}-{i}", key, fn)

        trial = locks.stage(
            folder,
            f"trial-{visit}",
            key,
            partial(
                fit.attempt, case, child, baseline, current["report"], visit, stage
            ),
        )
        if trial["status"] == "improved":
            spec = trial["model"]
            current = trial["evaluation"]
        record.update(
            {k: v for k, v in trial.items() if k not in ("model", "evaluation")}
        )
        record["retained"] = current["scores"]["nmse"]
        history.append(record)
    n = sum(len(q["trials"]) for q in history)
    if n > 2 * search.ROUNDS:
        raise ValueError("Fit budget exceeded")
    return {
        "arm": arm,
        "visits": history,
        "solves": n,
        "edits": [
            q["rank"]["chosen"]
            for q in history
            if "rank" in q and q["status"] == "improved"
        ],
        "scores": current["scores"],
        "selected": spec,
        "curves": current["curves"],
    }


def _task(job):
    root, directory, row, policy, idea, pin = job
    tag = row["label"]
    box = prepare.snapshot(root, row)
    path = directory / tag
    with _lock(path):
        parent = locks.stage(
            path,
            "reference",
            content_hash([pin, tag, row]),
            partial(fit.reference, box["case"]),
        )
        out = {}
        for arm in policy:
            key = content_hash([pin, tag, arm, idea, parent])
            work = path / arm
            work.mkdir(exist_ok=True)
            final = locks.stage(
                work, "result", key, partial(matched, work, key, box, parent, arm, idea)
            )
            item = sealed_read(work / "result.json")
            nmse = final["scores"]["nmse"]
            out[arm] = {
                "nmse": nmse,
                "solves": final["solves"],
                "digest": item["artifact_sha256"],
            }
            print(tag, arm, nmse, final["solves"], flush=True)
        return tag, {"initial": parent["scores"]["nmse"], "arms": out}


def run(root: Path, mode: str, workers: int = 1) -> dict:
    if mode not in ("controls", "generated"):
        raise ValueError("Invalid policy")
    index = prepare.check(root)
    generated = mode == "generated"
    policy = search.GENERATED if generated else search.CONTROL
    proposals = suggestions(root, index) if generated else {}
    code = identity()
    settings = {
        "index": index["artifact_sha256"],
        "policies": list(policy),
        "proposals": proposals,
        "visits": search.ROUNDS,
        "starts": 2,
        "cap": fit.CALLS,
    }
    directory = root / mode
    with _lock(directory):
        pin = locks.pin(directory, settings, code)
        jobs = [
            (root, directory, row, policy, proposals.get(row["label"], {}), pin)
            for row in index["tasks"].values()
            if "label" in row
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            data = dict(pool.map(_task, jobs))
        if code != identity() or (generated and proposals != suggestions(root, index)):
            raise ValueError("Experiment changed during fitting")
        return sealed_write(directory / "summary.json", {"plan": pin, "cases": data})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=("controls", "generated"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    opts = parser.parse_args()
    print(run(opts.root, opts.mode, opts.workers)["artifact_sha256"])
