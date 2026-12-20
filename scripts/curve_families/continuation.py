"""Would refitting the shorter equation explain the last accepted improvement?"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import fit, positive, prepare, run, search


def _compare(
    box: dict,
    work: Path,
    arm: Path,
    parent: dict,
    final: dict,
    pin: str,
    name: str | None = None,
) -> dict:
    """Roll back a single edit in memory. Leave the original selection intact."""
    improvements = [j["visit"] for j in final["visits"] if j["status"] == "improved"]
    if not improvements:
        return {"status": "no addition"}
    visit = improvements[-1]
    if len(improvements) > 1:
        prefix = sealed_read(arm / f"trial-{improvements[-2]}.json")["value"]
        smaller, initial = prefix["model"], prefix["evaluation"]
        if prefix["status"] != "improved":
            raise ValueError("Different equation before final edit")
    else:
        smaller, initial = box["case"]["spec"], parent
    if not final["edits"] or not initial["scores"]["nmse"] > final["scores"]["nmse"]:
        raise ValueError("Invalid prefix comparison")
    key = content_hash([pin, visit, smaller, parent, initial, final])

    def stage(i, fn):
        return locks.stage(work, f"solve-{i}", key, fn)

    refit = locks.stage(
        work,
        "same-start",
        key,
        partial(
            fit.attempt,
            box["case"],
            smaller,
            parent["report"],
            initial["report"],
            visit,
            stage,
        ),
    )
    extra = {}
    if name is not None:
        held, _ = positive.simulate(name, 418, 6)
        scale = parent["report"]["fit"]["scales"]["y"]
        extra = {
            "prefix_fresh": positive.score(smaller, held, scale),
            "refit_fresh": positive.score(refit.get("model", smaller), held, scale),
            "extension_fresh": positive.score(final["selected"], held, scale),
        }
    return {
        **extra,
        "fits": len(refit["trials"]),
        "agreement": fit.accept(refit["trials"]),
        "visit": visit,
        "status": refit["status"],
        "shared_additions": len(improvements) - 1,
        "linear_gains_refitted": True,
        "prefix_train": initial["scores"]["nmse"],
        "refit_train": refit.get("evaluation", initial)["scores"]["nmse"],
        "extension_train": final["scores"]["nmse"],
        "term": final["edits"][-1],
        "coefficient": final["selected"]["formula"]["parameters"][
            final["edits"][-1]["gain"]
        ],
    }


def compare(source: Path, work: Path, name: str, pin: str) -> dict:
    """Follow a synthetic branch with explicitly supplied alternatives."""
    root = source / name
    parent = sealed_read(root / "reference.json")["value"]
    arm = root / "supplied"
    final = sealed_read(arm / "result.json")["value"]
    return _compare(positive.make(name), work, arm, parent, final, pin, name)


def _identity() -> dict:
    return {
        "file": content_hash(Path(__file__).read_text()),
        "upstream": run.identity(),
    }


def _one(job):
    root, source, target, row, plan, runs, key = job
    box = prepare.snapshot(root, row)
    tag = row["label"]
    parent = sealed_read(source / tag / "reference.json")
    if (
        parent["plan"] != content_hash([plan, tag, row])
        or parent["value"]["scores"]["nmse"] != runs["initial"]
    ):
        raise ValueError("Different starting equation")
    base = target / tag
    out = {}
    with _lock(base):
        for arm, info in runs["arms"].items():
            if arm == "refit":
                continue
            path = source / tag / arm
            item = sealed_read(path / "result.json")
            if item["artifact_sha256"] != info["digest"] or item["value"]["arm"] != arm:
                raise ValueError("Unverified extension")
            work = base / arm
            work.mkdir(exist_ok=True)
            out[arm] = _compare(
                box,
                work,
                path,
                parent["value"],
                item["value"],
                content_hash([key, tag, arm]),
            )
    print(tag, {k: v["status"] for k, v in out.items()}, flush=True)
    return tag, out


def on_models(root: Path, mode: str = "controls", workers: int = 1) -> dict:
    """Use two separate additional fits per eligible policy result, after selection."""
    if mode not in ("controls", "generated") or workers < 1:
        raise ValueError("Invalid comparison settings")
    index = prepare.check(root)
    source = root / mode
    plan = sealed_read(source / "plan.json")
    summary = sealed_read(source / "summary.json")
    cfg = plan["config"]
    if (
        summary["plan"] != plan["artifact_sha256"]
        or cfg["index"] != index["artifact_sha256"]
        or tuple(cfg["policies"])
        != (search.GENERATED if mode == "generated" else search.CONTROL)
        or plan["code"] != run.identity()
        or (mode == "generated" and cfg["proposals"] != run.suggestions(root, index))
    ):
        raise ValueError("Different experiment for shorter equations")
    target = root / "shorter" / mode
    with _lock(target):
        pin = locks.pin(target, {"source": summary["artifact_sha256"]}, _identity())
        jobs = [
            (
                root,
                source,
                target,
                row,
                summary["plan"],
                summary["cases"][row["label"]],
                pin,
            )
            for row in index["tasks"].values()
            if "label" in row
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            data = dict(pool.map(_one, jobs))
        return sealed_write(
            target / "summary.json",
            {"plan": pin, "source": summary["artifact_sha256"], "cases": data},
        )


def run_checks(root: Path) -> dict:
    data = positive.experiment(root)
    target = root / "shorter"
    with _lock(target):
        pin = locks.pin(
            target,
            {"source": data["artifact_sha256"]},
            _identity(),
        )
        result = {}
        for name in positive.TRUTHS:
            folder = target / name
            folder.mkdir(exist_ok=True)
            result[name] = compare(root, folder, name, pin)
        return sealed_write(target / "summary.json", {"plan": pin, "cases": result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("controls", "generated", "synthetic"), required=True
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    result = (
        run_checks(args.root)
        if args.mode == "synthetic"
        else on_models(args.root, args.mode, args.workers)
    )
    print(result["artifact_sha256"])
