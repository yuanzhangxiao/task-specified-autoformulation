"""A secondary CPU frontier priced by each 20B request's actual service time."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path
from time import process_time_ns

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.shape_screen.review import summary

from . import fit, menus, select, study

COUNT = 24
STEP = 8


def identity() -> dict:
    plan = study.PLAN.with_name("PHASE_C_EXPANSION_TIME_CHECK.md")
    return {
        "selection": select.identity(),
        "clock": content_hash(Path(__file__).read_text()),
        "plan": content_hash(plan.read_text()),
    }


def _stream(slots, clue, wide):
    """Enumerate the existing deterministic stream lazily in its original order."""
    used = wide.copy()
    first = menus.candidates(slots, tuple(menus.geometry.fixed(clue)), "deterministic")
    choices = menus.distinct(first, used)
    yield from choices
    used.extend(choices)
    reserve = menus.reserve_forms()
    for i in range(0, len(reserve), 12):
        batch = menus.candidates(slots, reserve[i : i + 12], "reserve")
        choices = menus.distinct(batch, used)
        yield from choices
        used.extend(choices)


def _measure(row: dict) -> dict:
    started = process_time_ns()
    box = row["box"]
    slots = box["slots"]
    common = menus.candidates(slots, menus.search.families("wide", 0), "wide")
    wide = menus.distinct(common, [])
    base = [e.record() for e in wide]
    stream = _stream(slots, row["clue"], wide)
    offered = [e.record() for e in islice(stream, 2 * menus.WIDTH)]
    times = []
    candidates = []
    for _ in range(COUNT):
        cols = [v.record() for v in islice(stream, STEP * menus.WIDTH)]
        if len(cols) != STEP * menus.WIDTH:
            raise ValueError("Exhausted the fixed timing vocabulary")
        results = fit.solve(box, box["decay"], base, cols, pooled=False)
        candidates.extend(results["blocks"])
        offered.extend(cols)
        times.append(process_time_ns() - started)
    return {
        "elapsed_ns": times,
        "candidates": candidates,
        "offered_hash": content_hash(offered),
        "prefix_hash": content_hash(offered[: max(menus.BUDGETS) * menus.WIDTH]),
    }


def _one(args):
    folder, pin, key, row, prior = args
    with _lock(folder / key):
        log = locks.stage(
            folder / key, "profile", content_hash([pin, key]), partial(_measure, row)
        )
        digest = sealed_read(folder / key / "profile.json")["artifact_sha256"]
    if content_hash(prior["offered"]) != log["prefix_hash"]:
        raise ValueError("The timed extension did not follow the original stream")
    for previous, replication in zip(
        prior["blocks"][2:], log["candidates"], strict=False
    ):
        if previous != replication:
            raise ArithmeticError("Budget expansion changed an earlier block")
    print(key, log["elapsed_ns"][-1] / 1e9, flush=True)
    return key, digest


def profile(root: Path, workers: int = 3) -> dict:
    baseline, fixed = select.load(root, False)
    _, sources = study.read(root / "prompts", replies=False)
    folder = root / "timing"
    cfg = {"baseline": baseline["artifact_sha256"], "batches": COUNT, "step": STEP}
    with _lock(folder):
        pin = locks.pin(folder, cfg, identity())
        jobs = [(folder, pin, k, v, fixed[k]["fixed"]) for k, v in sources.items()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            completed = dict(pool.map(_one, jobs))
        return sealed_write(folder / "summary.json", {"plan": pin, "cases": completed})


def prices(baseline: dict, curve: dict, seconds: float | None) -> tuple[dict, dict]:
    """Use only completed blocks within the recorded allowance."""
    credit = 0.0 if seconds is None else seconds
    elapsed = curve["elapsed_ns"]
    if (
        not math.isfinite(credit)
        or credit < 0
        or len(elapsed) != COUNT
        or len(curve["candidates"]) != COUNT * STEP
        or any(a >= b for a, b in zip([0, *elapsed], elapsed, strict=False))
    ):
        raise ValueError("Invalid timing ledger")
    j = sum(t <= credit * 1e9 for t in elapsed)
    options = baseline["blocks"][:2] + curve["candidates"][: j * STEP]
    i = fit.choose([v["training"] for v in options])
    usage = {
        "credit": credit,
        "used": elapsed[j - 1] / 1e9 if j else 0.0,
        "blocks": len(options),
        "index": i,
        "cap": j == COUNT,
        "subsets": menus.charge(48, len(options)),
        "model": content_hash(options[i]),
    }
    return usage, options[i]


def allocate(root: Path, *, freeze: bool = False) -> tuple[dict, dict]:
    """Seal or replay the timing ledger and choices for all draws before scoring."""
    estimated, cases = select.load(root, True)
    _, sources = study.read(root / "prompts")
    ledger, config = summary(root, "timing")
    cfg = {
        "baseline": sealed_read(root / "baseline/summary.json")["artifact_sha256"],
        "batches": COUNT,
        "step": STEP,
    }
    if (
        set(ledger["cases"]) != set(cases)
        or config != cfg
        or ledger["plan"] != locks.pin(root / "timing", cfg, identity())
    ):
        raise ValueError("Changed profiling conditions")
    decisions, models = {}, {}
    for key, draws in cases.items():
        record = sealed_read(root / "timing" / key / "profile.json")
        if record["artifact_sha256"] != ledger["cases"][key] or record[
            "plan"
        ] != content_hash([ledger["plan"], key]):
            raise ValueError("Mismatched training frontier")
        decisions[key], models[key] = {}, {}
        for draw, arms in draws.items():
            allowance = sources[key]["draws"][draw]["seconds"]
            decisions[key][draw], models[key][draw] = prices(
                arms["deterministic"], record["value"], allowance
            )
    path = root / "timing/decisions.json"
    data = {
        "training": estimated["artifact_sha256"],
        "ledger": ledger["artifact_sha256"],
        "cases": decisions,
    }
    if freeze:
        with _lock(root / "timing"):
            return sealed_write(path, data), models
    result = sealed_read(path)
    if content_hash(data) != result["artifact_sha256"]:
        raise ValueError("Changed timed selections")
    return result, models


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("mode", choices=("profile", "freeze"))
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    answer = (
        profile(args.root, args.workers)
        if args.mode == "profile"
        else allocate(args.root, freeze=True)[0]
    )
    print(answer["artifact_sha256"], len(answer["cases"]))
