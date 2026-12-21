"""Separate a suggested unary operation from its argument, at fixed slot cost."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import (
    analysis,
    assess,
    domain,
    experiment,
    formula,
    novelty,
    profile,
    search,
    simulator,
)

PLAN = experiment.PLAN.with_name("PHASE_C_OPEN_EXPANSION_ARGUMENTS.md")
FOLDER = "arguments"
EXTRA = "requested"


def first_unary(t: formula.Node) -> str | None:
    """Preorder visit of the reviewed expression tree, independent of task."""
    if t.op in formula.UNARY:
        return t.op
    for a in t.args:
        f = first_unary(a)
        if f is not None:
            return f
    return None


def roster(forms: list[str]) -> list[tuple[str, str, bool]]:
    """Only a slot previously used to exchange arguments can be changed."""
    offers = search.roster("20b", forms)
    for i, (_, text, rev) in enumerate(offers):
        if not rev:
            continue
        try:
            h = first_unary(formula.compile_form(text).tree)
        except ValueError:
            continue
        if h is not None:
            offers[i] = ("weighted", h + "(A*X+B*Y)", False)
    return offers


def fit(train: search.Training, forms: list[str]) -> dict:
    """Run all profiles from scratch, even when they occur in other arms."""
    start = process_time()
    offers = []
    for source, text, reverse in roster(forms):
        pair = train.pair[::-1] if reverse else train.pair
        axis = train.axis[::-1] if reverse else train.axis
        r = profile.optimize(train.problem, text, pair, axis, source)
        if r["status"] == "fitted":
            witness = domain.bracket(train.problem.design, r)
            if witness is not None:
                r = r | {"status": "divisor", "bracket": witness}
        offers.append(r)
    result = search.joint(train, offers)
    return {
        "offers": offers,
        "winner": result["winner"],
        "subsets": result["subsets"],
        "cpu": process_time() - start,
    }


def _one(args):
    folder, pin, key, item = args

    def run():
        train = search.Training.make(item)
        return {
            j: fit(train, v["forms"])
            for j, v in {**item["draws"], EXTRA: item["extra"]}.items()
        }

    entry = locks.stage(folder, key, content_hash([pin, key]), run)
    return key, content_hash(entry)


def train(root: Path, workers: int) -> dict:
    """Fit training data alone with no forecast or simulator information."""
    prompts, records = experiment.read(root / "prompts", replies=True)
    extra, matched = novelty.read(root)
    for key, record in records.items():
        record["extra"] = matched[key]["extra"]
    folder = root / FOLDER
    config = {
        "prompts": prompts["artifact_sha256"],
        "extra": extra["artifact_sha256"],
        "requests": content_hash(
            {k: [v["draws"], v["extra"]] for k, v in records.items()}
        ),
        "sources": content_hash(
            [
                p.read_text()
                for p in (
                    PLAN,
                    Path(__file__),
                    Path(domain.__file__),
                    Path(analysis.__file__),
                )
            ]
        ),
    }
    with _lock(folder):
        pin = sealed_write(folder / "plan.json", config)["artifact_sha256"]
        jobs = [(folder, pin, k, v) for k, v in records.items()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            ids = dict(pool.map(_one, jobs))
        return sealed_write(folder / "choices.json", {"plan": pin, "items": ids})


def direct(text: str) -> str | None:
    """Evaluator only. Identify the exact template represented by this policy."""
    tree = formula.compile_form(text).tree
    if (
        tree.op in formula.UNARY
        and tree.args[0] == formula.compile_form("A*X+B*Y").tree
    ):
        return tree.op
    return None


def summarize(rows: list[dict]) -> dict:
    """Show generalization, operator alignment and the opportunity cost of swapping."""
    result = {}
    for g in analysis.GROUPS:
        part = [r for r in rows if g == "overall" or g == r["group"]]
        if not part:
            continue
        totals = {
            "draws": len(part),
            "slots": sum(len(r["offers"]) for r in part),
            "weighted": sum(len(r["proposed"]) for r in part),
            "weighted_used": sum(
                any(t["source"] == "weighted" for t in r["winner"]["terms"])
                for r in part
            ),
            "subsets": sum(r["subsets"] for r in part),
            "profiles": sum(q["evaluations"] for r in part for q in r["offers"]),
            "cpu": sum(r["cpu"] for r in part),
            "failed": sum(r["score"]["status"] != "ok" for r in part),
            "recovered": sum(
                r["score"]["relative_rate"] is not None
                and r["score"]["relative_rate"] <= assess.ATOL
                for r in part
            ),
            "changed": sum(r["score"]["nmse"] != r["base"] for r in part),
            "base": mean(r["base"] for r in part),
        }
        if not totals["failed"]:
            totals["mean"] = mean(r["score"]["nmse"] for r in part)
        aligned = [r for r in part if r["target_operator"]]
        totals["directly_representable"] = len(aligned)
        totals["offered"] = sum(r["target_operator"] in r["proposed"] for r in aligned)
        totals["random_expected"] = sum(
            mean(
                r["target_operator"] in s["proposed"]
                for s in rows
                if s["draw"] == r["draw"]
            )
            for r in aligned
        )
        result[g] = totals
    return result


def score(root: Path, workers: int) -> dict:
    choices = train(root, workers)
    digest, records = assess.load(root)
    audit = sealed_read(root / domain.FOLDER / "audit.json")
    if audit["scores"] != digest["artifact_sha256"] or set(choices["items"]) != set(
        records
    ):
        raise ValueError("Replay used a different study")
    swaps = {
        (e["case"], e["draw"], e["method"]): e["guarded"] for e in audit["changes"]
    }
    rows = []
    for i, (key, item) in enumerate(sorted(records.items())):
        rec = sealed_read(root / FOLDER / (key + ".json"))
        if rec["plan"] != content_hash([choices["plan"], key]) or choices["items"][
            key
        ] != content_hash(rec["value"]):
            raise ValueError("Revised model changed")
        p = search.Training.make(item).problem
        fresh = simulator.simulate(i, forecast=True)
        grids = tuple(assess._layout(item["box"], fresh, k) for k in (32, 64))
        obs = np.array([r["targets"]["y"] for r in fresh])
        truth = simulator.draw()[i]
        for j, d in rec["value"].items():
            other = j == EXTRA
            old = item["score"]["extra"] if other else item["score"]["draws"][j]
            idx = (key, novelty.DRAW, "requested_20b") if other else (key, j, "20b")
            original = swaps.get(idx, old["scores"]["20b"])
            out = assess._score(d["winner"], truth, p, grids, obs, item["box"]["scale"])
            offered = [
                formula.compile_form(t["family"]).tree.op
                for t in d["offers"]
                if t["source"] == "weighted"
            ]
            rows.append(
                {
                    **d,
                    "case": key,
                    "group": truth.group,
                    "draw": j,
                    "proposed": offered,
                    "target_operator": direct(truth.form()),
                    "base": original["nmse"],
                    "score": out,
                }
            )
    by_prompt = {
        k: summarize([r for r in rows if (r["draw"] == EXTRA) == extra])
        for k, extra in (("open", False), (EXTRA, True))
    }
    return sealed_write(
        root / FOLDER / "audit.json",
        {
            "scores": digest["artifact_sha256"],
            "domain": audit["artifact_sha256"],
            "choices": choices["artifact_sha256"],
            "summary": by_prompt,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    print(score(args.root, args.workers)["artifact_sha256"])
