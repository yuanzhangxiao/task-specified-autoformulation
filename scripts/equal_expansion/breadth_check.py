"""Check sealed broad-search choices on a further independent set of schedules."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import analysis, breadth, fit, panel, study, verify

NEW = 9122000
EVENTS = 24


def _score(i: int, row: dict, decisions: dict) -> dict:
    law = panel.draw()[i]
    box = row["box"]
    if content_hash(box["case"]["rows"]) != content_hash(
        panel.simulate(law, panel.TRAIN + i, 10)
    ):
        raise ValueError("Different training observations")
    fresh = panel.simulate(law, NEW + i, EVENTS, order=48)
    actual = np.array([r["targets"][box["case"]["target"]] for r in fresh])
    cache, draws = {}, {}
    for tag, draw in decisions["draws"].items():
        selections = decisions["fixed"] | draw
        scores = {}
        for arm in breadth.METHODS:
            option = selections[arm]
            trial = option["model"]
            key = content_hash(trial)
            if key not in cache:
                training, _ = fit.rollout(
                    trial["model"], box["case"]["rows"], box["scale"]
                )
                if abs(training - trial["training"]) > fit.MARGIN:
                    raise ValueError("Training selection mismatch")
                loss, wave = fit.rollout(trial["model"], fresh, box["scale"])
                independent = verify.integrate(
                    trial["model"]["formula"], fresh, box["decay"]
                )
                errors = np.mean(
                    ((actual[:, 1:] - wave[:, 1:]) / box["scale"]) ** 2, axis=1
                )
                check = float(
                    np.mean(((actual[:, 1:] - independent[:, 1:]) / box["scale"]) ** 2)
                )
                cache[key] = {
                    "training": training,
                    "fresh": loss,
                    "events": errors.tolist(),
                    "integration_change": abs(loss - check),
                    "formula": trial["model"]["formula"],
                    "terms": trial["terms"],
                }
            scores[arm] = cache[key] | {
                "subsets": option["subsets"],
                "block": option["index"],
                "additional": option["index"] >= breadth.SHARED,
            }
        draws[tag] = {"scores": scores, "seed": row["draws"][tag]["seed"]}
    return {"group": law.group, "schedules": content_hash(fresh), "draws": draws}


def _one(args):
    folder, pin, i, row, decisions = args
    key = study.case(i)
    with _lock(folder / key):
        locks.stage(
            folder / key,
            "score",
            content_hash([pin, key]),
            partial(_score, i, row, decisions),
        )
        digest = sealed_read(folder / key / "score.json")["artifact_sha256"]
    print(key, digest[:12], flush=True)
    return key, digest


def _pin(root: Path, index: dict) -> str:
    if {NEW + i for i in range(panel.N)} & {
        s + i for s in (panel.TRAIN, panel.FRESH) for i in range(panel.N)
    }:
        raise ValueError("Repeated schedule seed")
    return sealed_write(
        root / "plan.json",
        {
            "training": index["artifact_sha256"],
            "synthetic_only": True,
            "seed": NEW,
            "events": EVENTS,
            "assessment": content_hash(Path(__file__).read_text()),
            "quadrature": content_hash(Path(verify.__file__).read_text()),
            "statistics": content_hash(Path(analysis.__file__).read_text()),
        },
    )["artifact_sha256"]


def evaluate(root: Path, workers: int = 3) -> dict:
    index, rows, decisions = breadth.load(root)
    folder = root / "broader-results"
    with _lock(folder):
        pin = _pin(folder, index)
        jobs = []
        for i in range(len(rows)):
            key = study.case(i)
            jobs.append((folder, pin, i, rows[key], decisions[key]))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cases = dict(pool.map(_one, jobs))
        return sealed_write(folder / "summary.json", {"plan": pin, "cases": cases})


def load(root: Path) -> tuple[dict, dict]:
    folder = root / "broader-results"
    index, rows, _ = breadth.load(root)
    saved = sealed_read(folder / "summary.json")
    if set(rows) != set(saved["cases"]) or _pin(folder, index) != saved["plan"]:
        raise ValueError("Changed wide-search evaluation")
    out = {}
    for key, digest in saved["cases"].items():
        result = sealed_read(folder / key / "score.json")
        if result["artifact_sha256"] != digest or result["plan"] != content_hash(
            [saved["plan"], key]
        ):
            raise ValueError("Wrong schedule scores")
        out[key] = result["value"]
    return saved, out


def summarize(data: dict) -> dict:
    """Aggregate draws within laws before computing all sampling intervals."""
    groups = [r["group"] for r in data.values()]
    ids = analysis.paired_indices(groups)
    summary, means = {}, {}
    maximum = 0.0
    for arm in breadth.METHODS:
        selections = [
            [v["scores"][arm] for v in r["draws"].values()] for r in data.values()
        ]
        trials = [d for draws in selections for d in draws]
        counts = {r["subsets"] for r in trials}
        if len(counts) != 1 or any(len(r["events"]) != EVENTS for r in trials):
            raise ValueError("Incomplete or unequal broad search")
        means[arm] = np.mean([[s["fresh"] for s in row] for row in selections], axis=1)
        summary[arm] = {
            "subsets": counts.pop(),
            "mean": float(means[arm].mean()),
            "median": float(np.median(means[arm])),
            "interval": analysis.interval(means[arm], ids),
            "additional": sum(r["additional"] for r in trials),
            "using_20b": sum(
                any(t["source"] == "20b" for t in r["terms"]) for r in trials
            ),
            "groups": {
                g: float(means[arm][np.array(groups) == g].mean())
                for g in sorted(set(groups))
            },
        }
        maximum = max(maximum, max(t["integration_change"] for t in trials))
    if len({v["subsets"] for arm, v in summary.items() if arm != "priced"}) != 1:
        raise ValueError("Mismatched expansion budgets")
    pairs = [
        ("combined", "deterministic"),
        ("combined", "20b"),
        ("20b", "deterministic"),
        ("priced", "combined"),
        ("priced", "20b"),
        ("priced", "deterministic"),
        *((k, "reserve") for k in ("deterministic", "20b", "combined")),
    ]
    return {
        "methods": summary,
        "comparisons": {
            f"{a} vs {b}": analysis.difference(means[a], means[b], ids)
            for a, b in pairs
        },
        "draws": sum(len(row["draws"]) for row in data.values()),
        "equations": len(data),
        "events": EVENTS,
        "max_nmse_change": maximum,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = evaluate(args.root, args.workers)
    verify_index, data = load(args.root)
    if out != verify_index:
        raise RuntimeError("Changed scores")
    results = summarize(data)
    print(out["artifact_sha256"], results["max_nmse_change"])
    print({k: v["mean"] for k, v in results["methods"].items()})
