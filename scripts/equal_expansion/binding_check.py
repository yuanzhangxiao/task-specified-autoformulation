"""How much can an incidental input map order affect a bounded search?"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from statistics import fmean

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import assess, binding_order, fit, menus, panel, study


def _audit(index: int, source: dict, trials: dict, main: dict) -> dict:
    law = panel.draw()[index]
    rows = panel.simulate(law, panel.FRESH + index, assess.EVENTS)
    if content_hash(rows) != main["schedules"]:
        raise ValueError("Different evaluation schedules")
    cache, results = {}, {}
    for tag, draw in trials.items():
        scores = {}
        for arm, alternatives in draw.items():
            trial = alternatives["reversed"]
            stored = main["draws"][tag]["scores"][arm]
            if stored["formula"] != alternatives["declared"]["model"]["formula"]:
                raise ValueError("Changed original equation")
            digest = content_hash(trial)
            if digest not in cache:
                cache[digest] = fit.rollout(
                    trial["model"], rows, source["box"]["scale"]
                )[0]
            scores[arm] = {
                "reversed": cache[digest],
                "declared": stored["fresh"],
                "training_reversed": trial["training"],
                "training_declared": stored["training"],
            }
        results[tag] = scores
    return results


def summarize(values: dict) -> dict:
    """Report the original and changed order, never pick the better order."""
    result = {}
    for arm in menus.METHODS:
        items = [r[arm] for k in values.values() for r in k.values()]
        result[arm] = {
            "reversed": fmean(v["reversed"] for v in items),
            "declared": fmean(v["declared"] for v in items),
            "changed_training": sum(
                abs(v["training_reversed"] - v["training_declared"]) > fit.MARGIN
                for v in items
            ),
            "changed_forecasts": sum(
                abs(v["reversed"] - v["declared"]) > fit.MARGIN for v in items
            ),
            "trials": len(items),
        }
    return result


def evaluate(root: Path) -> dict:
    trained, choices = binding_order.load(root)
    primary, records = assess.load(root)
    _, sources = study.read(root / "prompts", replies=False)
    folder = root / "order-results"
    with _lock(folder):
        pin = sealed_write(
            folder / "plan.json",
            {
                "training": trained["artifact_sha256"],
                "primary": primary["artifact_sha256"],
                "code": content_hash(Path(__file__).read_text()),
                "synthetic_only": True,
            },
        )["artifact_sha256"]
        values = {}
        for i in range(len(records)):
            key = study.case(i)
            values[key] = locks.stage(
                folder,
                key,
                content_hash([pin, key]),
                partial(_audit, i, sources[key], choices[key], records[key]),
            )
        return sealed_write(
            folder / "summary.json",
            {"plan": pin, "values": values, "results": summarize(values)},
        )


def load(root: Path, primary: dict) -> dict:
    folder = root / "order-results"
    plan = sealed_read(folder / "plan.json")
    summary = sealed_read(folder / "summary.json")
    if (
        plan["primary"] != primary["artifact_sha256"]
        or plan["training"] != binding_order.load(root)[0]["artifact_sha256"]
        or plan["code"] != content_hash(Path(__file__).read_text())
        or summary["plan"] != plan["artifact_sha256"]
        or set(summary["values"]) != set(primary["cases"])
        or summarize(summary["values"]) != summary["results"]
    ):
        raise ValueError("Stale order comparison")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary = evaluate(args.root)
    print(summary["artifact_sha256"], summary["results"])
