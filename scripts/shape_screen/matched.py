"""Would the screen request extra families before seeing any offered shapes?"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.curve_families import positive, prepare, run, search
from scripts.graph_release import locks

from . import choice, probes


def plan(root: Path, source: Path) -> dict:
    """Commit the diagnostic using only the original parent snapshots."""
    index = prepare.check(source)
    fixtures = sealed_read(source / "blind/index.json")
    with _lock(root):
        pin = locks.pin(
            root,
            {
                "cases": index["artifact_sha256"],
                "synthetic": fixtures["artifact_sha256"],
            },
            {
                "underlying": run.identity(),
                "local": {
                    p.name: content_hash(p.read_text())
                    for p in map(
                        Path,
                        [__file__, probes.__file__, choice.__file__, positive.__file__],
                    )
                },
            },
        )
        decisions = {}
        for row in index["tasks"].values():
            if "label" in row:
                box = prepare.snapshot(source, row)
                tag = row["label"]
                decisions[tag] = locks.stage(
                    root, tag, pin, partial(probes.scalar, box)
                )
        for name in positive.TRUTHS:
            box = positive.make(name)
            if content_hash(box) != fixtures["tasks"][name]["training"]:
                raise ValueError("Unmatched synthetic fixture")
            decisions[name] = locks.stage(root, name, pin, partial(probes.scalar, box))
        return sealed_write(
            root / "decisions.json", {"plan": pin, "choices": decisions}
        )


def compare(root: Path, source: Path, selection: dict) -> dict:
    """Score a fixed offline alternative after the decisions are sealed."""
    if sealed_read(root / "decisions.json") != selection:
        raise ValueError("Changed decision")
    control = sealed_read(source / "controls/summary.json")
    plan = sealed_read(source / "controls/plan.json")
    positive_ref = sealed_read(source / "known/summary.json")
    if (
        plan["code"] != run.identity()
        or plan["config"]["index"] != prepare.check(source)["artifact_sha256"]
        or plan["artifact_sha256"] != control["plan"]
        or tuple(plan["config"]["policies"]) != search.CONTROL
        or set(selection["choices"]) != set(control["cases"]) | set(positive.TRUTHS)
    ):
        raise ValueError("Unmatched control fits")
    result = {}
    for tag, decision in selection["choices"].items():
        if tag in positive.TRUTHS:
            arms = positive_ref["cases"][tag]
            result[tag] = {
                "action": decision["action"],
                "starter_new_simulated": arms["small"]["fresh"],
                "supplied_new_simulated": arms["supplied"]["fresh"],
            }
            continue
        row = control["cases"][tag]
        scores = {k: v["nmse"] for k, v in row["arms"].items()}
        if abs(decision["comparisons"]["keep"]["mean"] - row["initial"]) > 1e-5:
            raise ValueError("Unexpected parent error at the diagnostic resolution")
        scores["parent"] = row["initial"]
        route = {
            "keep": "parent",
            "refit": "refit",
            "starter": "small",
            "ask": "three_shapes",
        }
        result[tag] = {
            "action": decision["action"],
            "switched": scores[route[decision["action"]]],
            "small_or_extra": scores[
                "three_shapes" if decision["action"] == "ask" else "small"
            ],
            "observed_gain": scores["small"] - scores["three_shapes"],
            **scores,
        }
    with _lock(root):
        return sealed_write(
            root / "comparison.json",
            {
                "choices": selection["artifact_sha256"],
                "controls": control["artifact_sha256"],
                "synthetic": positive_ref["artifact_sha256"],
                "rows": result,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    args = cli.parse_args()
    frozen = plan(args.root, args.source)
    for tag, rec in frozen["choices"].items():
        print(tag, rec["action"], [q["mean"] for q in rec["comparisons"].values()])
    print(compare(args.root, args.source, frozen)["artifact_sha256"])
