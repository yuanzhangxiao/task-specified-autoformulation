"""Recover causally available stopping points on the registered training path."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.protected_rehearsal import predict

from . import archives, design


def stop(arm: str, decision: dict) -> tuple:
    """Return rule, graph, expected report and work incurred through this stop."""
    if arm not in {"parent", "coefficients", "equations", "no_route", "frozen"}:
        raise ValueError("Unknown stop")
    graph = decision["original_graph"]
    q = decision["result"]
    if not q:
        return None, graph, None, [], False, decision["reason"]
    prefix = decision["prefix"]
    steps = prefix["slots"]
    if arm in ("parent", "coefficients"):
        key = "parent" if arm == "parent" else "refit"
        keep = (
            [r for r in steps if r["tag"].startswith("refit")] if key == "refit" else []
        )
        report = prefix["stages"][key]["review"]["report"]
        return predict.rule(prefix, key), graph, report, keep, True, key
    if arm == "equations":
        return q["start_rule"], graph, q["start_report"], steps, True, "before_focus"
    focused = [r for r in q["slots"] if r["tag"].startswith("focused")]
    edits = [r for r in q["slots"] if r["tag"].startswith("route")]
    if focused + edits != q["slots"]:
        raise ValueError("Unexpected response stage order")
    if arm == "no_route":
        if edits:
            return (
                q["start_rule"],
                graph,
                q["start_report"],
                steps + focused,
                True,
                "before_graph_search",
            )
        if q["rule"].get("route"):
            raise ValueError("Graph change without an attempted route")
    return (
        q["rule"],
        q["graph"],
        q["report"],
        steps + q["slots"],
        arm == "frozen",
        q["recovery"]["outcome"],
    )


def _one(root: Path, dest: Path, name: str, info: dict, pins: dict):
    _, source, initial = design.case(root, name, info)
    results = {}
    for arm, pin in pins.items():
        rule, graph, report, slots, eligible, why = stop(arm, source)
        account = archives.effort(source, rule, slots, eligible, why)
        if (
            arm == "frozen"
            and source["result"]
            and (
                account["by_stage"] != source["result"]["effort"]
                or rule != initial["primary"]
            )
        ):
            raise ValueError("The full decision differs from the registered policy")
        results[arm] = archives.store(
            root,
            dest / arm,
            pin,
            info["spec"],
            initial,
            rule,
            graph,
            report,
            account,
            {"stop": arm},
        )
    print("recovered", info["ref"]["public"][:10], flush=True)
    return results


def run_stops(root: Path, dest: Path, workers: int) -> None:
    primary = design.method()
    roster = design.roster(root, primary)
    arms = ["frozen", *design.controls()["replay"]]
    with ExitStack() as stack:
        pins = {}
        for arm in arms:
            directory = dest / arm
            stack.enter_context(_lock(directory))
            pins[arm] = locks.pin(
                directory,
                design.experiment(primary, arm),
                design.sources("archives", "stops"),
            )
        saved = execute(
            _one, {n: (root, dest, n, a, pins) for n, a in roster.items()}, workers
        )
        for arm in arms:
            observations = {n: data[arm] for n, data in saved.items()}
            summary = archives.finish(dest / arm, pins[arm], arm, observations)
            print(arm, summary["totals"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=design.ROOT)
    parser.add_argument("--dest", type=Path, default=design.OUTPUT / "controls")
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    run_stops(a.root, a.dest, a.workers)
