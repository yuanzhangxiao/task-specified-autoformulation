"""Check the chosen equation against every legal site, with one new gain.

This is a local diagnostic. No entry replaces a registered forecast.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.curve_families import run as families
from scripts.curve_families import search
from scripts.graph_release import locks

from . import assemble, bindings, diagnose, flow, kernels, suite


def trial(law, i, report, rows, folder, key):
    """Give each candidate location the same chance, regardless of its action."""
    panel = report["screens"][-1]
    n = panel["parts"]
    if n > 32:
        return {"status": "insufficient resolution"}
    sd = np.array([diagnose._scales(rows)[k] for k in law.targets])
    obs = diagnose.arrays([v["targets"] for v in rows], law.targets)
    base, levels, _ = flow.simulate(law, n, theta=np.zeros(len(law.free)))
    fine = flow.simulate(law, 2 * n, theta=np.zeros(len(law.free)))[0]
    if diagnose.gap(base, fine, sd) > 1e-5:
        return {"status": "parent changed on finer mesh"}
    scales = flow.slots(law, levels)
    site = law.ports[i]
    record = panel["ports"][i]
    if (
        site.name != record["name"]
        or [k for k in site.sources if k in scales] != record["varying"]
    ):
        raise ValueError("Graph changed")
    if not record["varying"]:
        return {"status": "constant arguments"}

    def check(shapes):
        try:
            return bindings.check_one(law, n, i, scales, shapes, obs, sd, base)
        except ArithmeticError as err:
            return {"status": str(err)}

    result = {
        "status": "checked",
        "parent": diagnose._mse(fine, obs, sd),
        "scales": {k: scales[k] for k in record["varying"]},
    }
    for tag, shapes in (("simple", search.SEED), ("extra", search.CURVES)):
        result[tag] = locks.stage(
            folder, f"directions-{i}-{tag}", key, lambda shapes=shapes: check(shapes)
        )
    return result


def _one(job):
    root, source, public, archive, name, ref, summary, pin = job
    tag = ref["public"]
    item = sealed_read(archive / tag / "report.json")
    if summary["public"] != tag or item["artifact_sha256"] != summary["digest"]:
        raise ValueError("Unmatched earlier screen")
    report = item["value"]
    if report["action"] == "defer":
        return name, {"status": "defer"}
    parent, rows, _ = assemble.load(source, public, name, ref)
    law = kernels.load(parent, [inputs(r) for r in rows])
    key = content_hash([pin, ref, summary])
    folder = root / tag
    with _lock(folder):

        def work():
            slots = {}
            for i, site in enumerate(law.ports):
                slots[site.name] = trial(law, i, report, rows, folder, key)
            return {
                "status": "complete",
                "sites": slots,
                "action": report["action"],
                "locations": report["locations"],
                "floor": report["screens"][-1]["floor"],
            }

        out = locks.stage(folder, "comparison", key, work)
    print(name, len(out["sites"]), flush=True)
    return name, out


def identity():
    return {
        "screen": suite.identity(),
        "families": families.identity(),
        "files": {
            Path(p).name: content_hash(Path(p).read_text())
            for p in (__file__, bindings.__file__)
        },
    }


def study(root, source, public, archive, workers=1):
    parents = assemble.index(source)
    plan = sealed_read(archive / "plan.json")
    decisions = sealed_read(archive / "summary.json")
    if (
        plan["code"] != suite.identity()
        or plan["artifact_sha256"] != decisions["plan"]
        or plan["config"]["parents"] != parents["artifact_sha256"]
        or not plan["training_only"]
        or set(parents["tasks"]) != set(decisions["tasks"])
    ):
        raise ValueError("Decisions have different inputs")
    with _lock(root):
        code = identity()
        pin = locks.pin(root, {"screen": decisions["artifact_sha256"]}, code)
        jobs = [
            (root, source, public, archive, name, ref, decisions["tasks"][name], pin)
            for name, ref in parents["tasks"].items()
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            reports = dict(pool.map(_one, jobs))
        if code != identity():
            raise ValueError("Implementation changed during comparison")
        return sealed_write(root / "summary.json", {"plan": pin, "tasks": reports})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "source", "public", "archive"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    print(
        study(args.root, args.source, args.public, args.archive, args.workers)[
            "artifact_sha256"
        ]
    )
