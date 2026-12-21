"""Recheck nonlinear changes on every nominated typed training model.

No change is promoted here. This diagnoses admissibility before a broader fit.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts import prompt_20b_transport as provider
from scripts.curve_families import run
from scripts.graph_release import locks

from . import (
    assemble,
    bindings,
    coupled,
    diagnose,
    flow,
    kernels,
    locations,
    safeguards,
    suite,
)


def backtrack(box, aliases, site, scales, item, reference, parts, checkpoint):
    """Prefer the smallest replay loss subject to all guards. Keep rejection reasons."""
    attempts = []
    trials = sorted(
        (v for v in item.get("trials", ()) if v["loss"] is not None),
        key=lambda v: v["loss"],
    )
    for j, entry in enumerate(trials):
        if entry["loss"] >= reference["nmse"] - max(1e-12, 1e-9 * reference["nmse"]):
            break
        work = partial(
            safeguards.assess,
            box,
            aliases,
            site,
            scales,
            item | {"best": entry},
            reference,
            parts,
        )
        result = checkpoint(j, work)
        attempts.append(
            {"fraction": entry["fraction"], "loss": entry["loss"], **result}
        )
        if result["status"] == "eligible for refit":
            return {
                "passed": True,
                "attempts": attempts,
                "loss": result["audit"]["nmse"],
            }
    return {"passed": False, "attempts": attempts, "loss": reference["nmse"]}


def _inspect(path, key, law, box, alias, ref, parts, controls, extra):
    result = {}
    for i, site in enumerate(law.ports):
        if site.name not in controls or site.mode not in ("rate", "algebraic"):
            continue
        row = controls[site.name]
        if row["status"] != "checked":
            continue
        if extra is None:
            options = {tag: row[tag] for tag in ("simple", "extra")}
        else:
            if i != extra["port"] or not extra["forms"]:
                continue
            sd = np.array([diagnose._scales(box["rows"])[k] for k in law.targets])
            obs = diagnose.arrays([v["targets"] for v in box["rows"]], law.targets)
            y = flow.simulate(law, parts, theta=np.zeros(len(law.free)))[0]

            if extra["location"] != site.name:
                raise ValueError("Wrong proposed location")
            supplied = partial(
                bindings.check_one,
                law,
                parts,
                i,
                row["scales"],
                tuple(extra["forms"]),
                obs,
                sd,
                y,
            )

            proposal = locks.stage(path, "proposal", key, supplied)
            options = {"proposed": proposal}
        result[site.name] = {}
        for arm, item in options.items():

            def save(j, fn, arm=arm, i=i):
                return locks.stage(path, f"audit-{i}-{arm}-{j}", key, fn)

            tested = backtrack(box, alias, site, row["scales"], item, ref, parts, save)
            result[site.name][arm] = tested | {"binding": item.get("binding")}
    return result


def _one(job):
    root, source, public, archive, name, r, info, summary, extra, pin = job
    record, rows, _ = assemble.load(source, public, name, r)
    if "variables" not in record["equations"]:
        return name, {"status": "other representation"}
    report = sealed_read(archive / r["public"] / "report.json")
    if (
        summary["digest"] != report["artifact_sha256"]
        or info["locations"] != summary["locations"]
    ):
        raise ValueError("Mismatched decision")
    parts = report["value"]["screens"][-1]["parts"]
    law = kernels.load(record, [inputs(row) for row in rows])
    text, _ = assemble.read_public(public / name, r["public"])
    box = safeguards.case(record, rows, text)
    key = content_hash([pin, r, info, extra])
    path = root / r["public"]

    def check():
        parents = [
            item["parent"] for item in info["sites"].values() if "parent" in item
        ]
        if not parents:
            return {"status": "no stable trial"}
        if min(parents) != max(parents):
            raise ValueError("Inconsistent parent scores")
        ref = safeguards.replay(box, box["spec"], parts, parents[0])
        results = _inspect(
            path,
            key,
            law,
            box,
            record["equations"]["symbols"],
            ref,
            parts,
            info["sites"],
            extra,
        )
        return {
            "status": "checked",
            "parent": safeguards.summary(ref),
            "sites": results,
            "nominations": info["locations"],
            "extra": extra,
        }

    with _lock(path):
        result = locks.stage(path, "evaluation", key, check)
    count = sum(
        v["passed"] for arms in result.get("sites", {}).values() for v in arms.values()
    )
    print(name, count, flush=True)
    return name, result


def suggestions(extra, summary, parents):
    """Bind the completed extra calls to the exact preselected equations."""
    index = sealed_read(extra / "index.json")
    plan = sealed_read(extra / "plan.json")
    if (
        index["plan"] != plan["artifact_sha256"]
        or plan["code"] != coupled.identity()
        or plan["config"]["selection"] != summary["artifact_sha256"]
        or index["parents"] != parents["artifact_sha256"]
        or index["requests"] != content_hash(provider._load(extra / "20b"))
        or not plan["training_only"]
    ):
        raise ValueError("Different coupled proposal batch")
    replies = run.suggestions(extra, index)
    return {
        k: replies[v["label"]] | {"port": v["port"], "location": v["location"]}
        for k, v in index["tasks"].items()
        if "label" in v
    }


def identity():
    return {
        "coupled": coupled.identity(),
        "locations": locations.identity(),
        "files": {
            Path(p).name: content_hash(Path(p).read_text())
            for p in (__file__, safeguards.__file__)
        },
    }


def study(root, source, public, archive, trials, extra=None, workers=1):
    parents = assemble.index(source)
    plan = sealed_read(archive / "plan.json")
    summary = sealed_read(archive / "summary.json")
    checks = sealed_read(trials / "summary.json")
    design = sealed_read(trials / "plan.json")
    if (
        plan["code"] != suite.identity()
        or plan["artifact_sha256"] != summary["plan"]
        or plan["config"]["parents"] != parents["artifact_sha256"]
        or not plan["training_only"]
        or design["code"] != locations.identity()
        or checks["plan"] != design["artifact_sha256"]
        or design["config"]["screen"] != summary["artifact_sha256"]
        or not design["training_only"]
        or set(parents["tasks"]) != set(checks["tasks"])
    ):
        raise ValueError("Different graph or numerical controls")
    proposed = suggestions(extra, summary, parents) if extra else {}
    with _lock(root):
        code = identity()
        pin = locks.pin(
            root, {"checks": checks["artifact_sha256"], "proposals": proposed}, code
        )
        jobs = [
            (
                root,
                source,
                public,
                archive,
                name,
                r,
                checks["tasks"][name],
                summary["tasks"][name],
                proposed.get(name),
                pin,
            )
            for name, r in parents["tasks"].items()
            if summary["tasks"][name]["locations"] and (not extra or name in proposed)
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = dict(pool.map(_one, jobs))
        if code != identity() or (
            extra and proposed != suggestions(extra, summary, parents)
        ):
            raise ValueError("Assessment changed during execution")
        return sealed_write(root / "summary.json", {"plan": pin, "tasks": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("root", "source", "public", "archive", "trials"):
        cli.add_argument("--" + opt, type=Path, required=True)
    cli.add_argument("--extra", type=Path)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    print(study(**vars(args))["artifact_sha256"])
