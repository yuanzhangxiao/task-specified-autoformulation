"""Numerical control. Re-evaluate fixed response-window endpoints on fine meshes."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import stdev

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks
from scripts.readout_mesh import resolution
from scripts.response_windows import refit, study


def evaluate(data, pairs, p):
    """Require convergence of both the hidden histories and the readout."""
    audit = resolution.assess("cycle", data, p)
    predictions = [resolution.verify("cycle", event, p)[0] for event in data]
    errors = [
        float(np.mean((f - e.y[1:]) ** 2))
        for f, e in zip(predictions, data, strict=True)
    ]
    return {
        "level": audit["training_nmse"],
        "stress": audit["selection"],
        "events": errors,
        "sem": stdev(errors) / len(errors) ** 0.5,
        **pairs.describe(np.concatenate(predictions)),
    }, audit


def repeat(rows, record, raw):
    old = record["trials"]["parent"]["model"]
    data, _ = refit.loop.phase._oriented(refit.loop.prepare(rows)[-1])
    pairs = refit.build([refit.Aligned(e.t, e.u, e.y) for e in data])
    if record["pairs"] != pairs.links:
        raise ValueError("Matching intervention design changed")
    before, _ = evaluate(data, pairs, refit.parameter_point(old))
    options = dict.fromkeys(record["choices"], "parent")
    trials = {"parent": {"model": old, "report": before}}
    failures = {}
    for name, fit in sorted(raw.items()):
        if "failure" in fit:
            failures[name] = fit["failure"]
            continue
        arm = fit["arm"]
        try:
            detail, audit = evaluate(data, pairs, np.array(fit["point"]))
        except (ValueError, ArithmeticError) as exc:
            failures[name] = str(exc)
            continue
        test = refit.judge_one(before, detail, arm, fit["weight"])
        model = refit._update(old, detail, fit, audit, record["work"][arm])
        trials[name] = {"model": model, "report": detail, "decision": test}
        options["raw_" + arm] = name
        current = options[arm]
        if test["accept"] and (
            current == "parent" or test["loss"] < trials[current]["decision"]["loss"]
        ):
            options[arm] = name
    return {
        "trials": trials,
        "choices": options,
        "failures": failures,
        "previously_failed": sorted(record["failures"]),
        "assessment": "unresolved",
    }


def _work(root, source, plan, link, tmp, key, rows):
    prior = sealed_read(source / key / "result.json")
    record = prior["value"]
    old = record["trials"]["parent"]["model"]
    tag = content_hash([link, key, rows, old])
    if tag != prior["plan"] or content_hash(record) != tmp:
        raise ValueError("Changed fitting decision")
    raw = {}
    for arm in refit.ARMS:
        if not record["work"][arm] and not any(
            k.startswith(arm + "-") for k in record["failures"]
        ):
            continue
        for grid, _ in refit.STAGES:
            name = f"{arm}-{grid}"
            result = sealed_read(source / key / (name + ".json"))
            if result["plan"] != content_hash([tag, name]):
                raise ValueError("Unverified optimizer endpoint")
            raw[name] = result["value"]
            if "failure" in raw[name]:
                break
    with _lock(root / key):
        signature = content_hash([plan, key, tag, tmp, raw])
        actual = locks.stage(
            root / key, "result", signature, lambda: repeat(rows, record, raw)
        )
        return key, content_hash(actual)


def run(root, source, paths, workers):
    for path in [source, *paths]:
        if path.resolve().is_relative_to(
            root.resolve()
        ) or root.resolve().is_relative_to(path.resolve()):
            raise ValueError("Need separate output folders")

    def identity():
        return {
            "base": study.identity(),
            "repeat": content_hash(Path(__file__).read_text()),
            "verification": content_hash(Path(resolution.__file__).read_text()),
        }

    with _lock(root):
        code = identity()
        plan = sealed_read(source / "plan.json")
        lock = sealed_read(source / "decisions.json")
        manifest = study.parents.manifest(paths)
        if (
            plan["code"] != study.identity()
            or plan["artifact_sha256"] != lock["plan"]
            or plan["config"]["public"] != manifest
        ):
            raise ValueError("Incompatible optimizer panel")
        pin = locks.pin(root, {"decisions": lock["artifact_sha256"]}, code)
        tasks = []
        for p in sorted(paths):
            for fold, info in sorted(manifest[p.name].items()):
                key = p.name + "/" + fold
                tasks.append(
                    (
                        root,
                        source,
                        pin,
                        lock["plan"],
                        lock["records"][key],
                        key,
                        study.parents.complement(p, info)[1],
                    )
                )
        records = study._execute(workers, _work, tasks)
        frozen = sealed_write(
            root / "decisions.json", {"plan": pin, "records": records}
        )
        print("locked", frozen["artifact_sha256"], flush=True)
        calls = [
            (root, name, records[name], frozen["artifact_sha256"], req)
            for name, _, _, req in study.roster.jobs(paths)
        ]
        issued = study._execute(workers, study._issue, calls)
        if (
            records.keys() != issued.keys()
            or code != identity()
            or study.parents.manifest(paths) != manifest
        ):
            raise ValueError("Incomplete replay or different inputs")
        final = sealed_write(
            root / "forecasts.json",
            {"fits": frozen["artifact_sha256"], "records": issued},
        )
        print("issued", final["artifact_sha256"], flush=True)
        return sealed_write(
            root / "scores.json", study.score(root, paths, frozen, final)
        )


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--root", type=Path, required=True)
    command.add_argument("--source", type=Path, required=True)
    command.add_argument("--workers", type=int, default=1)
    command.add_argument("paths", nargs="+", type=Path)
    args = command.parse_args()
    print(run(args.root, args.source, args.paths, args.workers)["artifact_sha256"])
