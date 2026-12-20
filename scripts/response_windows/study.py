"""Replay after response-window refinements of every eligible signed feedback fit."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean, median

import numpy as np

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import study as roster
from scripts.cross_response import parents
from scripts.graph_findings import replay
from scripts.graph_release import locks, release
from scripts.orion_cycles import panel
from scripts.peak_envelope.study import _execute

from . import refit


def identity():
    return {
        "loop": refit.loop.identity(),
        "scoring": {
            p.__name__: content_hash(Path(p.__file__).read_text())
            for p in [roster, replay, panel, parents, release]
        },
        "code": {
            p.name: content_hash(p.read_text())
            for p in Path(__file__).parent.glob("*.py")
        },
    }


def _work(root, pin, label, rows, model):
    dest = root / label
    with _lock(dest):
        key = content_hash([pin, label, rows, model])

        def step(name, fn):
            return locks.stage(dest, name, content_hash([key, name]), fn)

        d = locks.stage(dest, "result", key, lambda: refit.compare(rows, model, step))
        return label, content_hash(d)


def predict(d, requests):
    """Stop on a verification failure so no such run is reported as complete."""
    predictions = {}
    worst = 0.0
    for name in sorted(set(d["choices"].values())):
        model = d["trials"][name]["model"]
        predictions[name] = {}
        for event, task in requests.items():
            p = refit.loop.predict(model, task)
            other = replay.loop(model, task, inhibitor=True)
            scale = {model["target"]: model["scales"]["output"]}
            gap = max(replay.difference(p, other, scale).values())
            if gap > 1e-3:
                raise ValueError("Independent numerical replay disagreement")
            worst = max(worst, gap)
            predictions[name][event] = p
    return {"curves": predictions, "choices": d["choices"], "gap": worst}


def _issue(root, label, stamp, plan, requests):
    dest = root / label
    with _lock(dest):
        d = sealed_read(dest / "result.json")["value"]
        if content_hash(d) != stamp:
            raise ValueError("Changed fitted graph")
        token = content_hash([plan, label, stamp, requests])
        issued = locks.stage(dest, "issued", token, lambda: predict(d, requests))
        return label, content_hash(issued)


def score(root, paths, frozen, issued):
    all_packets = {}
    worst = 0.0
    for p in paths:
        rows = release.packet(p)[1]
        by = {r["trajectory_id"]: r for r in rows}
        scores = {"full": {}, "omitted": {}}
        for key, fold in parents.manifest([p])[p.name].items():
            label = p.name + "/" + key
            fit = sealed_read(root / label / "result.json")["value"]
            inference = sealed_read(root / label / "issued.json")["value"]
            if (
                content_hash(fit) != frozen["records"][label]
                or content_hash(inference) != issued["records"][label]
                or inference["choices"] != fit["choices"]
            ):
                raise ValueError("Fit or forecast digest changed")
            worst = max(worst, inference["gap"])
            model = fit["trials"]["parent"]["model"]
            y = model["target"]
            sd = model["scales"]["output"]
            group = scores["full" if key == "full" else "omitted"]
            expected = set(fold["omit"] or by)
            if (
                any(set(per) != expected for per in inference["curves"].values())
                or set(group) & expected
            ):
                raise ValueError("Incomplete or overlapping requests")
            for i in sorted(expected):
                actual = np.array(by[i]["targets"][y])

                def nmse(v, p=actual, scale=sd):
                    f = np.array(v)
                    if p.shape != f.shape or f[0] != p[0] or not np.isfinite(f).all():
                        raise ValueError("Bad trajectory")
                    return float(np.mean(((p[1:] - f[1:]) / scale) ** 2))

                group[i] = {
                    "fold": key,
                    "nmse": {
                        arm: nmse(inference["curves"][name][i][y])
                        for arm, name in fit["choices"].items()
                    },
                }
        for bucket, records in scores.items():
            if records.keys() != by.keys():
                raise ValueError("Incomplete coverage")
            methods = next(iter(records.values()))["nmse"]
            metrics = {}
            for arm in methods:
                values = [q["nmse"][arm] for q in records.values()]
                metrics[arm] = {
                    "mean": fmean(values),
                    "median": median(values),
                    "worst": max(values),
                    "better": sum(
                        q["nmse"][arm] < q["nmse"]["parent"] for q in records.values()
                    ),
                    "worse": sum(
                        q["nmse"][arm] > q["nmse"]["parent"] for q in records.values()
                    ),
                }
            scores[bucket] = {"metrics": metrics, "events": records}
        all_packets[p.name] = scores
    return {
        "issued": issued["artifact_sha256"],
        "max_gap": worst,
        "by_packet": all_packets,
    }


def run(root, source, paths, workers):
    if root.resolve().is_relative_to(
        source.resolve()
    ) or source.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use a fresh results root")
    if not paths or any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in paths
    ):
        raise ValueError("Missing public set or overlapping paths")
    with _lock(root):
        code = identity()
        manifest, base, tag = panel._load(source, paths)
        pin = locks.pin(root, {"source": tag, "public": manifest}, code)
        jobs = []
        for p in sorted(paths):
            for key, fold in sorted(manifest[p.name].items()):
                old = base[p.name][key]["models"]["stable"]
                if "failure" in old:
                    raise ValueError("Requires a successfully fitted four-state loop")
                jobs.append(
                    (root, pin, p.name + "/" + key, parents.complement(p, fold)[1], old)
                )
        decisions = _execute(workers, _work, jobs)
        lock = sealed_write(
            root / "decisions.json", {"plan": pin, "records": decisions}
        )
        print("locked", lock["artifact_sha256"], flush=True)
        work = [
            (root, name, decisions[name], lock["artifact_sha256"], requests)
            for name, _, _, requests in roster.jobs(paths)
        ]
        issued = _execute(workers, _issue, work)
        if (
            decisions.keys() != issued.keys()
            or panel._load(source, paths)[2] != tag
            or identity() != code
        ):
            raise ValueError("Incomplete or changed study")
        saved = sealed_write(
            root / "forecasts.json",
            {"fits": lock["artifact_sha256"], "records": issued},
        )
        print("issued", saved["artifact_sha256"], flush=True)
        return sealed_write(root / "scores.json", score(root, paths, lock, saved))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", nargs="+", type=Path)
    args = cli.parse_args()
    print(run(args.root, args.source, args.paths, args.workers)["artifact_sha256"])
