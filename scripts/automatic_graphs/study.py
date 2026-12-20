"""Independent panel from public training packets, before any scoring."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.forecast_all import batch
from scripts.graph_release import locks, release

from . import pipeline


def identity():
    return {
        "fit": pipeline.identity(),
        "files": {
            Path(p).name: content_hash(Path(p).read_text())
            for p in (batch.__file__, parents.__file__, __file__)
        },
    }


def _job(root: Path, job: tuple, pin: str):
    key, text, train, requests = job
    with _lock(root):
        export = pipeline.fit(root / "fit", text, train)
        link = {
            "plan": pin,
            "model": export["artifact_sha256"],
            "requests": content_hash(requests),
        }
        scope = content_hash(link)
        values = locks.stage(
            root, "predictions", scope, lambda: pipeline.issue_all(export, requests)
        )
        part = sealed_write(
            root / "record.json",
            {
                **link,
                "key": key,
                "status": export["status"],
                "forecasts": content_hash(values),
            },
        )
    return key, part["artifact_sha256"], export["status"]


def jobs(paths: list[Path]):
    manifest = parents.manifest(paths)
    for path in sorted(paths):
        text, rows = release.packet(path)
        for name, fold in sorted(manifest[path.name].items()):
            key = path.name + "/" + name
            train = [r for r in rows if r["trajectory_id"] not in fold["omit"]]
            if content_hash([text, train]) != fold["public"]:
                raise ValueError("Complement changed")
            requests = (
                batch.requests(rows, fold["omit"])
                if name != "full"
                else {r["trajectory_id"]: inputs(r) for r in train}
            )
            yield key, text, train, requests


def run(root: Path, paths: list[Path], workers: int):
    if workers < 1 or any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in paths
    ):
        raise ValueError("Need separate folders and positive workers")
    with _lock(root):
        method = identity()
        roster = parents.manifest(paths)
        pin = locks.pin(root, {"roster": roster}, method)
        parts = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(_job, root / job[0], job, pin) for job in jobs(paths)]
            for i, f in enumerate(as_completed(tasks), 1):
                key, digest, status = f.result()
                parts[key] = digest
                if status != "unsupported" or i % 20 == 0:
                    print(f"{i}/{len(tasks)} {status} {key}", flush=True)
        if method != identity() or parents.manifest(paths) != roster:
            raise ValueError("Changed inputs or implementation")
        return sealed_write(root / "locked.json", {"plan": pin, "records": parts})


def verify(root: Path, paths: list[Path]):
    lock = sealed_read(root / "locked.json")
    pin = sealed_read(root / "plan.json")
    if (
        pin["artifact_sha256"] != lock["plan"]
        or pin["code"] != identity()
        or pin["config"] != {"roster": parents.manifest(paths)}
        or not pin["training_only"]
    ):
        raise ValueError("Different panel inputs or method")
    found = {}
    for key, text, train, requests in jobs(paths):
        base = root / key
        record = sealed_read(base / "record.json")
        model = sealed_read(base / "fit/export.json")
        curves = sealed_read(base / "predictions.json")
        pipeline.check(model)
        link = {
            "plan": lock["plan"],
            "model": model["artifact_sha256"],
            "requests": content_hash(requests),
        }
        if (
            not link.items() <= record.items()
            or record["key"] != key
            or record["status"] != model["status"]
            or model["training"] != content_hash([text, train])
            or curves["plan"] != content_hash(link)
            or content_hash(curves["value"]) != record["forecasts"]
            or curves["value"].keys() != model.get("models", {}).keys()
            or any(set(v) != set(requests) for v in curves["value"].values())
        ):
            raise ValueError("Misaligned fit or prediction")
        found[key] = record["artifact_sha256"]
    if found != lock["records"]:
        raise ValueError("Incomplete predictions")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    run(args.root, args.paths, args.workers)
    print(verify(args.root, args.paths)["artifact_sha256"])


if __name__ == "__main__":
    main()
