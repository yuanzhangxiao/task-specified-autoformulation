"""Seal all requested numerical rollouts before any forecast error is computed."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_release import locks, release

from . import fit, issue


def identity() -> dict:
    return {
        "predict": issue.identity(),
        "batch": content_hash(Path(__file__).read_text()),
    }


def requests(rows: list[dict], omit: list[str]) -> dict:
    """Only event IDs, measured starts and public designs can cross this boundary."""
    events = {r["trajectory_id"]: inputs(r) for r in rows if r["trajectory_id"] in omit}
    if sorted(events) != sorted(omit):
        raise ValueError("Missing or duplicate request")
    return events


def _job(
    root: Path,
    base: Path,
    numerical: Path,
    key: str,
    digest: str,
    events: dict,
    plan: str,
) -> tuple:
    """Give the worker input designs and only its own fitting complement."""
    with _lock(root):
        context = issue.context(numerical, base, digest)
        source = context["fit"]["parent"]
        pin = locks.pin(
            root,
            {"panel": plan, "decision": digest, "design": content_hash(events)},
            identity(),
        )
        if events:
            result = locks.stage(
                root,
                "predictions",
                pin,
                lambda: issue.predict(context, [events[k] for k in sorted(events)]),
            )
            if (
                result["recommendation"] != digest
                or result["scientific_review"] != context["fit"]["scientific_review"]
                or result["scientific_report"] != context["fit"]["scientific_report"]
                or [r["design"] for r in result["forecasts"]]
                != [content_hash(events[k]) for k in sorted(events)]
            ):
                raise ValueError("Different scientific decision, fit or request")
            outputs = content_hash(result)
        else:
            outputs = None
        item = sealed_write(
            root / "receipt.json",
            {
                "plan": pin,
                "key": key,
                "parent": source,
                "decision": digest,
                "events": sorted(events),
                "outputs": outputs,
            },
        )
    return key, item["artifact_sha256"]


def run(
    root: Path, base: Path, numerical: Path, paths: list[Path], workers: int = 1
) -> dict:
    """Account for every request, including historical refusals."""
    if workers < 1:
        raise ValueError("Use at least one foreground worker")
    with _lock(root):
        roster = fit.verify(numerical, base, paths)
        folds = parents.manifest(paths)
        jobs = {}
        for p in paths:
            _, rows = release.packet(p)
            for k, v in folds[p.name].items():
                jobs[p.name + "/" + k] = requests(rows, v["omit"])
        code = identity()
        config = {
            "decisions": roster["artifact_sha256"],
            "requests": content_hash(jobs),
        }
        pin = locks.pin(root, config, code)
        locked = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = [
                pool.submit(_job, root / k, base / k, numerical / k, k, d, jobs[k], pin)
                for k, d in sorted(roster["records"].items())
            ]
            for i, job in enumerate(as_completed(pending), 1):
                k, h = job.result()
                locked[k] = h
                if i % 10 == 0:
                    print(f"{i}/{len(pending)} decisions bound", flush=True)
        if (
            identity() != code
            or set(locked) != set(jobs)
            or fit.verify(numerical, base, paths) != roster
        ):
            raise ValueError("Missing or changed decisions")
        return sealed_write(
            root / "locked.json",
            {"plan": pin, "records": locked, "requested": sum(map(len, jobs.values()))},
        )


def verify(root: Path, base: Path, numerical: Path, paths: list[Path]) -> dict:
    """Check all identities, event partitions and predictions before scoring."""
    locked = sealed_read(root / "locked.json")
    pin = sealed_read(root / "plan.json")
    roster = fit.verify(numerical, base, paths)
    folds = parents.manifest(paths)
    if (
        pin["artifact_sha256"] != locked["plan"]
        or locked["records"].keys() != roster["records"].keys()
        or pin["code"] != identity()
        or pin["config"]["decisions"] != roster["artifact_sha256"]
    ):
        raise ValueError("Unverified prediction panel")
    jobs = {}
    for path in paths:
        _, rows = release.packet(path)
        for k, v in folds[path.name].items():
            key = path.name + "/" + k
            e = jobs[key] = requests(rows, v["omit"])
            r = sealed_read(root / key / "receipt.json")
            plan = sealed_read(root / key / "plan.json")
            digest = roster["records"][key]
            if (
                r["artifact_sha256"] != locked["records"][key]
                or r["events"] != sorted(e)
                or r["decision"] != digest
                or r["key"] != key
                or r["plan"] != plan["artifact_sha256"]
                or plan["code"] != pin["code"]
                or plan["config"]
                != {
                    "panel": locked["plan"],
                    "decision": digest,
                    "design": content_hash(e),
                }
            ):
                raise ValueError("Unexpected event design or fit receipt")
            saved = sealed_read(numerical / key / "recommendation.json")
            parent = sealed_read(base / key / "study/result.json")
            old = sealed_read(base / key / "study/basis/public/report.json")
            if (
                saved["artifact_sha256"] != digest
                or saved["public"] != v["public"]
                or parent["artifact_sha256"] != r["parent"]
                or saved["parent"] != r["parent"]
                or old["artifact_sha256"] != parent["disclosure"]
                or saved["scientific_report"] != old["artifact_sha256"]
                or saved["scientific_review"] != old["scientific_review"]
            ):
                raise ValueError("Changed scientific decision")
            if e:
                raw = sealed_read(root / key / "predictions.json")
                preds = raw["value"]
                if (
                    raw["plan"] != r["plan"]
                    or content_hash(preds) != r["outputs"]
                    or preds["recommendation"] != digest
                    or preds["scientific_review"] != old["scientific_review"]
                    or preds["scientific_report"] != old["artifact_sha256"]
                    or [p["design"] for p in preds["forecasts"]]
                    != [content_hash(e[j]) for j in sorted(e)]
                ):
                    raise ValueError("Different model, assessment or event predicted")
            elif r["outputs"] is not None:
                raise ValueError(
                    "All-training model cannot predict omitted samples here"
                )
    if pin["config"]["requests"] != content_hash(jobs) or locked["requested"] != sum(
        map(len, jobs.values())
    ):
        raise ValueError("Changed forecast universe")
    return locked


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--numerical", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("public", type=Path, nargs="+")
    return cli


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--workers", type=int, default=1)
    a = parser.parse_args()
    print(run(a.root, a.base, a.numerical, a.public, a.workers)["artifact_sha256"])
