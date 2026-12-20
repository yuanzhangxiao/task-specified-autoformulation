"""Run the unchanged public constructor with only input-group complements."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.graph_choice import policy
from scripts.graph_release import locks, release

from . import groups


def identity():
    return {
        "policy": policy.identity(),
        "files": {
            str(p.name): content_hash(p.read_text())
            for p in [
                Path(__file__),
                Path(groups.__file__),
                Path(release.__file__),
                Path(parents.__file__),
            ]
        },
    }


def plan(root, paths, count):
    """Read the split design before providing any rows to fitting."""
    if (
        not paths
        or len(paths) != len({p.name for p in paths})
        or count < 2
        or any(
            root.resolve().is_relative_to(p.resolve())
            or p.resolve().is_relative_to(root.resolve())
            for p in paths
        )
    ):
        raise ValueError("Provide distinct packets and separate roots")
    plans = {}
    for path in sorted(paths):
        text, rows = release.packet(path)
        design = groups.group(
            [{k: r[k] for k in ("time", "inputs", "trajectory_id")} for r in rows],
            count,
        )
        if sorted(x for f in design["folds"] for x in f) != sorted(
            e["trajectory_id"] for e in rows
        ):
            raise ValueError("Invalid partition")
        spec = {}
        for i, omit in enumerate(design["folds"]):
            fit = sorted(
                (r for r in rows if r["trajectory_id"] not in omit),
                key=lambda r: r["trajectory_id"],
            )
            if len(fit) < 2:
                raise ValueError("Fewer than two fitting events")
            spec["group-" + str(i)] = {
                "omit": omit,
                "public": content_hash([text, fit]),
            }
        plans[path.name] = {"design": design, "parts": spec}
    return locks.pin(root, {"count": count, "tasks": plans}, identity()), plans


def complement(path, job):
    text, rows = release.packet(path)
    data = sorted(
        [r for r in rows if r["trajectory_id"] not in job["omit"]],
        key=lambda r: r["trajectory_id"],
    )
    if content_hash([text, data]) != job["public"]:
        raise ValueError("Fitting inputs changed")
    return text, data


def _run(root, tag, path, job):
    start = perf_counter()
    text, rows = complement(path, job)
    answer = policy.train(root / tag, text, rows)
    if answer["public"] != job["public"] or not answer["training_only"]:
        raise ValueError("Wrong fitting subset")
    print(
        "done",
        tag,
        "enter",
        len(rows),
        "elapsed",
        round(perf_counter() - start, 2),
        flush=True,
    )
    return tag, answer["artifact_sha256"]


def execute(worker, jobs, workers):
    if workers < 1:
        raise ValueError("Positive worker count required")
    if workers == 1:
        return dict(worker(*args) for args in jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        handles = [pool.submit(worker, *args) for args in jobs]
        return dict(job.result() for job in as_completed(handles))


def cases(paths, plans):
    # Interleave different tasks. Fit rows contain no held-out observations.
    all_cases = []
    for p in sorted(paths):
        for key, item in sorted(plans[p.name]["parts"].items()):
            all_cases.append((p.name + "/" + key, p, item))
    return sorted(all_cases, key=lambda x: x[0].split("/")[1])


def check(root, plans, stamp):
    lock = sealed_read(root / "selections.json")
    if lock["plan"] != stamp or lock["decisions"].keys() != {
        n + "/" + f for n, d in plans.items() for f in d["parts"]
    }:
        raise ValueError("Incomplete selection set")
    for label, key in lock["decisions"].items():
        name, fold = label.split("/")
        d = sealed_read(root / label / "selection/choice.json")
        if (
            d["artifact_sha256"] != key
            or d["public"] != plans[name]["parts"][fold]["public"]
        ):
            raise ValueError("Unexpected selection record")
    return lock


def run(root, paths, count, workers):
    with _lock(root):
        token, plans = plan(root, paths, count)
        decisions = execute(
            _run, [(root, *job) for job in cases(paths, plans)], workers
        )
        if token != plan(root, paths, count)[0]:
            raise ValueError("Experiment changed")
        sealed_write(root / "selections.json", {"plan": token, "decisions": decisions})
        return check(root, plans, token)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("paths", type=Path, nargs="+")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    print(run(args.root, args.paths, args.groups, args.workers)["artifact_sha256"])
