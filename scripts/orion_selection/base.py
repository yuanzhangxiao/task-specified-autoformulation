"""Locked, reusable from-scratch fits for the original candidates."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import parents
from scripts.forecast_all import reference
from scripts.graph_release import locks, release
from scripts.orion_feedback import model

from . import blocks

PRIMARY = ("additive", "modulated")
POLICY = {
    "training": "Only this subset. Same two feedback solvers and linear reference.",
    "inner": "Three blocked folds grouping identical and reflected schedules. "
    "Each inner fit uses the complement only, including its own scales.",
    "selection": "Minimum unweighted event mean post-start NMSE. "
    "Denominator is the inner fitting population variance. Incomplete = ineligible. "
    "Exact ties use fewer fitted constants. Linear wins numerical route "
    "only with strictly lower error or no qualifying ODE.",
    "expanded": "Independent phase oscillator as additional rival under the same rule. "
    "Primary selection remains separate. No outer loss enters either decision.",
}


def identity() -> dict:
    return model.implementation() | {
        str(k): content_hash((Path(__file__).resolve().parents[2] / k).read_text())
        for k in [
            Path(p).resolve().relative_to(Path(__file__).resolve().parents[2])
            for p in (__file__, blocks.__file__, parents.__file__, release.__file__)
        ]
    }


def slot(root: Path, rows: list[dict]) -> dict:
    with _lock(root):
        code = identity()
        pin = locks.pin(root, {"training": content_hash(rows), "policy": POLICY}, code)

        def build():
            src, target, s, _ = model.prepare(rows)
            scope = {"permitted": {target: [src, target]}}
            try:
                result = model.comparison(rows, checkpoint=root / "feedback")
            except ValueError as exc:
                if (
                    str(exc)
                    != "No qualified feedback structure on this training subset"
                ):
                    raise
                result = {
                    "models": {k: {"failure": str(exc)} for k in PRIMARY},
                    "chosen": None,
                }
            return {
                "models": {**result["models"], "linear": reference.fit(scope, rows)},
                "target": target,
                "sd": s["output"],
                "v1": result["chosen"],
                "training": content_hash(rows),
            }

        data = locks.stage(root, "fit", pin, build)
        if code != identity() or data["training"] != content_hash(rows):
            raise ValueError("Source or training subset changed")
        return data


def jobs(paths: list[Path], root: Path):
    outer = parents.manifest(paths)
    tasks = []
    for path in sorted(paths):
        for name, fold in sorted(outer[path.name].items()):
            text, rows = parents.complement(path, fold)
            scope = reference.roles(text, rows)
            src, target, _, _ = model.prepare(rows)
            if (
                scope["domains"].get(target)
                not in (None, "unrestricted", "unspecified")
                or src not in scope["permitted"][target]
            ):
                raise ValueError("Incompatible command or sign")
            for b, (fit, _) in blocks.subsets(rows).items():
                tasks.append((root / path.name / name / b, fit))
    return outer, tasks


def _worker(job):
    root, fit = job
    start = time.perf_counter()
    slot(root, fit)
    text = "/".join(root.parts[-3:])
    digest = sealed_read(root / "fit.json")["artifact_sha256"]
    print(text, f"{time.perf_counter() - start:.2f}s", flush=True)
    return text, digest


def run(root: Path, paths: list[Path], workers: int) -> dict:
    if workers not in (1, 2, 3):
        raise ValueError("Expected one to three workers")
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in paths
    ):
        raise ValueError("Keep the output outside public packets")
    with _lock(root):
        outer, tasks = jobs(paths, root)
        config = {"outer": outer, "policy": POLICY}
        pin = locks.pin(root, config, identity())
        if workers == 1:
            records = dict(map(_worker, tasks))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                records = dict(pool.map(_worker, tasks))
        if (
            parents.manifest(paths) != outer
            or locks.pin(root, config, identity()) != pin
        ):
            raise ValueError("Changed source or panel")
        return sealed_write(root / "fits.json", {"records": records, "plan": pin})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("public", nargs="+", type=Path)
    args = parser.parse_args()
    print(run(args.root, args.public, args.workers)["artifact_sha256"])
