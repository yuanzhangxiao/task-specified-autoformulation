"""Measure the benefit of integrated peak disagreement at fixed fitting cost."""

from __future__ import annotations

import argparse
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts import protected_step
from scripts.peak_envelope import study

from . import choice


def identity() -> dict:
    return {
        "base": study.identity(),
        "score": content_hash(Path(protected_step.__file__).read_text()),
        "code": {
            p.name: content_hash(p.read_text())
            for p in Path(__file__).parent.glob("*.py")
        },
    }


def _fit(dest, parent, rows, pin):
    with _lock(dest):
        return study.locks.stage(
            dest,
            "result",
            content_hash([pin, parent["artifact_sha256"], rows]),
            lambda: choice.compare(parent, rows),
        )


def _worker(out, source, path, fold, name, pin, stamp):
    fitted = sealed_read(source / name / "decision.json")
    if fitted["artifact_sha256"] != stamp or fitted["public"] != fold["public"]:
        raise ValueError("Original fit changed")
    if not fitted["choices"].get("protected"):
        return name, None
    rows = study.parents.complement(path, fold)[1]
    return name, content_hash(_fit(out / name, fitted, rows, pin))


def run(root: Path, source: Path, paths: list[Path], workers: int = 1) -> dict:
    if root.resolve().is_relative_to(
        source.resolve()
    ) or source.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use independent output roots")
    study.compact.panel.valid(root, paths)
    with _lock(root):
        code = identity()
        prior = study.compact.verify(source, paths)
        design = study.parents.manifest(paths)
        pin = study.locks.pin(
            root, {"previous": prior["artifact_sha256"], "public": design}, code
        )
        work = []
        for path in sorted(paths):
            for key, fold in sorted(design[path.name].items()):
                name = path.name + "/" + key
                work.append(
                    (root, source, path, fold, name, pin, prior["records"][name])
                )
        selected = study._execute(workers, _worker, work)
        plan = sealed_write(
            root / "decisions.json",
            {"plan": pin, "records": selected, "tasks": len(work)},
        )
        print("chosen", plan["artifact_sha256"], flush=True)
        jobs = [
            (root, name, plan["artifact_sha256"], requests, selected[name])
            for name, _, _, requests in study.roster.jobs(paths)
            if name in selected
        ]
        issued = study._execute(workers, study._forecast, jobs)
        if (
            issued.keys() != selected.keys()
            or identity() != code
            or study.compact.verify(source, paths) != prior
        ):
            raise ValueError("Incomplete predictions or different sources")
        record = sealed_write(
            root / "forecasts.json", {"fit": plan["artifact_sha256"], "records": issued}
        )
        print("issued", record["artifact_sha256"], flush=True)
        return sealed_write(
            root / "scores.json", protected_step._score(root, paths, record)
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", nargs="+", type=Path)
    args = cli.parse_args()
    print(run(args.root, args.source, args.paths, args.workers)["artifact_sha256"])
