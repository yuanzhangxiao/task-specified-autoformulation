"""Regenerate the original decisions and protected revisions before scoring."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.cross_response import api, order_control, parents
from scripts.graph_release import locks, release


def identity() -> dict:
    """Bind the exact experiment to its own driver, independent of later analyses."""
    return {
        "method": api.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (
                Path(__file__),
                Path(order_control.__file__),
                Path(parents.__file__),
            )
        },
    }


def fit_one(root: Path, prompt: str, rows: list[dict]) -> dict:
    """Provide only the fitting subset under a neutral directory name."""
    with _lock(root):
        public = root / "public"
        order_control._write(public, prompt, rows)
        result = api.fit(root / "study", public, mode="exact")
        if result["config"]["public"] != content_hash([prompt, rows]):
            raise ValueError("Fitting complement changed")
        return result


def _job(root: Path, path: Path, key: str, subset: dict) -> tuple:
    text, rows = parents.complement(path, subset)
    result = fit_one(root / path.name / key, text, rows)
    return path.name, key, result["artifact_sha256"], result["action"]


def source(root: Path, expected: str | None = None) -> tuple[str, list, dict, dict]:
    """Verify the prior research decision and read the same permitted observations."""
    study = root / "study"
    result = sealed_read(study / "result.json")
    if expected is not None and expected != result["artifact_sha256"]:
        raise ValueError("Unmatched frozen result")
    prompt, rows = release.packet(root / "public")
    digest = content_hash([prompt, rows])
    base = study / "basis/public"
    parent = sealed_read(base / "fit/export.json")
    report = sealed_read(base / "report.json")
    if (
        result["method"] != content_hash(api.identity())
        or result["config"] != {"public": digest, "mode": "exact", "packet": "public"}
        or report["artifact_sha256"] != result["disclosure"]
        or report["public"] != digest
        or report["export"] != parent["artifact_sha256"]
        or parent["artifact_sha256"] != result["parent"]
        or result["registered_route"] != parent["route"]
        or report["route"] != parent["route"]
        or parent["public"] != digest
        or not parent["training_only"]
    ):
        raise ValueError("Unverified source training decision")
    return prompt, rows, result, report


def prepare(root: Path, paths: list[Path], workers: int = 1) -> dict:
    """Freeze all decisions prior to scoring any event."""
    if workers < 1 or not paths:
        raise ValueError("Need public packets and positive worker count")
    if any(
        root.resolve().is_relative_to(p.resolve())
        or p.resolve().is_relative_to(root.resolve())
        for p in paths
    ):
        raise ValueError("Keep outputs separate from inputs")
    cases = parents.manifest(paths)
    code = identity()
    with _lock(root):
        plan = locks.pin(root, {"cases": cases}, code)
        ids = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = [
                pool.submit(_job, root, path, key, case)
                for path in sorted(paths)
                for key, case in cases[path.name].items()
            ]
            for i, job in enumerate(as_completed(pending), 1):
                name, key, receipt, action = job.result()
                ids[name + "/" + key] = receipt
                print(f"{i}/{len(pending)} {name}/{key} {action}", flush=True)
        if cases != parents.manifest(paths) or identity() != code:
            raise ValueError("Changed method or input during generation")
        return sealed_write(root / "decisions.json", {"plan": plan, "records": ids})


def check(root: Path, paths: list[Path]) -> dict:
    """Reject an altered split, missing subset or different parent method."""
    study = sealed_read(root / "decisions.json")
    plan = sealed_read(root / "plan.json")
    cases = parents.manifest(paths)
    needed = {name + "/" + k for name, folds in cases.items() for k in folds}
    if (
        study["plan"] != plan["artifact_sha256"]
        or set(study["records"]) != needed
        or plan["config"] != {"cases": cases}
        or plan["code"] != identity()
    ):
        raise ValueError("Incompatible panel of training decisions")
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("public", type=Path, nargs="+")
    args = parser.parse_args()
    print(prepare(args.root, args.public, args.workers)["artifact_sha256"])
