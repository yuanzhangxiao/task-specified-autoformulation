"""Fit, seal and then separately evaluate a panel of public training packets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import parents, policy


def _fit(job):
    root, source, path, key, fold, semantics = job
    text, train = parents.complement(path, fold)
    ex = parents.read(source, path.name, key, fold, semantics) if source else None
    decision = policy.fit(root / path.name / key, text, train, export=ex)
    return (
        path.name,
        key,
        decision["artifact_sha256"],
        decision["experiment"]["decision"],
    )


def run(
    root: Path, paths: list[Path], source: Path | None = None, workers: int = 1
) -> dict:
    """Only verified frozen decisions may be shared. Read no previous scores."""
    if workers < 1:
        raise ValueError("Expected a positive worker count")
    specs = parents.manifest(paths)
    impl = policy.implementation()
    semantics = content_hash(impl["frozen"])
    with _lock(root):
        pin = locks.pin(
            root,
            {"cases": specs, "training_only": True},
            {"policy": impl, "driver": content_hash(Path(__file__).read_text())},
        )
        jobs = [
            (root, source, p, k, fold, semantics)
            for p in sorted(paths)
            for k, fold in specs[p.name].items()
        ]
        exports = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = [pool.submit(_fit, j) for j in jobs]
            for i, f in enumerate(as_completed(pending), 1):
                name, k, digest, action = f.result()
                exports.setdefault(name, {})[k] = digest
                print(f"{i}/{len(jobs)} {name} {k} {action} {digest[:10]}", flush=True)
        return sealed_write(
            root / "decisions.json",
            {
                "plan": pin,
                "cases": specs,
                "method": content_hash(impl),
                "decisions": exports,
                "training_only": True,
            },
        )


def verified(root: Path, paths: list[Path]) -> dict:
    """Refuse partial panels or changes in folds, methods or receipts."""
    stamp = sealed_read(root / "decisions.json")
    plan = sealed_read(root / "plan.json")
    specs = parents.manifest(paths)
    impl = policy.implementation()
    if (
        stamp["training_only"] is not True
        or plan["artifact_sha256"] != stamp["plan"]
        or plan["config"] != {"cases": specs, "training_only": True}
        or stamp["cases"] != specs
        or stamp["method"] != content_hash(impl)
        or set(stamp["decisions"]) != set(specs)
    ):
        raise ValueError("Wrong or incomplete panel")
    for name, parts in specs.items():
        if set(parts) != set(stamp["decisions"][name]):
            raise ValueError("Missing or extra fold")
        for key, fold in parts.items():
            d = sealed_read(root / name / key / "decision.json")
            if (
                d["artifact_sha256"] != stamp["decisions"][name][key]
                or d["public"] != fold["public"]
                or d["method"] != stamp["method"]
            ):
                raise ValueError("Wrong complementary decision")
    return stamp


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument(
        "--parents",
        type=Path,
        help="Optional cache of frozen exports. Only matching receipts are accepted.",
    )
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("paths", type=Path, nargs="+")
    args = cli.parse_args()
    run(args.root, args.paths, args.parents, args.workers)
    print(verified(args.root, args.paths)["artifact_sha256"])
