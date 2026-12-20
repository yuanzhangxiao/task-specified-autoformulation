"""Run the identical standalone policy on independent public fitting subsets.

The base and compact roots are reusable checkpoints from the two fitting
commands. They must match the data, source, runtime, and every complement.
No saved forecast or score is read during graph selection.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.automatic_graphs import study as roster
from scripts.closed_response import study as challenger
from scripts.cross_response import parents
from scripts.graph_panel import freeze, panel
from scripts.graph_release import locks

from . import policy


def identity():
    return {
        "policy": policy.identity(),
        "base": panel.identity(),
        "compact": challenger.identity(),
        "files": {
            p.name: content_hash(p.read_text())
            for p in (Path(__file__), Path(roster.__file__))
        },
    }


def _record(root, base, compact, label, public):
    decision = policy.join(root / label, base / label, compact / label)
    if decision["public"] != public:
        raise ValueError("Different public rows")
    elected = decision["name"] if decision["review"]["accept"] else "panel"
    return label, decision["artifact_sha256"], elected


def _paths(root, base, compact, paths):
    for other in (base, compact):
        freeze._independent(root, other, paths)


def _config(paths, base, compact):
    a = panel.verify(base, paths)
    b = challenger.verify(compact, paths)
    return {
        "public": parents.manifest(paths),
        "base": a["artifact_sha256"],
        "compact": b["artifact_sha256"],
    }


def run(root, base, compact, paths, workers=1, precompute=False):
    """Optional precompute allows only completed fitting subsets. It cannot
    lock the campaign or issue curves. The final pass rechecks every hash."""
    _paths(root, base, compact, paths)
    with _lock(root):
        code = identity()
        if precompute:
            source = parents.manifest(paths)
        else:
            plan = _config(paths, base, compact)
            pin = locks.pin(root, plan, code)
            source = plan["public"]
        records = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = []
            for packet, folds in sorted(source.items()):
                for part, spec in sorted(folds.items()):
                    k = f"{packet}/{part}"
                    if precompute and not all(
                        (q / k / "decision.json").is_file() for q in (base, compact)
                    ):
                        continue
                    tasks.append(
                        pool.submit(_record, root, base, compact, k, spec["public"])
                    )
            for handle in as_completed(tasks):
                label, digest, choice = handle.result()
                records[label] = digest
                print(len(records), len(tasks), choice, label, flush=True)
        if code != identity():
            raise ValueError("Changing code")
        if precompute:
            return {"ready": len(records)}
        if _config(paths, base, compact) != plan:
            raise ValueError("Changed parent checkpoints")
        return sealed_write(root / "choices.json", {"plan": pin, "records": records})


def verify(root, base, compact, paths):
    _paths(root, base, compact, paths)
    with _lock(root):
        spec = _config(paths, base, compact)
        digest = locks.pin(root, spec, identity())
        saved = sealed_read(root / "choices.json")
    items = {}
    for packet, folds in spec["public"].items():
        for part, info in folds.items():
            k = f"{packet}/{part}"
            choice = sealed_read(root / k / "choice.json")
            if choice["public"] != info["public"] or not choice["training_only"]:
                raise ValueError("Different training complement")
            items[k] = choice["artifact_sha256"]
    if items != saved["records"] or digest != saved["plan"]:
        raise ValueError("Changed selections")
    return saved


def _predict(root, base, compact, label, requests, stamp):
    bundle = policy.restore(root / label, base / label, compact / label)
    if stamp["records"][label] != bundle[-1]["artifact_sha256"]:
        raise ValueError("Changed graph")
    lock = content_hash([stamp["artifact_sha256"], label, requests])
    out = root / "issued" / label
    with _lock(out):
        curves = locks.stage(
            out,
            "curves",
            lock,
            lambda: {k: policy.one(bundle, v) for k, v in requests.items()},
        )
        return label, content_hash([lock, curves])


def issue(root, base, compact, paths, workers):
    choices = verify(root, base, compact, paths)
    out = root / "issued"
    with _lock(out):
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [
                pool.submit(_predict, root, base, compact, k, requests, choices)
                for k, _, _, requests in roster.jobs(paths)
            ]
            records = {}
            for handle in as_completed(tasks):
                k, digest = handle.result()
                records[k] = digest
                print(len(records), len(tasks), "issued", k, flush=True)
        if choices != verify(root, base, compact, paths):
            raise ValueError("Changed choices during issuance")
        return sealed_write(
            out / "forecasts.json",
            {"choices": choices["artifact_sha256"], "records": records},
        )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "compact"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("paths", type=Path, nargs="+")
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--precompute", action="store_true")
    a = p.parse_args()
    result = run(a.root, a.base, a.compact, a.paths, a.workers, a.precompute)
    if a.precompute:
        print(result)
    else:
        print(result["artifact_sha256"])
        print(issue(a.root, a.base, a.compact, a.paths, a.workers)["artifact_sha256"])
