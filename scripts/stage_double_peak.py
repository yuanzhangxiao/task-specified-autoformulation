"""Reach the per-target budgets before imposing the local insulin dip limits."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from scripts import assess_double_peak as audit
from scripts import protect_double_peak as target
from scripts import report_double_peak as plots
from scripts import run_double_peak as f


def _job(args):
    folder, identity, case, start, shot = args
    if not shot["success"] or not shot["feasible_saved"]:
        raise ValueError("Expected completed target-only fit")
    record = f.checkpoint(
        folder / "fits",
        start,
        f.content_hash([identity, start, shot]),
        partial(target.refine, case, shot["parameters"], "paired"),
    )
    print(start, record["stop"], record["feature_mse"], flush=True)
    return start, record


def run(root: Path, workers: int):
    first = target.run(root, workers)
    folder = root / "staged"
    original, _ = f.intake()
    case = f.dp.edit(original, "meal3")
    with f._lock(folder):
        identity = f.sealed_write(
            folder / "plan.json",
            {
                "source": first["artifact_sha256"],
                "code": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (Path(__file__), Path(audit.__file__))
                },
            },
        )
        jobs = [
            (folder, identity, case, s, first["fits"]["ten-" + s]) for s in f.STARTS
        ]
        with ProcessPoolExecutor(workers) as pool:
            fits = dict(pool.map(_job, jobs))
        report = f.checkpoint(
            folder / "review",
            "paired",
            f.content_hash([identity, fits]),
            partial(audit.assess, original, "meal3", {"paired": fits}),
        )
        comparison = report["modes"]["paired"]
        display = {}
        if all(b.get("shape") for b in comparison["branches"].values()):
            display["D-33"] = list(
                f.original._curves(original, original[1]["fit"]["parameters"]).values()
            )
            for s, caption in zip(f.STARTS, ("Cascade A", "Cascade B"), strict=True):
                display[caption] = list(
                    f.original._curves(case, fits[s]["parameters"]).values()
                )
        return f.sealed_write(
            folder / "summary.json",
            {
                "source": identity["artifact_sha256"],
                "result": report,
                "feedback": audit.feedback({"meal3": report}),
                "display": display,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=f.ROOT)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    summary = run(args.root, args.workers)
    if summary["display"]:
        plots.render(summary["display"], args.root / "staged")
    print(summary["artifact_sha256"], summary["feedback"])
