"""Issue schedule-only forecasts in public coordinates. There is no scoring entry."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import api, study


def identity() -> dict:
    return api.identity() | {
        "issuer": ids.sha(Path(__file__)),
        "paths": ids.sha(Path(study.__file__)),
    }


def _job(args: tuple[Path, str, Path, dict, Path, str, bool]) -> dict:
    package, expected, request, assigned, dest, pin, replay = args
    record = ids.read(request, assigned["request"])
    ids.exact(record, {ids.DIGEST, "schedules"})
    events = record["schedules"]
    slots = assigned["request_indices"]
    if not events or len(events) != len(slots) or len(set(slots)) != len(slots):
        raise ValueError("Invalid schedule roster")
    key = content_hash([pin, expected, assigned["request"], slots])
    with _lock(dest):
        path = dest / "forecasts.json"
        if path.exists() and not replay:
            issued = sealed_read(path)
            api._read(package, expected)
        else:
            forecasts = api.predict_public(
                package, expected, events[::-1] if replay else events
            )
            if replay:
                forecasts.reverse()
            issued = ids.write(
                path,
                {
                    "plan": key,
                    "package": expected,
                    "request": assigned["request"],
                    "indices": slots,
                    "predictions": forecasts,
                },
            )
        if (
            issued["plan"] != key
            or issued["request"] != assigned["request"]
            or issued["indices"] != slots
            or issued["package"] != expected
            or [r["design"] for r in issued["predictions"]]
            != [content_hash(q) for q in events]
        ):
            raise ValueError("Mismatched schedule, route package or position")
    return {
        "package": expected,
        "request": assigned["request"],
        "forecast": issued[ids.DIGEST],
        "n": len(slots),
        "fit_indices": assigned["fit_indices"],
        "request_indices": slots,
    }


def issue(
    packages: Path,
    expected: str,
    staging: Path,
    stage_pin: str,
    requests: Path,
    out: Path,
    *,
    workers: int = 1,
    replay: bool = False,
) -> dict:
    """Neither a training packet nor an outcome directory is an input."""
    for src in (packages, requests, staging.parent):
        if out.resolve().is_relative_to(src.resolve()) or src.resolve().is_relative_to(
            out.resolve()
        ):
            raise ValueError("Separate the output from the sealed input directories")
    roster = ids.read(packages / "manifest.json", expected)
    plans = ids.read(staging, stage_pin)["tasks"]
    if workers < 1 or not plans or plans.keys() != roster["tasks"].keys():
        raise ValueError("Incomplete or incorrect package roster")
    name = "reference" if "parents" in roster else "parent"
    code = identity()
    with _lock(out):
        pin = locks.pin(
            out, {"packages": expected, "staging": stage_pin, "stage": name}, code
        )
        work = [
            (
                packages / study.safe(k),
                roster["tasks"][k][name],
                requests / (study.safe(k) + ".json"),
                v,
                out / study.safe(k),
                pin,
                replay,
            )
            for k, v in plans.items()
        ]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            entries = dict(zip(plans, pool.map(_job, work), strict=True))
        if (
            identity() != code
            or ids.read(packages / "manifest.json", expected) != roster
        ):
            raise ValueError("Source or model roster changed during issue")
        return ids.write(
            out / "manifest.json",
            {
                "plan": pin,
                "packages": expected,
                "stage": name,
                "staging": stage_pin,
                "tasks": entries,
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("packages", "staging", "requests", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--stage-pin", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replay", action="store_true")
    print(issue(**vars(parser.parse_args()))[ids.DIGEST])
