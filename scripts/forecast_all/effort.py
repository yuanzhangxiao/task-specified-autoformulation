"""Measure reissuing sealed input-only forecasts without timing a refit."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

from . import batch, issue


def _clock(fn, *args):
    t0 = perf_counter_ns()
    c0 = process_time_ns()
    out = fn(*args)
    return out, {
        "wall_ms": (perf_counter_ns() - t0) / 1e6,
        "cpu_ms": (process_time_ns() - c0) / 1e6,
    }


def _measure(numerical: Path, base: Path, requests: dict, saved: dict) -> dict:
    """Load a decision once. Measure its full set of arms for each request."""
    model, loaded = _clock(issue.context, numerical, base, saved["recommendation"])
    times = []
    for key, expected in zip(sorted(requests), saved["forecasts"], strict=True):
        issued, time = _clock(issue.forecast, model, requests[key])
        if locks.plain(issued) != expected:
            raise ValueError("Replay changed the expected trajectory or warning")
        times.append({"event": key, "method": issued["method"], **time})
    return {"load": loaded, "events": times}


def run(
    out: Path, forecasts: Path, base: Path, numerical: Path, paths: list[Path]
) -> dict:
    with _lock(out):
        panel = batch.verify(forecasts, base, numerical, paths)
        stamp = locks.pin(
            out,
            {"locked": panel["artifact_sha256"]},
            {
                "clock": content_hash(Path(__file__).read_text()),
                "forecast": issue.identity(),
            },
        )
        measurements = []
        loads = []
        for p in sorted(paths):
            _, rows = release.packet(p)
            for key in sorted(k for k in panel["records"] if k.split("/")[0] == p.name):
                record = sealed_read(forecasts / key / "receipt.json")
                if not record["events"]:
                    continue
                events = batch.requests(rows, record["events"])
                saved = sealed_read(forecasts / key / "predictions.json")["value"]

                def measure(k=key, e=events, s=saved):
                    return _measure(numerical / k, base / k, e, s)

                data = locks.stage(out / key, "effort", stamp, measure)
                loads.append(data["load"])
                measurements.extend(data["events"])
        if len(measurements) != panel["requested"]:
            raise ValueError("Missing timing")

        def describe(events):
            return {
                "count": len(events),
                **{
                    k: {
                        "total_seconds": sum(x[k] for x in events) / 1000,
                        "median_ms": median(x[k] for x in events),
                    }
                    for k in ("cpu_ms", "wall_ms")
                },
            }

        return sealed_write(
            out / "effort.json",
            {
                "plan": stamp,
                "all_arms": describe(measurements),
                "load": describe(loads),
                "methods": {
                    k: describe([x for x in measurements if x["method"] == k])
                    for k in sorted({x["method"] for x in measurements})
                },
                "scope": "First replay per fold with checks and all arms. "
                "Load varies. Excludes fitting and construction.",
            },
        )


if __name__ == "__main__":
    parser = batch.arguments()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.out, args.root, args.base, args.numerical, args.public), indent=2
        )
    )
