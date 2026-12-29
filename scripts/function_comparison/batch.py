"""Pinned batches for the standard-library Jetstream worker. No local datasets."""

from __future__ import annotations

import argparse
import concurrent.futures
import time
from pathlib import Path

from scripts.discovery_llm import collect
from scripts.discovery_llm import protocol as p


def put(folder: Path, plan: dict) -> str:
    """One immutable plan file per invitation batch."""
    p.validate(plan)
    tag = p.digest(plan)
    return p.save(folder / "jobs" / (tag + ".json"), plan)


def seal(folder: Path, protocol: str, roster: dict[str, str]) -> str:
    """Names are operational labels only. URLs and sampling come from profiles."""
    if not roster or len(set(roster.values())) != len(roster):
        raise ValueError("Missing or repeated plan")
    return p.save(
        folder / "bundle.json",
        {
            "protocol": protocol,
            "roster": roster,
            "client": p.sha(Path(__file__)),
            "transport": p.transport_code(),
        },
    )


def jobs(folder: Path, pin: str) -> list:
    """Require a complete authenticated roster before making any calls."""
    obj = p.load(folder / "bundle.json", pin)
    if obj["client"] != p.sha(Path(__file__)) or obj["transport"] != p.transport_code():
        raise ValueError("Different batch client")
    result = []
    if not obj["roster"] or len(set(obj["roster"].values())) != len(obj["roster"]):
        raise ValueError("Incomplete bundle")
    for label, sha in sorted(obj["roster"].items()):
        if (
            not isinstance(sha, str)
            or len(sha) != 64
            or set(sha) - set("abcdef0123456789")
        ):
            raise ValueError("Invalid plan pin")
        path = folder / "jobs" / (sha + ".json")
        plan = p.load(path, sha)
        p.validate(plan)
        result.append((label, plan["profile"]["model"], path, sha))
    return result


def receive(path: Path, sha: str, live: bool = False) -> dict:
    """Verify the original per-attempt logs, even when using a completed batch."""
    cache = path.parents[1] / "cache" / sha
    identity = cache / "timing.json"
    exists = identity.exists()
    if not exists and not live:
        raise ValueError("Missing timing record")
    start = time.monotonic_ns()
    used = time.thread_time_ns()
    continued = cache.exists()
    result = collect.collect(
        path,
        sha,
        cache,
        send=collect.post if live and not exists else None,
        sleep=lambda s: time.sleep(max(45.0, s)),
    )
    elapsed = time.monotonic_ns() - start
    cpu = time.thread_time_ns() - used
    if live and not exists:
        p.save(
            identity,
            {
                "plan": sha,
                "replies": result[p.SEAL],
                "cpu_ns": cpu,
                "wall_ns": elapsed,
                "continued": continued,
            },
        )
    timing = p.load(identity)
    if timing["plan"] != sha or timing["replies"] != result[p.SEAL]:
        raise ValueError("Changed batch identity")
    return result | {"timing": timing}


def _serial(rows: list, live: bool):
    """Pending or ambiguous replies stop their plan, never trigger another draw."""
    tags, failures = {}, []
    for label, model, path, sha in rows:
        try:
            out = receive(path, sha, live)
            tags[label] = {"replies": out[p.SEAL], "timing": p.digest(out["timing"])}
            print("received", model, sha, out[p.SEAL], flush=True)
        except (RuntimeError, OSError, ValueError, KeyError) as exc:
            print("failed", model, sha, type(exc).__name__, flush=True)
            failures.append(sha)
    return tags, failures


def run(folder: Path, pin: str, live: bool = False) -> str:
    """At most one concurrent request for each model across this bundle."""
    all_jobs = jobs(folder, pin)
    dest = folder / "received.json"
    live = live and not dest.exists()
    groups = [[j for j in all_jobs if j[1] == m] for m in p.MODELS]
    records, errors = {}, []
    with concurrent.futures.ThreadPoolExecutor(len(groups)) as pool:
        for tags, bad in pool.map(lambda rows: _serial(rows, live), groups):
            records.update(tags)
            errors.extend(bad)
    if errors or len(records) != len(all_jobs):
        raise RuntimeError(
            f"Incomplete receipt roster, inspect {len(errors)} failed plans"
        )
    return p.save(dest, {"bundle": pin, "records": records}, verify=not live)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    print("bundle", run(args.directory, args.digest, args.live))


if __name__ == "__main__":
    main()
