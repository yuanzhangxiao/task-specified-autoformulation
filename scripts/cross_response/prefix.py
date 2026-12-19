"""Time extrapolation diagnostic. The two fits receive only cropped training packets."""

from __future__ import annotations

import argparse
import json
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks, release

from . import api

DIVISORS = (4, 2)


def crop(row: dict, divisor: int) -> dict:
    """Keep times at or before 1/divisor of the elapsed duration, with all signals."""
    if divisor not in DIVISORS:
        raise ValueError("Unexpected fraction")
    t = row["time"]
    if len(t) < 3 or any(left >= right for left, right in pairwise(t)):
        raise ValueError("Need ordered fitting and scoring times")
    end = bisect_right(t, t[0] + (t[-1] - t[0]) / divisor)
    if not 2 <= end < len(t):
        raise ValueError("Insufficient prefix or continuation")
    result = {
        "time": t[:end],
        "trajectory_id": row["trajectory_id"],
        "covariates": dict(row["covariates"]),
    }
    for group in ("targets", "inputs", "auxiliaries"):
        if any(len(values) != len(t) for values in row[group].values()):
            raise ValueError("Unaligned training signal")
        result[group] = {k: values[:end] for k, values in row[group].items()}
    if set(row) != set(result):
        raise ValueError("Unknown observation field")
    return result


def prepare(packet: Path, text: str, rows: list[dict]) -> None:
    """Write a derived training packet without overwriting an existing file."""
    packet.mkdir(parents=True, exist_ok=True)
    blobs = {
        "train.json": json.dumps(
            {"name": "train", "rows": rows}, allow_nan=False, sort_keys=True
        ),
        "proposer_prompt.txt": text,
    }
    if any(p.name not in blobs or p.is_symlink() for p in packet.iterdir()):
        raise ValueError("Unexpected derived packet content")
    for name, value in blobs.items():
        path = packet / name
        if path.exists():
            if path.read_text() != value:
                raise ValueError("Crop changed on resume")
        else:
            tmp = packet.parent / (name + ".part")
            tmp.write_text(value)
            tmp.replace(path)
    if release.packet(packet) != (text, rows):
        raise ValueError("Invalid derived packet")


def method() -> dict:
    return {"entry": content_hash(Path(__file__).read_text()), "api": api.identity()}


def _fit(args: tuple[Path, Path, str]) -> dict:
    root, packet, digest = args
    result = api.fit(root, packet, mode="exact")
    if result["config"]["public"] != digest or result != sealed_read(
        root / "result.json"
    ):
        raise ValueError("Different prefix decision")
    return {
        k: result[k]
        for k in (
            "artifact_sha256",
            "action",
            "choice",
            "registered_route",
            "registered_reason",
        )
    }


def run(root: Path, public: Path, workers: int) -> dict:
    if workers < 1:
        raise ValueError("Expected a positive worker count")
    public = public.resolve(strict=True)
    if root.resolve().is_relative_to(public):
        raise ValueError("Keep outputs outside the public packet")
    with _lock(root):
        prompt, rows = release.packet(public)
        jobs = {}
        for d in DIVISORS:
            tag = str(d)
            folder = root / tag
            packet = folder / "cropped" / public.name
            subset = [crop(r, d) for r in rows]
            prepare(packet, prompt, subset)
            jobs[tag] = (folder / "fit", packet, content_hash([prompt, subset]))
        config = {
            "name": public.name,
            "prefixes": {k: job[2] for k, job in jobs.items()},
        }
        code = method()
        plan = locks.pin(root, config, code)
        with ProcessPoolExecutor(max_workers=min(len(jobs), workers)) as pool:
            choices = dict(zip(jobs, pool.map(_fit, jobs.values()), strict=True))
        if method() != code:
            raise ValueError("Method changed while fitting")
        return sealed_write(root / "locked.json", {"plan": plan, "choices": choices})


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    opt = parser.parse_args(args)
    print(json.dumps(run(opt.root, opt.public, opt.workers), indent=2))


if __name__ == "__main__":
    main()
