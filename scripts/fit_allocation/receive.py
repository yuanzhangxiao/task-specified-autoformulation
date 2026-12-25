"""Import two-stage ACES journals without expanding an arbitrary archive."""

from __future__ import annotations

import argparse
import json
import tarfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.formal_evaluation import identity as ids
from scripts.hypothesis_expansion import delivery
from scripts.latent_hybrid import worker
from scripts.transfer_hybrid import campaign, relay
from scripts.transfer_hybrid import records as r

from . import study


def inventory() -> list[str]:
    return [
        f"{stage}/{stage}-{seed}/{file}"
        for stage in ("states", "forms")
        for seed in r.SEEDS
        for file in ("plan.json", "calls.jsonl")
    ]


def members(bundle: Path) -> dict:
    expected = set(inventory())
    out = {}
    if bundle.is_symlink() or bundle.stat().st_size > 64_000_000:
        raise ValueError("Unexpected package")
    with tarfile.open(bundle, "r:gz") as archive:
        for entry in archive:
            if (
                entry.name not in expected
                or entry.name in out
                or not entry.isfile()
                or not 0 <= entry.size <= 24_000_000
            ):
                raise ValueError("Unexpected journal member")
            with archive.extractfile(entry) as handle:
                out[entry.name] = handle.read()
    ids.exact(out, expected)
    return out


def recover(directory: Path, design: str, payload: dict) -> dict:
    """Recompute both stages, including every second request, from local evidence."""
    ids.exact(payload, set(inventory()))
    first = None
    result = {"design": design}
    for stage in ("states", "forms"):
        _, pin, jobs, _ = campaign.stage(directory, design, first)
        with TemporaryDirectory(dir=directory) as temp:
            for seed in r.SEEDS:
                name = f"{stage}-{seed}"
                plan = json.loads(
                    payload[f"{stage}/{name}/plan.json"], object_pairs_hook=relay.unique
                )
                calls = payload[f"{stage}/{name}/calls.jsonl"]
                if name not in jobs:
                    if plan["rows"] or calls or stage != "forms":
                        raise ValueError("Unexpected request")
                    continue
                if plan != jobs[name] or worker.digest(plan) != worker.digest(
                    jobs[name]
                ):
                    raise ValueError("Request mismatch")
                # Validate journal syntax before passing it to the frozen reader.
                for line in calls.splitlines():
                    json.loads(line, object_pairs_hook=relay.unique)
                path = Path(temp) / "jobs" / name
                delivery.stage(path, plan)
                (path / "calls.jsonl").write_bytes(calls)
            delivery.responses(Path(temp), jobs)
        for name in jobs:
            dst = directory / "jobs" / name / "calls.jsonl"
            raw = payload[f"{stage}/{name}/calls.jsonl"]
            if dst.is_symlink() or (dst.exists() and dst.read_bytes() != raw):
                raise ValueError("Conflicting journal")
            if not dst.exists():
                with dst.open("xb") as writer:
                    writer.write(raw)
        first = campaign.audit(directory, design, first, pin)
        logged = ids.read(directory / f"{stage}.json", first)["rows"]
        result[stage] = {
            "pin": first,
            "requests": len({k["request"] for k in logged.values() if "request" in k}),
            "tokens": sum(v.get("tokens", 0) for v in logged.values()),
            "status": dict(Counter(v["status"] for v in logged.values())),
        }
    return result


def run(root: Path, label: str, bundle: Path):
    enrolled = study.enrollment(root)
    if label not in enrolled:
        raise ValueError("Unknown batch")
    directory = root / label
    info = recover(directory, enrolled[label], members(bundle))
    return ids.write(directory / "verified.json", info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("label")
    cli.add_argument("bundle", type=Path)
    args = cli.parse_args()
    print(json.dumps(run(args.root, args.label, args.bundle), indent=2))
