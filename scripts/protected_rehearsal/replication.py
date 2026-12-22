"""Compare two completed model archives and their issued training trajectories."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile

from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash

from . import detached


def _member(z: ZipFile, path: str, expected: str) -> dict:
    value = json.loads(z.read(path))
    if value.pop("artifact_sha256") != expected or content_hash(value) != expected:
        raise ValueError("Archived record differs")
    return value


def _model(z: ZipFile, spec: dict) -> dict:
    """Separate fit provenance from all inputs that determine numerical replay."""
    tag = spec["public"]
    choice = _member(z, f"{tag}/selection.json", spec["selection"])
    if choice.pop("base") != spec["original"]:
        raise ValueError("Selection refers to a different construction")
    choice.pop("revision")
    source = _member(z, f"{tag}/base/recommendation.json", spec["original"])
    if source["public"] != tag or source["order"] != spec["order"]:
        raise ValueError("Different packet or numerical fallback order")
    models = {}
    for name in source["order"]:
        if not name.isidentifier():
            raise ValueError("Invalid model key")
        m = _member(z, f"{tag}/base/models/{name}.json", source["models"][name])
        m.pop("origin", None)
        models[name] = content_hash(m)
    return {
        "construction": content_hash([source["order"], models, source["design"]]),
        "decision": content_hash(choice),
    }


def _collect(directory: Path) -> dict:
    report = sealed_read(directory / "verified.json")
    archive = directory / "MODELS.zip"
    if detached._digest(archive) != report["archive"]:
        raise ValueError("Changed replay package")
    with ZipFile(archive) as z:
        manifest = sealed_read(directory / "manifest.json")
        roster = _member(z, "manifest.json", manifest["artifact_sha256"])
        if (
            roster["plan"] != report["plan"]
            or roster["tasks"].keys() != report["tasks"].keys()
            or not roster["tasks"]
        ):
            raise ValueError("Different verified cohort")
        result = {}
        for name, spec in roster["tasks"].items():
            tag = spec["public"]
            stats = report["tasks"][name]
            n = stats["events"]
            if not re.fullmatch("[0-9a-f]{64}", tag) or n != spec["events"] or n < 1:
                raise ValueError("Invalid packet or event count")
            folder = directory / "issued" / tag
            events = [
                sealed_read(folder / f"event-{i}.json")["value"] for i in range(n)
            ]
            if content_hash(events) != stats["digest"]:
                raise ValueError("Issued event differs from verified run")
            result[name] = _model(z, spec) | {
                "public": tag,
                "scores": stats["mean"],
                "schedules": [q["design"] for q in events],
                "curves": [content_hash(q["predicted"]) for q in events],
                "receipts": stats["digest"],
            }
    return result


def compare(left: Path, right: Path) -> dict:
    """Compare exactly. Each matching event includes all times of every output."""
    a, b = _collect(left), _collect(right)
    if a.keys() != b.keys() or any(
        a[k]["public"] != b[k]["public"] or a[k]["schedules"] != b[k]["schedules"]
        for k in a
    ):
        raise ValueError("Cannot compare different tasks or forecast schedules")
    checks = ("construction", "decision", "scores", "receipts")
    return {
        "variants": len(a),
        "events": sum(len(v["curves"]) for v in a.values()),
        "matching_events": sum(
            x == y
            for k in a
            for x, y in zip(a[k]["curves"], b[k]["curves"], strict=True)
        ),
        "matching_variants": {r: sum(a[k][r] == b[k][r] for k in a) for r in checks},
        "different": [k for k in a if a[k] != b[k]],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("left", type=Path)
    cli.add_argument("right", type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(args.left, args.right), indent=2))
