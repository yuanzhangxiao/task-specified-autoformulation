"""Export the chosen equations without the fit tree and re-run the prediction API."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_release import locks

from . import decision, rollout, suite


def _names(item: dict) -> list[str]:
    return [
        "plan.json",
        "constraints.json",
        "recommendation.json",
        *("models/" + name + ".json" for name in item["order"]),
    ]


def _materialize(source: Path, dest: Path, expected: str) -> dict:
    """Copy only verified numerical definitions, provenance and assessment."""
    decision_record, _ = decision.load(source, expected)
    for name in _names(decision_record):
        data = sealed_read(source / name)
        data.pop("artifact_sha256")
        sealed_write(dest / name, data)
    item, _ = decision.load(dest, expected)
    if item != decision_record:
        raise ValueError("Changed recommendation after export")
    return item


def _test(saved: dict, dest: Path, expected: str, requests: list[dict]) -> dict:
    """Predict with no alternative scoring and compare against the batch API."""
    result = rollout.predict(dest, requests, expected)
    if result["decision"] != saved["decision"]:
        raise ValueError("Unexpected decision for replay")
    hashes = []
    for row, obs in zip(result["predictions"], saved["records"], strict=True):
        numerical = obs["attempts"][obs["method"]]
        if (
            any(row[k] != obs[k] for k in ("method", "model", "design", "flags"))
            or row["predicted"] != numerical["predicted"]
        ):
            raise ValueError("Portable prediction differs")
        hashes.append(content_hash(row["predicted"]))
    return {"forecasts": len(hashes), "predicted": content_hash(hashes)}


def _compressed(root: Path, manifest: dict) -> Path:
    """Build a stable archive with content-addressed paths and no raw fit tree."""
    files = {"manifest.json"}
    for row in manifest["tasks"].values():
        folder = root / row["public"]
        item, _ = decision.load(folder, row["decision"])
        files.update(f"{folder.name}/{f}" for f in _names(item))
    archive = root / "MODELS.zip"
    part = root / "MODELS.zip.part"
    with ZipFile(part, "w") as z:
        for f in sorted(files):
            z.writestr(ZipInfo(f), (root / f).read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(part) as z:
        if z.testzip() or set(z.namelist()) != files:
            raise ValueError("Incorrect export")
    part.replace(archive)
    return archive


def run(root: Path, packets: list[Path]) -> dict:
    """Verify all input-only trajectories, then write a minimal replay package."""
    plan, record = suite.check(root, packets)
    directory = root / "portable"
    chosen = sealed_read(root / "delivery/selected.json")["models"]
    with _lock(directory):
        pin = locks.pin(
            directory,
            {"results": record["artifact_sha256"]},
            {
                "driver": content_hash(Path(__file__).read_text()),
                "suite": suite.identity(),
            },
        )
        exports = {}
        for packet in sorted(packets):
            key = plan["public"][packet.name]["public"]
            digest = chosen[key]
            source = root / "delivery" / key
            dest = directory / key
            registered = _materialize(source, dest, digest)
            check = locks.stage(
                directory / "verified",
                key,
                pin,
                lambda src=source, dst=dest, d=digest, p=packet, k=key: _test(
                    sealed_read(src / "replay/issued.json"),
                    dst,
                    d,
                    [inputs(e) for e in suite._rows(p, k)],
                ),
            )
            if check["forecasts"] != len(registered["events"]):
                raise ValueError("Incomplete replay")
            exports[packet.name] = {
                "public": key,
                "decision": digest,
                "order": registered["order"],
                **check,
            }
            print(packet.name, check["forecasts"], flush=True)
        index = sealed_write(
            directory / "manifest.json",
            {
                "training_only": True,
                "results": record["artifact_sha256"],
                "tasks": exports,
                "forecasts": sum(r["forecasts"] for r in exports.values()),
                "models": sum(len(r["order"]) for r in exports.values()),
            },
        )
        _compressed(directory, index)
        return index


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("packets", type=Path, nargs="+")
    a = parser.parse_args(args)
    print(json.dumps({k: v for k, v in run(a.root, a.packets).items() if k != "tasks"}))


if __name__ == "__main__":
    main()
