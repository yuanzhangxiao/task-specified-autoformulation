"""Test the downloaded archive under reversed, one-schedule-at-a-time use."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from zipfile import ZipFile

from autoformalism.fitting.public_fitting import _lock
from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.integrated_forecast import inputs
from autoformalism.staged_topology import content_hash
from scripts.graph_family.train import execute
from scripts.graph_release import locks
from scripts.orion_grouped import cold
from scripts.phase_c_run import portable
from scripts.shape_screen import assemble

from . import deliver, predict


def _digest(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(src: Path, target: Path, manifest: dict):
    """Unpack only explicitly registered regular JSON members into the test folder."""
    names = ["manifest.json"]
    for m in manifest["tasks"].values():
        tag = m["public"]
        if not re.fullmatch("[0-9a-f]{64}", tag) or not all(
            k.isidentifier() for k in m["order"]
        ):
            raise ValueError("Incorrect archive key")
        names.append(f"{tag}/selection.json")
        names.extend(f"{tag}/base/{x}" for x in portable._names(m))
    with ZipFile(src) as z:
        if sorted(names) != sorted(z.namelist()) or len(names) != len(set(names)):
            raise ValueError("Unexpected archive file")
        for name in names:
            data = z.read(name)
            dest = target / name
            if not dest.resolve().is_relative_to(target.resolve()):
                raise ValueError("Model outside verification folder")
            if dest.exists():
                if dest.read_bytes() != data:
                    raise ValueError("Installed model differs from archive")
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = dest.with_suffix(".pending")
                with part.open("wb") as f:
                    f.write(data)
                part.replace(dest)
    if sealed_read(target / "manifest.json") != manifest:
        raise ValueError("Changed model roster")


def _replay(model: Path, selection: str, requests: list, output: Path, pin: str):
    """The prediction worker gets schedules and a model. It gets no expected values."""
    with _lock(output):
        key = content_hash([pin, selection, requests])

        def emit():
            choices = predict.load(model, selection)
            hashes = []
            for req in reversed(requests):
                row = predict.one(*choices, req)
                hashes.append(content_hash(row))
            return {"hashes": hashes[::-1]}

        return locks.stage(output, "digests", key, emit)["hashes"]


def identity():
    return {"file": _digest(Path(__file__)), "replay": predict.implementation()}


def test(root: Path, public: Path, workers: int = 1):
    refs, _, saved, given = deliver.index(root)
    archive = root / "models/MODELS.zip"
    out = root / "detached"
    cold.separate(out, [public])
    with _lock(out):
        code = identity()
        settings = {
            "archive": _digest(archive),
            "predictions": given["artifact_sha256"],
        }
        pin = locks.pin(out, settings, code)
        install = out / "copy"
        unpack(archive, install, saved)
        tasks, expected = {}, {}
        for k, v in saved["tasks"].items():
            tag = v["public"]
            requests = [inputs(r) for r in assemble.read_public(public / k, tag)[1]]
            tasks[k] = (
                install / tag,
                v["selection"],
                requests,
                out / "receipts" / tag,
                pin,
            )
            reported = deliver.read(root, k, refs[k], saved, given, requests)
            expected[k] = [content_hash(r) for r in reported["predictions"]]
        hashes = execute(_replay, tasks, workers)
        if (
            hashes != expected
            or code != identity()
            or _digest(archive) != settings["archive"]
        ):
            raise ValueError("Detached prediction or archive differs")
        return sealed_write(
            out / "verified.json",
            {
                "plan": pin,
                "models": len(tasks),
                "events": sum(map(len, hashes.values())),
                "same": True,
                "archive": settings["archive"],
                "digest": content_hash(hashes),
            },
        )


def read(root: Path):
    folder = root / "detached"
    source = sealed_read(root / "issued/manifest.json")
    config = {
        "archive": _digest(root / "models/MODELS.zip"),
        "predictions": source["artifact_sha256"],
    }
    result = sealed_read(folder / "verified.json")
    if (
        not result["same"]
        or result["plan"] != cold.check_plan(folder, config, identity())
        or result["archive"] != config["archive"]
        or result["models"] != len(source["tasks"])
        or result["events"] != sum(r["count"] for r in source["tasks"].values())
    ):
        raise ValueError("Invalid detached verification")
    return result
