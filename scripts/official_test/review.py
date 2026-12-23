"""Publish the complete official test review after receipt and score verification."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks.report import _add, _json, _publish
from scripts.orion_grouped.cold import separate

from . import check_packet, study, tables

HERE = Path(__file__).resolve().parent


def html(payload: dict) -> str:
    """Inline all data as text. No network, external fonts or client libraries."""
    body = (HERE / "report.html").read_text()
    body = body.replace("/* STYLES */", (HERE / "report.css").read_text())
    body = body.replace("/* VIEWER */", (HERE / "viewer.js").read_text())
    if body.count("DATA_HERE") != 1:
        raise ValueError("Broken template")
    return body.replace("DATA_HERE", _json(payload).replace("<", r"\u003c"))


def files(payload: dict) -> dict:
    """Keep the optional training comparison separate from the registered scores."""
    return {
        "REPORT.html": html(payload),
        "README.md": (HERE / "packet.md").read_text(),
        "check_packet.py": Path(check_packet.__file__).read_text(),
        "tasks.json": _json({n: c["formal"] for n, c in payload["cases"].items()}),
        **{
            k + ".json": _json(payload[k])
            for k in (
                "counts",
                "audit",
                "receipts",
                "models",
                "test",
                "validation",
                "training",
                "reference_checks",
            )
        },
        **tables.entries(payload),
    }


def archive(entries: dict) -> bytes:
    """Use fixed order, timestamps and digests so independent rebuilds match."""
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        codes = {name: _add(z, name, entries[name]) for name in sorted(entries)}
        _add(z, "checksums.json", _json(codes))
    return buf.getvalue()


def publish(root: Path, training: Path, validation: Path, out: Path) -> dict:
    separate(
        out,
        [
            training,
            validation,
            *(
                root / k
                for k in (
                    "intake",
                    "issued",
                    "method",
                    "predictor",
                    "results",
                    "equations",
                    "audit",
                )
            ),
        ],
    )
    data = study.read(root, training, validation)
    entries = files(data)
    packet = archive(entries)
    with _lock(out), TemporaryDirectory(dir=out) as scratch:
        tmp = Path(scratch) / "review.zip"
        tmp.write_bytes(packet)
        recount = check_packet.check_file(tmp)
        contents = {k: b.encode() for k, b in entries.items()} | {"TEST.zip": packet}
        hashes = {k: hashlib.sha256(b).hexdigest() for k, b in contents.items()}
        for k, b in contents.items():
            _publish(out, k, b)
        return ids.write(
            out / "published.json",
            {
                "results": study.ID,
                "files": hashes,
                "csv_recount": recount,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "training", "validation", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    result = publish(**vars(parser.parse_args()))
    print(
        json.dumps(
            {
                "receipt": result[ids.DIGEST],
                "zip_sha256": result["files"]["TEST.zip"],
                "verified": result["csv_recount"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
