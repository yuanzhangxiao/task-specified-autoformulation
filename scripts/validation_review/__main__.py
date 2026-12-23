"""Publish a post-score report on one pinned validation run with a numerical audit."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks.report import _add, _json, _publish
from scripts.graph_release.release import read_json
from scripts.orion_grouped.cold import separate

from . import export, replay, study

HERE = Path(__file__).resolve().parent


def _audit(path: Path, data: dict, models: dict) -> dict:
    """Bind Orion's separate numerical reconstruction to this scoring run."""
    pins = data["pins"]
    receipt = ids.read(path / "summary.json", pins["audit"])
    plan = ids.read(path / "plan.json", receipt["plan"])
    expected = {k: pins[k] for k in ("method", "predictions", "outcomes", "summary")}
    expected["requests"] = pins["request"]
    actual = {
        k: v
        for k, v in data["summary"].items()
        if k not in {ids.DIGEST, "scores", "split", "plan"}
    }
    if (
        plan["split"] != "val"
        or plan["commitments"] != expected
        or receipt["summary"] != actual
        or receipt["verified_sources"] != len(data["cases"])
        or receipt["tasks"] != {k: v["public"] for k, v in models.items()}
        or set(models) != set(data["cases"])
    ):
        raise ValueError(
            "Independent audit covers a different run or uses different scores"
        )
    return receipt


def _viewer(data: dict) -> str:
    """Only trusted local code enters executable script blocks."""
    template = (HERE / "index.html").read_text()
    code = (HERE / "viewer.js").read_text()
    if template.count("%%CODE%%") != 1 or template.count("%%DATA%%") != 1:
        raise ValueError("Missing or duplicate viewer slot")
    body = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return template.replace("%%CODE%%", code).replace(
        "%%DATA%%", body.replace("<", "\\u003c")
    )


def _save(out: Path, files: dict) -> dict:
    """Verify every compressed file and never replace a different publication."""
    packet = io.BytesIO()
    with ZipFile(packet, "w") as archive:
        hashes = {
            key: _add(archive, key, value) for key, value in sorted(files.items())
        }
        _add(
            archive, "checksums.txt", "".join(f"{v}  {k}\n" for k, v in hashes.items())
        )
    with ZipFile(packet) as archive:
        if archive.testzip() is not None or any(
            hashlib.sha256(archive.read(key)).hexdigest() != sig
            for key, sig in hashes.items()
        ):
            raise ValueError("Incomplete report")
        out.mkdir(parents=True, exist_ok=True)
        _publish(out, "VALIDATION.zip", packet.getvalue())
        for name in archive.namelist():
            _publish(out, name, archive.read(name))
    return {"archive_sha256": ids.sha(out / "VALIDATION.zip"), "members": hashes}


def build(root: Path, training: Path, audit: Path, receipts: Path, out: Path) -> dict:
    """The model replay opens no outcome files. Only the scored report needs them."""
    protected = [
        root / f for f in ("method", "intake", "issued", "results", "predictor")
    ]
    separate(out, [*protected, training, audit, receipts])
    if out.is_symlink():
        raise ValueError("Require a separate report directory")
    pins = read_json(receipts)
    ids.exact(pins, study.PINS)
    models = replay.verify(root, pins, out / "integration")
    data = study.load(root, training, pins)
    verified = _audit(audit, data, models)
    qa = {
        "pins": pins,
        "coverage": data["coverage"],
        "independent": verified["qualifications"],
        "source_checks": verified["verified_sources"],
        "max_grid_gap_sd": max(max(m["grid_gap_sd"]) for m in models.values()),
        "max_alternate_gap_sd": max(
            max(m["alternate_gap_sd"]) for m in models.values()
        ),
    }
    files = export.tables(data["cases"], models)
    files.update(
        {
            "summary.json": _json(data["summary"]),
            "equations.json": _json(models),
            "audit.json": _json(verified),
            "verification.json": _json(qa),
            "REPORT.html": _viewer(data | {"models": models, "qa": qa}),
            "README.md": (HERE / "README.md").read_text(),
        }
    )
    return _save(out, files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "training", "audit", "receipts", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
