"""Pack only the synthetic evidence, precommitments, tables and offline reader."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.ordered_assessment import storage
from scripts.orion_assessment import records

from . import audit, report, task, verify


def sources(folder: Path, root: Path, out: Path) -> dict[str, Path]:
    """Include only specified artifacts from this experiment."""
    data = audit.load(root, folder)
    storage.read(root / "analysis" / "summary.json", report.SUMMARY)
    storage.read(root / "portability" / "summary.json", verify.PORTABILITY)
    sections = {
        "": (
            out,
            [
                "REPORT.html",
                "decisions.csv",
                "systems.csv",
                "methods.csv",
                "assessment.svg",
                "assessment.png",
            ],
        ),
        "study/": (
            root,
            [
                "plan.json",
                "bank.json",
                "assessment-plan.json",
                "assessed.json",
                "analysis/summary.json",
                "portability/summary.json",
                "portability/check.json",
                "submission.json",
            ],
        ),
        "custodian/": (
            folder,
            [
                "protocol.json",
                "manifest.json",
                "b-release.json",
                "b.json",
                "private/truth.json",
                "private/registration.json",
                "scored/summary.json",
                "scored/roundoff.json",
            ],
        ),
        "docs/": (
            task.ROOT / "docs",
            [
                "PHASE_C_" + n + ".md"
                for n in (
                    "ORION_CONSTRUCTED",
                    "CONSTRUCTED_PLAN",
                    "CONSTRUCTED_RECEIPT",
                    "CONSTRUCTED_RESULTS",
                    "CONSTRUCTED_METHOD",
                    "CONSTRUCTED_REPLAY",
                    "ORDERED_THEORY",
                )
            ],
        ),
        "configs/": (task.ROOT / "configs", [task.CONFIG.name, audit.CONFIG.name]),
    }
    entries = {
        prefix + name: base / name
        for prefix, (base, names) in sections.items()
        for name in names
    }
    entries["verify.py"] = Path(verify.__file__)
    algorithm = "PHASE_C_CONSTRUCTED_ALGORITHM.tex"
    entries["docs/" + algorithm] = task.ROOT / "docs" / algorithm
    for key in data.issued:
        entries["custodian/public/" + key + ".json"] = (
            folder / "public" / (key + ".json")
        )
        for stage in ("issued", "assessed"):
            entries["study/" + stage + "/" + key + ".json"] = (
                root / stage / (key + ".json")
            )
    return entries


def build(paths: dict[str, Path]) -> bytes:
    result = io.BytesIO()
    manifest = {}
    with ZipFile(result, "w") as z:

        def put(name, blob):
            meta = ZipInfo(name)
            meta.compress_type = ZIP_DEFLATED
            z.writestr(meta, blob)

        for name, path in sorted(paths.items()):
            if path.is_symlink() or not path.is_file():
                raise ValueError("Expected regular study artifact")
            blob = path.read_bytes()
            put(name, blob)
            manifest[name] = verify.digest(blob)
        put("MANIFEST.json", records.encode(manifest))
    return result.getvalue()


def run(folder: Path, root: Path, out: Path):
    from . import figure

    report.run(folder, root, out)
    figure.run(folder, root, out)
    package = build(sources(folder, root, out))
    path = out / "constructed-assessment-evidence.zip"
    digest = records.save(path, package)
    return {"sha256": digest, "votes": verify.verify(path)["votes"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "root", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
