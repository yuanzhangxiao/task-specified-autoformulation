"""Build an offline viewer, auditable tables and a reproducible local bundle."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids
from scripts.independent_verifier.report import atomic, safe_data
from scripts.independent_verifier.tables import csv_text

from . import analysis

HERE = Path(__file__).resolve().parent


def page(data: dict, smoke=False):
    """Escape every record. No URL, identifier or equation is executable."""
    code = (HERE / "report.js").read_text()
    if smoke:
        code += "\n" + (HERE / "smoke.js").read_text()
    return (
        (HERE / "report.html")
        .read_text()
        .replace("@@STYLE@@", (HERE / "report.css").read_text())
        .replace("@@CODE@@", code)
        .replace("@@DATA@@", safe_data(data))
    )


def package(output: Path, files: list[Path]):
    """Only named review files, never logs, input packets or application state."""
    if len(set(files)) != len(files) or not files:
        raise ValueError("Expected distinct named outputs")
    sums = output / "SHA256SUMS"
    hashes = []
    for f in sorted(files):
        if f.is_symlink() or not f.resolve().is_relative_to(output.resolve()):
            raise ValueError("Not a local file")
        hashes.append(ids.sha(f) + "  " + f.relative_to(output).as_posix() + "\n")
    atomic(sums, "".join(hashes))
    dest = output / "evidence.zip"
    tmp = dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w") as z:
        for f in sorted([*files, sums]):
            entry = zipfile.ZipInfo(f.relative_to(output).as_posix())
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, f.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.infolist()) != len(files) + 1:
            raise ValueError("Failed to package the study")
    tmp.replace(dest)
    return ids.sha(dest)


def publish(root: Path, base: Path, interface: str, *, smoke=False):
    summary, sheets, content = analysis.prepare(root, base, interface)
    folder = root / "tables"
    with _lock(folder):
        report = root / "REPORT.html"
        atomic(report, page(content))
        if smoke:
            atomic(root / "smoke.html", page(content, True))
        files = [report]
        for key, items in sorted(sheets.items()):
            path = folder / (key + ".csv")
            atomic(path, csv_text(items))
            files.append(path)
        meta = root / "summary.json"
        atomic(
            meta,
            json.dumps(
                summary, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
            )
            + "\n",
        )
        files.append(meta)
        guide = root / "README.md"
        atomic(guide, (HERE / "tables.md").read_text())
        files.append(guide)
        return {
            "html": ids.sha(report),
            "evidence": package(root, files),
            "rows": summary["rows"],
        }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("interface")
    cli.add_argument("--smoke", action="store_true")
    print(publish(**vars(cli.parse_args())))
