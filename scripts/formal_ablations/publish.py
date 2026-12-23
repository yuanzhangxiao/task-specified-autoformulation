"""Publish an offline comparison from a sealed, complete review collection."""

from __future__ import annotations

import argparse
import hashlib
import io
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.formal_evaluation import identity as ids
from scripts.formal_tasks.report import _add, _csv, _json, _publish

from . import collection, design, figures, tables

ASSETS = Path(__file__).parent
ROOT = design.OUTPUT / "review"


def render(data: dict) -> str:
    """Embed only inert JSON. The viewer always uses text nodes for expressions."""
    template = (ASSETS / "index.html").read_text()
    payload = (
        _json(data)
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("&", r"\u0026")
    )
    for key, item in (
        ("@STYLE@", (ASSETS / "style.css").read_text()),
        ("@VIEWER@", (ASSETS / "viewer.js").read_text()),
        ("@DATA@", payload),
    ):
        if template.count(key) != 1:
            raise ValueError("Ambiguous viewer template")
        template = template.replace(key, item)
    return template


def _export_rows(
    archive: ZipFile, member: str, stream: Iterator[dict]
) -> tuple[int, str]:
    """Bound memory when exporting all predictions at their recorded precision."""
    info = ZipInfo(member)
    info.compress_type = ZIP_DEFLATED
    digest = hashlib.sha256()
    block = []
    columns = None
    count = 0
    with archive.open(info, "w") as handle:

        def flush() -> None:
            nonlocal count
            text = _csv(block)
            raw = (text if count == 0 else text.split("\n", 1)[1]).encode("utf-8")
            handle.write(raw)
            digest.update(raw)
            count += len(block)
            block.clear()

        for row in stream:
            if columns is None:
                columns = list(row)
            if list(row) != columns:
                raise ValueError("Inconsistent columns in " + member)
            block.append(row)
            if len(block) == 1024:
                flush()
        if block:
            flush()
    if not count:
        raise ValueError("No records in " + member)
    return count, digest.hexdigest()


def _expected(data: dict) -> dict:
    s = data["analysis"]
    n = len(data["order"])
    cases = len(data["cases"])
    terms = list(s["checks"]["frozen"].values())
    diag = [s[k]["arms"]["frozen"]["matches"] for k in ("train", "val")]
    return {
        "summary": 2 * n,
        "presentations": 2 * n * cases,
        "by_presentation": 2 * cases * len(data["contrasts"]),
        "by_panel": sum(r["panels"] for r in terms) * len(data["contrasts"]),
        "turning_points": n * sum(m["order"][1] for m in diag),
        "paired": sum(
            bool(group["variants"])
            for k in ("train", "val")
            for pair in s[k]["pairs"].values()
            for group in pair["subsets"].values()
        ),
        "targets": n * sum(r["histories"] for r in terms),
        "criteria": n * sum(m["individual"][1] for m in diag),
        "contrasts": n * sum(m["contrast"][1] for m in diag),
        "trajectories": sum(r["scored_samples"] + r["histories"] for r in terms),
        "prefit": cases,
        "decisions": len(s["expansions"]["sites"]),
        "operations": 9 * len(s["expansions"]["sites"]),
    }


def bundle(data: dict, html: str) -> tuple[bytes, dict]:
    expected = _expected(data)
    stats = data["analysis"]
    names = ("training", "issued", "scored", "arithmetic", "equations")
    counts, hashes = {}, {}
    raw = io.BytesIO()
    with ZipFile(raw, "w") as output:
        for name, stream in tables.tables(data).items():
            key = f"{name}.csv"
            counts[name], hashes[key] = _export_rows(output, key, stream)
        if counts != expected:
            raise ValueError(f"Incomplete export {counts} vs {expected}")
        assets = {
            **figures.graphics(data),
            "REPORT.html": html,
            "README.md": (ASSETS / "FIELDS.md").read_text(),
            "analysis.json": _json(stats),
            "equations.json": _json(data["equations"]),
            "protection.json": _json(data["traces"]),
        }
        for name, asset in assets.items():
            hashes[name] = _add(output, name, asset)
        manifest = {
            "cohort": {k: stats[k] for k in names},
            "study": stats[ids.DIGEST],
            "collection": data[ids.DIGEST],
            "rows": counts,
            "sha256": hashes,
        }
        _add(output, "manifest.json", _json(manifest))
    with ZipFile(raw) as saved:
        if (
            set(saved.namelist()) != set(hashes) | {"manifest.json"}
            or saved.testzip() is not None
            or any(
                hashlib.sha256(saved.read(k)).hexdigest() != h
                for k, h in hashes.items()
            )
        ):
            raise ValueError("Bad archive or checksum mismatch")
    return raw.getvalue(), manifest


def publish(receipt: str, folder: Path) -> dict:
    data = collection.read(receipt)
    html = render(data)
    content, manifest = bundle(data, html)
    folder.mkdir(exist_ok=True, parents=True)
    _publish(folder, "REPORT.html", html.encode())
    _publish(folder, "COMPARISONS.zip", content)
    with ZipFile(io.BytesIO(content)) as archive:
        for key in (
            "summary.csv",
            "paired.csv",
            "presentations.csv",
            "manifest.json",
            *(k for k in archive.namelist() if k.endswith((".png", ".svg"))),
        ):
            _publish(folder, key, archive.read(key))
    return ids.write(
        folder / "published.json",
        {
            "collection": receipt,
            "study": manifest["study"],
            "archive": ids.sha(folder / "COMPARISONS.zip"),
            "html": ids.sha(folder / "REPORT.html"),
            "builder": design.sources("publish", "tables", "figures"),
            "assets": {
                k: ids.sha(ASSETS / k)
                for k in ("FIELDS.md", "index.html", "style.css", "viewer.js")
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    print(publish(args.collection, args.out))
