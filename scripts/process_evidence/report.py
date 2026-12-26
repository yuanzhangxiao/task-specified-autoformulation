"""Create an offline, replayable comparison from sealed development records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
import zipfile
from dataclasses import fields
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.joint_construction.report import encode
from scripts.joint_construction.training import Sources

from . import figure, records


def render(data: dict) -> str:
    """Embed the checked series once, with no network dependencies."""
    source = Path(__file__).parent
    html = (source / "reader.html").read_text(encoding="utf-8")
    js = (source / "reader.js").read_text(encoding="utf-8")
    return html.replace("/*READER*/", js).replace("/*DATA*/", encode(data))


def cell(v):
    if isinstance(v, (list, dict, tuple)):
        return encode(v)
    if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + v
    return v


def tabular(rows: list[dict]) -> bytes:
    stream = io.StringIO(newline="")
    if not rows:
        raise ValueError("An empty table cannot document a comparison")
    cols = list(rows[0])
    writer = csv.DictWriter(stream, cols, lineterminator="\n")
    writer.writeheader()
    for item in rows:
        ids.exact(item, set(cols))
        writer.writerow({k: cell(v) for k, v in item.items()})
    return stream.getvalue().encode()


def tables(data: dict) -> dict[str, bytes]:
    """Produce machine-readable comparisons without repeating raw curves."""
    events = []
    grades = []
    table = []
    language = []
    for system in data["systems"]:
        name = system["system"]
        models = system["trials"]
        for arm, entry in system["table"].items():
            key = entry["key"]
            trial = models[key]
            table.append(
                {
                    "system": name,
                    "choice": arm,
                    "id": trial["label"],
                    "slot": key,
                    "training_nmse": entry["loss"],
                    "validation_nmse": entry["validation"],
                    "automatic": entry["grade"],
                    "supported": entry["supported"],
                    "independent_equation_review": trial["review"]["verdict"],
                    "conditional_replay_only": trial["conditions"]["conditional"],
                    "fallbacks": entry["fallbacks"],
                    "max_solver_sd": entry["solver_max"],
                }
            )
        for row in system["events"]:
            for out, v in row["per_output"].items():
                events.append(
                    {k: w for k, w in row.items() if k != "per_output"}
                    | {"output": out, "output_nmse": v}
                )
        for n, t in models.items():
            for g in t["grades"]:
                grades.append(
                    {
                        "system": name,
                        "id": t["label"],
                        "model": n,
                        "citation": g["citation"],
                        "kind": g["kind"],
                        "source": g["source"],
                        "target": g["target"],
                        "status": g["status"],
                        "text": g["quote"],
                    }
                )
        language.extend({"system": name, **q} for q in system["survey"])
    return {
        "choices.csv": tabular(table),
        "events.csv": tabular(events),
        "requirements.csv": tabular(grades),
        "interpretation.csv": tabular(language),
    }


def archive(docs: dict[str, bytes]) -> bytes:
    """Keep identical payloads byte-identical across resumed builds."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for fname, data in sorted(docs.items()):
            if not fname or "/" in fname or "\\" in fname or fname in (".", ".."):
                raise ValueError("Use a flat review bundle")
            entry = zipfile.ZipInfo(fname, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            package.writestr(
                entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=8
            )
    return buf.getvalue()


README = """Process evidence on nine clean development systems, 26 December 2026

Open REPORT.html locally. The quick comparison.png shows two selected examples.
All plots are embedded in the report. Select a system and a comparison
equation. The 16 fitting events and the four later validation events use the
same fitted coefficients. All measured starts were permitted by the task.

choices.csv contains each policy, output role and selected equation.
events.csv has one row per requested policy, event and target. Each policy is
evaluated on the same events. Average output_nmse within event before averaging
events and systems. Do not count a repeated policy or target as a new event.
requirements.csv gives the enhanced strict findings on each exported equation.
interpretation.csv evaluates property presence in a statement. This does not
test attachment to the right variable. The second question is an audit only.
evidence.json contains the unrounded equations, graph parameters, measurement
scales, judgments, aggregate checks and identifiers. The large arrays appear
only in REPORT.html. SHA256SUMS covers every other file.

To independently recompute the scores, run the verifier from a trusted
checkout with the separately published ZIP hash and Python 3.10 or newer.
python -I -S scripts/process_evidence/verify_package.py process-evidence.zip HASH
The package includes a copy of this standard-library script for inspection.

The AI reader inspected anonymous equations and training curves. It had prior
experience with these tasks. This is neither expert adjudication nor evidence
that the hidden states are uniquely identified. There are no private or official
test data, credentials or raw generation logs here.
"""


def files(data: dict) -> dict[str, bytes]:
    compact = {k: v for k, v in data.items() if k != "systems"}
    compact["systems"] = [
        {
            k: v
            for k, v in s.items()
            if k not in ("training", "validation", "events", "summary_votes")
        }
        for s in data["systems"]
    ]
    docs = {
        "REPORT.html": render(data).encode(),
        "README.txt": README.encode(),
        "verify_package.py": Path(__file__).with_name("verify_package.py").read_bytes(),
        "evidence.json": (
            json.dumps(
                compact, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=False
            )
            + "\n"
        ).encode(),
        **tables(data),
    }
    if len(figure.biggest(data["systems"])) == 2:
        docs["comparison.png"] = figure.draw(data)
    docs["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(docs.items())
    ).encode()
    return docs


def save(path: Path, content: bytes) -> None:
    """Replace a derived view atomically. The input commitments are immutable."""
    if path.is_symlink():
        raise ValueError("No linked output")
    if path.exists() and path.read_bytes() == content:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as partial:
        partial.write(content)
    os.replace(partial.name, path)


def publish(root: Path, data: dict) -> str:
    docs = files(data)
    for name, body in docs.items():
        save(root / name, body)
    z = archive(docs)
    save(root / "process-evidence.zip", z)
    return hashlib.sha256(z).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "root", "reader"):
        parser.add_argument(field, type=Path)
    for item in fields(records.Pins):
        parser.add_argument(item.name)
    parser.add_argument("--stationary", nargs=2, metavar=("FOLDER", "SHA256"))
    a = parser.parse_args()
    pins = records.Pins(**{f.name: getattr(a, f.name) for f in fields(records.Pins)})
    extra = (Path(a.stationary[0]), a.stationary[1]) if a.stationary else None
    data = records.collect(Sources.at(a.base, a.root), a.reader, pins, extra)
    print(data["policies"]["combined"])
    print(publish(a.root, data))


if __name__ == "__main__":
    main()
