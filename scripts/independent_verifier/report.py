"""Generate an offline review with equations, measured trajectories and tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from autoformalism.fitting.public_fitting import _lock
from scripts.formal_evaluation import identity as ids

from . import assessment

HERE = Path(__file__).parent
SUPPLEMENT = "39fecb145e685bcffb67d398df601c25a2ea3b2cd727f262a3b30e778573ed65"
SUMMARY = "f2b9f7954d81c91b9c51434f53855ea79ba327d9cd7b5526de68a92f7a640ee9"
READINGS = (
    "PROTOCOL.md",
    "READING.md",
    "SUPPLEMENT_PLAN.md",
    "SUPPLEMENT_READING.md",
    "specs.json",
    "other_specs.json",
    "roster.json",
    "scope/PLAN.md",
    "scope/NOTES.md",
    "scope/scope.json",
    "controls/PLAN.md",
    "controls/NOTES.md",
    "controls/controls.json",
    "controls/pairs.json",
)


def safe_data(data: dict) -> str:
    """Keep citations, labels and model strings inert inside the JSON script."""
    raw = json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return raw.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")


def render(data: dict, smoke=False) -> str:
    template = (HERE / "report.html").read_text()
    css = (HERE / "report.css").read_text()
    code = (HERE / "report.js").read_text()
    if smoke:
        code += "\n" + (HERE / "smoke.js").read_text()
    return (
        template.replace("@@STYLE@@", css)
        .replace("@@CODE@@", code)
        .replace("@@DATA@@", safe_data(data))
    )


def atomic(path: Path, text: str):
    tmp = path.with_suffix(".partial")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def package(root: Path, reader: Path, summary: dict) -> str:
    """Include only selected results, formal programs and public protocols."""
    files = {
        "REPORT.html": root / "REPORT.html",
        "summary.json": root / "summary.json",
        "catalog.json": root / "catalog.json",
        "assay.json": root / "controls.json",
    }
    for name in (
        "INDEPENDENT_VERIFIER_RESULTS",
        "INDEPENDENT_VERIFIER_PLAN",
        "MEASURED_ROLE_CONTROL",
        "EFFECT_VERIFIER_LANGUAGE",
    ):
        doc = "PHASE_C_" + name + ".md"
        files["docs/" + doc] = ids.PROJECT / "docs" / doc
    for fname in summary["tables"]:
        files[f"tables/{fname}.csv"] = root / "tables" / (fname + ".csv")
    for name in READINGS:
        files["readings/" + name] = reader / name
    path = root / "independent-verifier.zip"
    tmp = path.with_suffix(".partial")
    filesums = {}
    with zipfile.ZipFile(tmp, "w") as z:
        for name, f in sorted(files.items()):
            if f.is_symlink():
                raise ValueError("Linked result file")
            payload = f.read_bytes()
            z.writestr(
                zipfile.ZipInfo(name), payload, compress_type=zipfile.ZIP_DEFLATED
            )
            filesums[name] = hashlib.sha256(payload).hexdigest()
        z.writestr(
            zipfile.ZipInfo("SHA256SUMS.txt"),
            "".join(f"{digest}  {k}\n" for k, digest in filesums.items()),
        )
    with zipfile.ZipFile(tmp) as z:
        if any(hashlib.sha256(z.read(k)).hexdigest() != v for k, v in filesums.items()):
            raise ValueError("Output archive failed verification")
    tmp.replace(path)
    return ids.sha(path)


def publish(root: Path, base: Path, *, portable=False, check_page=False):
    result = assessment.Assessment.load(root, base, SUPPLEMENT)
    summary = result.publish()
    if summary[ids.DIGEST] != SUMMARY:
        raise ValueError("Study changed, review text and figures")
    details = result.details()
    with _lock(root / "delivery"):
        atomic(root / "REPORT.html", render(details))
        print("Report", ids.sha(root / "REPORT.html"), flush=True)
        if portable:
            print("ZIP", package(root, result.s.reader, summary), flush=True)
        if check_page:
            (root / "checks").mkdir(exist_ok=True)
            atomic(root / "checks" / "smoke.html", render(details, True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--base", type=Path, default=Path("output"))
    p.add_argument("--zip", action="store_true")
    p.add_argument("--check-page", action="store_true")
    args = p.parse_args()
    publish(args.root, args.base, portable=args.zip, check_page=args.check_page)
