"""Export the scored Milestone 4 evidence with an explicit allowlist."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.formal_evaluation import identity as ids

from . import audit, report, tabulate, verify

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PDF_SHA256 = "1180999e7a58578b33751a531225bcb11cb7352dab69fe07a8d30847f1472bfd"
HTML_SHA256 = "5e13c066077a6224364420b3e0ba9086ffd72ea2722e19e41b7cd2febbcd08ab"
DOCS = (
    "ORDERED_ASSESSMENT_PLAN",
    "ORDERED_BLIND_RECEIPT",
    "ORDERED_EXCHANGE_PLAN",
    "ORDERED_EXCHANGE_RECEIPT",
    "ORDERED_SCALE_PLAN",
    "ORDERED_THEORY",
    "ORDERED_PRIOR",
    "ORION_ASSESSMENT",
    "ORION_EXCHANGE",
    "ORDERED_RESULTS",
    "ORDERED_REPLAY",
)
SETTINGS = ("assessment", "exchange", "scale", "receipts")


def study_files(root: Path, first: Path, second: Path, pdf: Path, html: Path):
    """List only study exports, arithmetic receipts and released synthetic records."""
    folder = root / "evidence"
    data, _ = report.read(folder)
    ids.read(folder / "plan.json", data["plan"])
    if ids.sha(pdf) != PDF_SHA256 or ids.sha(html) != HTML_SHA256:
        raise ValueError("Different brief or dashboard")
    algorithm = "docs/PHASE_C_ORDERED_ALGORITHM.tex"
    files = {
        "REPORT.html": html,
        "BRIEF.pdf": pdf,
        "README.md": HERE / "READ_EVIDENCE.md",
        "verify.py": HERE / "verify.py",
        "brief.py": HERE / "brief.py",
        algorithm: PROJECT / algorithm,
    }
    for n in ("plan.json", "summary.json", *data["exports"]):
        files["evidence/" + n] = folder / n
    for name in DOCS:
        n = f"docs/PHASE_C_{name}.md"
        files[n] = PROJECT / n
    for name in SETTINGS:
        n = f"configs/phase_c_ordered_{name}_v1.json"
        files[n] = PROJECT / n
    for phase, provider in [("blind", first), ("exchange", second)]:
        panel = audit.verified(root, provider, phase)
        for n in ("assessed.json", "issued.json", "submission.json"):
            files[f"{phase}/{n}"] = root / phase / n
        for n in ("protocol.json", "manifest.json"):
            files[f"{phase}/{n}"] = provider / n
        files[phase + "/scores.json"] = provider / "scored" / "summary.json"
        for n in ("registration.json", "truth.json"):
            files[f"{phase}/{n}"] = provider / "private" / n
        for key in panel.members:
            n = f"public/{key}.json"
            files[phase + "/" + n] = provider / n
    return files


def pack(files: dict[str, Path]) -> bytes:
    """Use stable timestamps and order, including on deterministic resume."""
    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:

        def emit(k, b):
            info = ZipInfo(k, (2026, 12, 23, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, b, compress_type=ZIP_DEFLATED, compresslevel=6)

        hashes = []
        for k, v in sorted(files.items()):
            if v.is_symlink() or not v.is_file() or k == "SHA256SUMS":
                raise ValueError("Missing or unexpected archive member")
            raw = v.read_bytes()
            emit(k, raw)
            hashes.append(f"{verify.sha(raw)}  {k}\n")
        emit("SHA256SUMS", "".join(hashes).encode())
    return stream.getvalue()


def run(root: Path, first: Path, second: Path, pdf: Path, html: Path, out: Path):
    files = study_files(root, first, second, pdf, html)
    raw = pack(files)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Validate before publishing a write-once result.
    check = verify.verify(io.BytesIO(raw))
    return {
        "files": len(files) + 1,
        "digest": tabulate.write_once(out, raw),
        "recount": check,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "first", "second", "pdf", "html", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))


if __name__ == "__main__":
    main()
