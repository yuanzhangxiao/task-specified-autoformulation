"""Build a deterministic offline report package from the finished diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

from . import report, verify

OUTPUTS = (
    "REPORT.html",
    "comparison.png",
    "rivalry.png",
    "controls.csv",
    "effects.csv",
    "proposals.csv",
    "curves.json",
    "evidence.json",
    "summary.json",
)
HERE = Path(__file__).parent
DOCS = HERE.parents[1] / "docs"
ARCHIVE = "mechanism-effects.zip"
README = """What do the fitted equations actually do?

Open REPORT.html offline. Choose a system, a fitted equation, a source and a
target. The time slider links the original observation and the control experiments.
The report is self-contained and displays smaller plotting copies of the data.

Start with PHASE_C_MECHANISM_EFFECTS_RESULTS.md for the experiment. See THEORY
for the argument and REPLAY for a data dictionary and the original study pipeline.
Curves are training data and computed model sensitivities. No held-out data.
The independent answers in this package are for audit only.

The portable checks read the ZIP directly, with no need to rebuild a model.
Use a trusted copy of the scripts and compare the digest with the one from
the author or the experiment log before running any code from this package.

  python verify.py mechanism-effects.zip SHA256
  python replay.py mechanism-effects.zip SHA256 --panel-only
  python replay.py mechanism-effects.zip SHA256

Replace SHA256 with the expected 64 hexadecimal digits. The first check needs
only Python 3.10 or newer. The last two also need NumPy and CasADi. They solve
the fitted equations with the public inputs and the fixed preparation. Replaying
an equation does not require access to any validation or test outcomes.
"""


def collect(folder: Path) -> dict[str, bytes]:
    files = {name: (folder / name).read_bytes() for name in OUTPUTS}
    files["README.txt"] = README.encode()
    for k in ("verify.py", "replay.py", "review.json"):
        files[k] = (HERE / k).read_bytes()
    for kind in ("PLAN", "EXTENSION", "THEORY", "RESULTS", "REPLAY"):
        name = "PHASE_C_MECHANISM_EFFECTS_" + kind + ".md"
        files[name] = (DOCS / name).read_bytes()
    return files


def snapshot(files: dict[str, bytes]) -> bytes:
    """Pin file metadata and order. The manifest never includes its own digest."""
    if not files or any(
        not k or k in ("SHA256SUMS", ".", "..") or any(ch in k for ch in "\r\n\0/\\")
        for k in files
    ):
        raise ValueError("Provide flat archive names")
    digest = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items())
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in sorted((files | {"SHA256SUMS": digest.encode()}).items()):
            item = zipfile.ZipInfo(k)
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, v, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    return buf.getvalue()


def publish(folder: Path):
    data = snapshot(collect(folder))
    sha = hashlib.sha256(data).hexdigest()
    file = folder / ARCHIVE
    report.save(file, data)
    summary = verify.verify(file, sha)
    report.save(folder / (ARCHIVE + ".sha256"), f"{sha}  {ARCHIVE}\n".encode())
    return {"sha256": sha, "bytes": len(data), "checked": summary}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(json.dumps(publish(cli.parse_args().folder), indent=2))
