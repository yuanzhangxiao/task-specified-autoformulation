"""Build and verify a deterministic, flat paper packet without raw search records."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .check import check, sealed


def publish(src: Path, brief: Path, out: Path) -> str:
    raw = (src / "sources.json").read_bytes()
    record = sealed(raw)
    files = {"sources.json": raw, "BRIEF.pdf": brief.read_bytes()}
    for name, digest in record["files"].items():
        path = src / name
        if Path(name).name != name or path.is_symlink() or name in files:
            raise ValueError("Expected distinct regular files")
        files[name] = path.read_bytes()
        if hashlib.sha256(files[name]).hexdigest() != digest:
            raise ValueError("Source material changed")
    buf = io.BytesIO()
    with ZipFile(buf, "w", compression=ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.writestr(
                ZipInfo(name), files[name], compress_type=ZIP_DEFLATED, compresslevel=6
            )
    check(buf)
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.is_symlink() or (out.exists() and out.read_bytes() != buf.getvalue()):
        raise ValueError("Existing packet differs")
    if not out.exists():
        with out.open("xb") as f:
            f.write(buf.getvalue())
    return hashlib.sha256(out.read_bytes()).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("src", "brief", "out"):
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    print(json.dumps({"archive": str(args.out), "sha256": publish(**vars(args))}))
