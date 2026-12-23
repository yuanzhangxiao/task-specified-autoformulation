"""Assemble editable ICML projects from the manuscript and two local archives.

Run from a directory with no TeX configuration overrides. Use the known source
hashes only. No external file from an uploaded ZIP is executed as a program.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
STEM = "autoformalism-icml-2027"
STYLE = "52384a2a4f32e562755e44ced55a58f857f8706425f2f04904190f613531801e"
EARLIER = "01777da41cf079e92a2889f5a8b3a2a807a1524c87652facb02387bafbd907ac"
FILES = (
    "algorithm.sty",
    "algorithmic.sty",
    "fancyhdr.sty",
    "icml2027.bst",
    "icml2027.sty",
)
MARK = re.compile(r"\\(Add|Del|RevNote|BeginNew|EndNew|RevKey|OldArchive)\b")
README = """Open main.tex for the clean manuscript or tracked.tex for the comparison.
Compile with pdfLaTeX and BibTeX, or use latexmk -pdf.
The link on the first page opens a change map after the revised paper.
Edit the TeX files under sections. Both editions use the same sources.
The appendix of earlier pages is a fixed comparison with the supplied ICLR file.
This author project contains superseded material. Use the separate clean
source package when sharing the current manuscript on its own.
"""


def argument(text: str, start: int) -> tuple[str, int]:
    """Read one balanced braced argument, preserving escaped braces in math."""
    if text[start : start + 1] != "{":
        raise ValueError(f"Expected a braced review argument at {start}")
    depth, i = 1, start + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
        i += 1
    raise ValueError("Unclosed review argument")


def clean_tex(text: str) -> str:
    """Remove the explicit revision vocabulary used here, not arbitrary LaTeX."""
    text = text.replace(r"\input{revision}" + "\n", "")
    out = []
    start = 0
    while match := MARK.search(text, start):
        pos = match.start()
        out.append(text[start:pos])
        start = match.end()
        tag = match[1]
        if tag in ("Add", "Del", "RevNote"):
            value, start = argument(text, start)
            if tag == "RevNote":
                _, start = argument(text, start)
            if tag == "Add":
                out.append(clean_tex(value))
            if tag == "Del":
                while text[start : start + 1] in (" ", "\t"):
                    start += 1
        if (
            (pos == 0 or text[pos - 1] == "\n")
            and tag != "Add"
            and text[start : start + 1] == "\n"
        ):
            start += 1
    out.append(text[start:])
    return "".join(out)


def guard(path: Path, digest: str) -> None:
    """An exact edition is required for the deletion geometry."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unrecognized archive {path.name}")


def earlier_assets(archive: Path, tmp: Path) -> tuple[bytes, bytes]:
    """Build the comparison in isolation, correcting two header spans."""
    from strike import mark

    guard(archive, EARLIER)
    with ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            path = tmp / info.filename
            if not path.resolve().is_relative_to(tmp.resolve()):
                raise ValueError("Unexpected source member")
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(z.read(info))
    table = tmp / "sections/experiment.tex"
    old = rb"\multicolumn{8}{@{}l}"
    if table.read_bytes().count(old) != 2:
        raise ValueError("Earlier table has changed")
    table.write_bytes(table.read_bytes().replace(old, rb"\multicolumn{5}{@{}l}"))
    subprocess.run(
        [
            "latexmk",
            "-norc",
            "-pdf",
            "-pdflatex=pdflatex -no-shell-escape %O %S",
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-file-line-error",
            "___main.tex",
        ],
        cwd=tmp,
        check=True,
    )
    mark(tmp / "___main.pdf", tmp / "previous.pdf")
    # Preserve the original vector plot. Outline its non-Type-1 lettering so
    # the ICML reading copy can be checked with pdffonts.
    subprocess.run(
        [
            "gs",
            "-q",
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=pdfwrite",
            "-dNoOutputFonts",
            "-sOutputFile=case.pdf",
            "figures/fig_case_study.pdf",
        ],
        cwd=tmp,
        check=True,
    )
    return (tmp / "previous.pdf").read_bytes(), (tmp / "case.pdf").read_bytes()


def emit(dest: Path, files: dict[str, bytes]) -> None:
    """Use a closed list of members and omit machine-specific file metadata."""
    with ZipFile(dest, "w") as z:
        for name, data in sorted(files.items()):
            info = ZipInfo(name, (2026, 12, 23, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    print(dest, len(files), "files")


def package(style: Path, earlier: Path, figures: Path, dest: Path) -> None:
    """Build the dual-edition author archive and the standalone clean source."""
    guard(style, STYLE)
    dest.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        previous, case = earlier_assets(earlier, Path(tmp))
    with ZipFile(style) as z:
        base = {name: z.read(name) for name in FILES}
    base["references.bib"] = (ROOT / "references.bib").read_bytes()
    base["figures/fig_case_study.pdf"] = case
    for fig in ["pulse", "insulin", "frequency", "training"]:
        base[f"figures/{fig}.pdf"] = (figures / f"{fig}.pdf").read_bytes()
    author = dict(base)
    author["README.txt"] = README.encode()
    author["review/previous.pdf"] = previous
    for name in ["revision.tex", "tracked.tex", "review/index.tex"]:
        author[name] = (ROOT / name).read_bytes()
    clean = dict(base)
    for path in [ROOT / "main.tex", *sorted((ROOT / "sections").glob("*.tex"))]:
        key = path.relative_to(ROOT).as_posix()
        author[key] = path.read_bytes()
        src = clean_tex(author[key].decode())
        if key == "main.tex":
            src = (
                "% ICML 2027. Compile with pdfLaTeX and BibTeX.\n"
                + src.split("\n", 1)[1]
            )
        if MARK.search(src) or "review/" in src:
            raise ValueError(f"Unexpected review content in {key}")
        clean[key] = src.encode()
    emit(dest / f"{STEM}-source.zip", author)
    emit(dest / f"{STEM}-clean-source.zip", clean)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("icml_zip", "iclr_zip", "figures", "destination"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    package(args.icml_zip, args.iclr_zip, args.figures, args.destination)
