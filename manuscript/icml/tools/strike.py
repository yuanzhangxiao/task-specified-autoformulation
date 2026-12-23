"""Mark retired portions of the 38-page LaTeX baseline in a separate review PDF.

The old file is rendered from the supplied ICLR archive. Page coordinates are
measured from the top of that particular rendering. Never guess them for a
different version. The ICML text, including local deletions, lives in TeX.
"""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
from statistics import median

import pdfplumber
from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

# The current manuscript carries smaller word edits inline. A passage in these
# ranges is replaced as a whole, even when its ideas occur elsewhere.
TEXT = {
    1: [(239, 468), (708, 736)],
    2: [(396, 470), (592, 630), (708, 736)],
    3: [(405, 594), (694, 736)],
    4: [(103, 116), (141, 179), (202, 310), (566, 665)],
    5: [(170, 270), (385, 418), (445, 736)],
    6: [(78, 116), (149, 187), (328, 502), (520, 736)],
    7: [(78, 736)],
    8: [(208, 736)],
    9: [(370, 736)],
    10: [(303, 398), (531, 666)],
    13: [(105, 736)],
    14: [(102, 269)],
    15: [(116, 736)],
    16: [(101, 455), (601, 736)],
    **{n: [(78, 736)] for n in range(17, 23)},
    37: [(170, 183), (499, 549), (583, 681), (685, 736)],
}
# Some transitions occur in the middle of a line.
PARTS = {
    1: [(233, 184, 334), (233, 428, 472), (700, 440, 508)],
    2: [(585, 366, 508), (700, 329, 508)],
    4: [(95, 359, 508)],
    10: [(524, 454, 508)],
    37: [(141, 312, 508), (152, 108, 236), (162, 423, 508)],
}
# A diagonal indicates an entire removed float or protocol. Do not obscure
# individual cells or draw rules over text in the diagrams.
BLOCKS = {
    2: [(78, 392)],
    3: [(78, 393)],
    5: [(78, 167)],
    8: [(78, 204)],
    9: [(97, 357)],
    14: [(277, 703)],
    16: [(458, 595)],
    **{n: [(78, 736)] for n in range(23, 36)},
    36: [(78, 176)],
    38: [(286, 703)],
}
RED = HexColor("#AA1D38")
INK = HexColor("#44243A")
PAPER = HexColor("#FAF0F1")
BANDS = (
    (1, "Abstract and introduction"),
    (2, "Earlier overview"),
    (3, "Contributions and comparison table"),
    (4, "Related work and problem formulation"),
    (5, "Former objective and method"),
    (6, "Graph representation and fitting"),
    (7, "Selection and experiments"),
    (9, "Earlier experiments and comparisons"),
    (10, "Retained example and revised conclusion"),
    (12, "Earlier references, reconciled in the new bibliography"),
    (13, "Extended related work"),
    (15, "Earlier search and coefficient pruning"),
    (20, "Previous tasks, data and baselines"),
    (22, "Earlier evaluation criteria"),
    (36, "Former language-model protocol"),
    (37, "Retained intervention study"),
    (38, "Retained study and retired reactor comparison"),
)


def segments(page: pdfplumber.page.Page, number: int):
    """Return disjoint glyph runs to cross out, skipping the line numbers."""
    rows = []
    for char in page.chars:
        if not (101 <= char["x0"] < 524 and char["text"].strip()):
            continue
        y = char["top"]
        if not any(a <= y <= b for a, b in TEXT.get(number, [])) and not any(
            abs(y - sy) <= 1.5 and left <= char["x0"] < right
            for sy, left, right in PARTS.get(number, [])
        ):
            continue
        cy = (char["top"] + char["bottom"]) * 0.5
        rows.append((cy, char["x0"], char["x1"]))
    rows.sort()
    while rows:
        y = rows[0][0]
        k = next((i for i, row in enumerate(rows) if row[0] > y + 3.7), len(rows))
        row = rows[:k]
        rows = rows[k:]
        cy = median(r[0] for r in row)
        coords = sorted((a, b) for _, a, b in row)
        a, b = coords[0]
        for x0, x1 in coords[1:]:
            if x0 > b + 9:
                if b - a > 3:
                    yield a, b, cy
                a, b = x0, x1
            else:
                b = max(b, x1)
        if b - a > 3:
            yield a, b, cy


def mark_page(canvas: Canvas, page: pdfplumber.page.Page, number: int) -> None:
    """Typeset a navigation header and vector deletion rules."""
    h = page.height
    canvas.setFillColor(PAPER)
    canvas.roundRect(65, h - 22, 482, 17, 2, stroke=0, fill=1)
    canvas.setFillColor(RED)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawString(72, h - 16.3, "EARLIER TEXT")
    canvas.drawRightString(540, h - 16.3, f"ICLR   /   {number:02d}   of   38")
    canvas.setFillColor(INK)
    canvas.setFont("Helvetica", 8.5)
    canvas.drawString(149, h - 16.3, next(t for end, t in BANDS if number <= end))
    canvas.setStrokeColor(RED)
    canvas.setLineWidth(0.63)
    for left, right, top in segments(page, number):
        canvas.line(left - 0.5, h - top, right + 0.5, h - top)
    for a, b in BLOCKS.get(number, []):
        canvas.setLineWidth(0.95)
        canvas.line(105, h - b, 507, h - a)
        canvas.setFillColor(RED)
        canvas.setFont("Helvetica-Bold", 7.2)
        canvas.saveState()
        canvas.translate(520, h - a)
        canvas.rotate(-90)
        canvas.drawString(0, 0, "REMOVED")
        canvas.restoreState()
    canvas.showPage()


def mark(old: Path, dest: Path) -> None:
    """Annotate the archive, removing stale hyperlink targets."""
    if old.resolve() == dest.resolve():
        raise ValueError("Supply a separate output path")
    with pdfplumber.open(old) as doc, BytesIO() as stream:
        if len(doc.pages) != 38:
            raise ValueError("Expected the 38-page ICLR source rendering")
        anchors = {2: "Figure 1", 9: "Table 4", 37: "Sol", 38: "Table 8"}
        overlay = Canvas(stream, pagesize=(612, 792), invariant=True)
        for i, page in enumerate(doc.pages, 1):
            if (page.width, page.height) != (612, 792):
                raise ValueError("Expected US Letter")
            if i in anchors and anchors[i].replace(" ", "") not in "".join(
                page.extract_text().split()
            ):
                raise ValueError(f"Unexpected pagination at page {i}")
            mark_page(overlay, page, i)
            page.close()
        overlay.save()
        writer = PdfWriter()
        writer.add_metadata({"/Title": "Earlier text with editorial marks"})
        for source, layer in zip(
            PdfReader(old).pages, PdfReader(stream).pages, strict=True
        ):
            target = writer.add_page(
                source, excluded_keys=["/Annots", "/AA", "/Metadata"]
            )
            target.merge_page(layer)
        dest.parent.mkdir(parents=True, exist_ok=True)
        writer.write(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    mark(args.earlier, args.destination)
