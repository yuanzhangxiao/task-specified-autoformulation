"""Build a standalone local comparison from verified post-score receipts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

from scripts.ordered_assessment import storage

TEMPLATE = Path(__file__).with_name("report.html")
GROUPS = (
    "pulse",
    "mixed",
    "small_gain",
    "small_command",
    "weak_training",
    "step",
    "unexcited",
    "tied",
)
PROB = ("p_effect", "joint_effect", "p_history", "joint_history")


def _rows(raw: str) -> list:
    """Deliberately omit identifiers and unvalidated strings from the HTML."""
    rows = []
    for row in csv.DictReader(raw.splitlines()):
        forecast = [float(row[c]) if row[c] else None for c in PROB]
        ranks = [int(row[c]) for c in ("depth", "joint_depth", "reserve_depth")]
        if not all(f is None or (math.isfinite(f) and 0 <= f <= 1) for f in forecast):
            raise ValueError("Invalid conditional probabilities")
        if any(v not in (0, 1, 2) for v in ranks):
            raise ValueError("Invalid decision")
        rows.append(
            [
                GROUPS.index(row["regime"]),
                ("N", "C", "H").index(row["class"]),
                *ranks,
                *forecast,
            ]
        )
    return rows


def _js(payload: dict) -> str:
    text = json.dumps(
        payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    )
    return text.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")


def run(root: Path, first: str, second: str, third: str, audit: str) -> Path:
    ledger = storage.read(root / "report/score-receipt.json", first)
    b = storage.read(root / "confirm/score.json", second)
    c = storage.read(root / "last/score.json", third)
    a = storage.read(root / "report/summary.json", ledger["summary"])
    rep = storage.read(root / "confirm/scores/summary.json", b["summary"])
    last = storage.read(root / "last/summary.json", c["summary"])
    check = storage.read(root / "noise-audit/summary.json", audit)
    if (
        check["order"] != ["independent", "likelihood", "reserve"]
        or check["designs"] != 336
        or check["before"]
        != [last["all"][key]["false_influence"] for key in check["order"]]
    ):
        raise ValueError("Different noise audit")
    table = root / "last/cases.csv"
    if table.is_symlink():
        raise ValueError("Linked case input")
    data = table.read_bytes()
    if hashlib.sha256(data).hexdigest() != c["table"]:
        raise ValueError("Different final table")
    rows = _rows(data.decode("utf8"))
    if (a["all"]["n"], rep["all"]["n"], last["all"]["reserve"]["n"], len(rows)) != (
        1008,
        1152,
        1152,
        1152,
    ):
        raise ValueError("Incomplete assessment study")
    payload = {
        "cases": rows,
        "audit": check,
        "last": last,
        "first": a["primary"],
        "second": [rep["brier_difference"], rep["detection_difference"]],
    }
    template = TEMPLATE.read_text(encoding="utf8")
    if template.count("__DATA__") != 1 or re.search(r"<script [^>]*src=", template):
        raise ValueError("Invalid standalone template")
    path = root / "REPORT.html"
    if path.is_symlink():
        raise ValueError("Linked report")
    text = template.replace("__DATA__", _js(payload))
    if path.exists() and path.read_text(encoding="utf8") != text:
        raise ValueError("Existing report differs. Use a new output directory.")
    if not path.exists():
        path.write_text(text, encoding="utf8")
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    for k in ("first", "second", "third", "audit"):
        p.add_argument("--" + k, required=True)
    print(run(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
