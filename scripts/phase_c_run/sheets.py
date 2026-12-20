"""CSV summaries of verified results with inert public labels."""

import csv
from pathlib import Path


def cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "@", "-")):
        return "'" + value
    return value


def write(path: Path, header: str, rows: list[list]) -> None:
    with path.open("w", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(header.split())
        out.writerows([cell(x) for x in row] for row in rows)
