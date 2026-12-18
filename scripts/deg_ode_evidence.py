"""Aggregate pre-AML blood observations separately from ODE fitting data."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from scripts.deg_blood import save, sha

ROOT = Path("output/deg-study/ode-evidence")
FILE = "watson.xlsx"
URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-026-11269-x/"
    "MediaObjects/41586_2026_11269_MOESM3_ESM.xlsx"
)
DIGEST = "3c29ce0f7111c90420db1693dccb441c9f09e8f3a54c9478570cb31e35b561cb"
MISSING = {"X", "Z"}
Row = dict[str, str]
Clones = dict[str, list[set[str]]]


def source(root: Path, download: bool) -> Path:
    """Verify the exact public supplement before opening any workbook content."""
    path = root / FILE
    if not path.exists() and download:
        raw = subprocess.run(
            ["curl", "-fLsS", "--max-time", "90", URL],
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        if hashlib.sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Unexpected Watson supplement")
        root.mkdir(parents=True, exist_ok=True)
        stage = path.with_suffix(f".{os.getpid()}.part")
        stage.write_bytes(raw)
        stage.replace(path)
    if sha(path) != DIGEST:
        raise ValueError("Changed Watson source")
    return path


def sheet(book: ZipFile, strings: list[str], number: int, columns: str) -> list[Row]:
    """Read cached scalar values from selected columns in this pinned workbook."""
    xml = book.read(f"xl/worksheets/sheet{number + 1}.xml")
    rows = []
    for record in ElementTree.fromstring(xml).iterfind(".//{*}row"):
        row = {}
        for cell in record.iterfind("{*}c"):
            key = cell.attrib["r"].rstrip("0123456789")
            value = cell.findtext("{*}v")
            if value is not None and len(key) == 1 and key in columns:
                row[key] = strings[int(value)] if cell.get("t") == "s" else value
        if row:
            rows.append(row)
    return rows


def read(path: Path) -> tuple[list[Row], list[Row], list[Row]]:
    """Get variant calls, inferred clone assignments and the clinical denominator."""
    with ZipFile(path) as book:
        shared = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
        strings = ["".join(s.itertext()) for s in shared]
        variants = sheet(book, strings, 6, "ABCDKLPT")
        clones = sheet(book, strings, 8, "AC")
        people = sheet(book, strings, 10, "ABCJ")
    if (
        variants[0]["L"] != "Variant depth"
        or clones[0]["C"] != "Variants in clone"
        or people[2]["B"] != "Case or control"
    ):
        raise ValueError("Unexpected worksheet schema")
    return variants[1:], clones[1:], people[3:]


def clinical(rows: list[Row]) -> dict[str, Row]:
    """Keep people with no detected clone in the cohort denominators."""
    people = {r["A"]: r for r in rows}
    if len(people) != len(rows) or {r["B"] for r in rows} != {"CASE", "CONTROL"}:
        raise ValueError("Repeated person or invalid cohort")
    for key, r in people.items():
        if ("C" in r) != (r["B"] == "CASE"):
            raise ValueError("Invalid diagnosis status")
        partner = people.get(r["J"])
        if partner is None and r["B"] == "CASE":
            continue
        if partner is None or partner["J"] != key or partner["B"] == r["B"]:
            raise ValueError("Inconsistent match")
    return people


def architecture(rows: list[Row], people: dict[str, Row]) -> Clones:
    """Keep all branches. The numerical clone label repeats in some people."""
    clones: Clones = {k: [] for k in people}
    for r in rows:
        tokens = [s.strip() for s in r["C"].split(",")]
        if r["A"] not in people or "" in tokens or len(tokens) != len(set(tokens)):
            raise ValueError("Invalid events or unknown person")
        lineage = set(tokens)
        if lineage in clones[r["A"]]:
            raise ValueError("Repeated lineage")
        clones[r["A"]].append(lineage)
    return clones


def draws(
    rows: list[Row], people: dict[str, Row], clones: Clones
) -> dict[tuple[str, str, int], dict[str, int]]:
    """Link each named sequence call to one blood draw and verify event coverage."""
    samples: dict[tuple[str, str, int], dict[str, int]] = defaultdict(dict)
    dates = {}
    observed: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        person, suffix = r["A"].rsplit("_s", 1)
        if person not in people or not suffix.isdigit():
            raise ValueError("Invalid sample")
        age = int(r["B"])
        months = int(r.get("C", "-1"))
        case = people[person]["B"] == "CASE"
        if case and (
            months < 0
            or r["D"] != people[person]["C"]
            or int(r["D"]) - age - months // 12 not in (0, 1)
        ):
            raise ValueError("Inconsistent timing")
        if not case and "C" in r:
            raise ValueError("Unexpected control timing")
        if dates.setdefault(r["A"], (age, months)) != (age, months):
            raise ValueError("Inconsistent draw")
        calls = samples[person, r["A"], months]
        event = r["P"] + "_" + r["T"]
        reads = int(r["L"])
        if event in calls or not 0 < reads <= int(r["K"]):
            raise ValueError("Duplicated call or invalid reads")
        calls[event] = reads
        observed[person].add(event)
    for person, branches in clones.items():
        names = {e for b in branches for e in b if e not in MISSING}
        if {e for e in names if not e.startswith("chr")} != observed[person]:
            raise ValueError("Unmatched sequence event")
    return samples


def counts(best: dict[str, int], ids: list[str]) -> list[int]:
    """Count people once for each nested threshold from one to four."""
    return [sum(best.get(k, 0) >= j for k in ids) for j in range(1, 5)]


def aggregate(variants: list[Row], branches: list[Row], cohort: list[Row]) -> dict:
    """Create descriptive checks. Never combine draws, branches or participants."""
    people = clinical(cohort)
    clones = architecture(branches, people)
    samples = draws(variants, people, clones)
    result = {}
    for role in ("CASE", "CONTROL"):
        ids = [k for k, r in people.items() if r["B"] == role]
        group = {
            "n": len(ids),
            "paired": sum(people[k]["J"] in people for k in ids),
            "any_draw": {},
            "minimum_months_before_diagnosis": {},
        }
        for label, omit in [("inferred", set()), ("named", MISSING)]:
            best = {k: max((len(b - omit) for b in clones[k]), default=0) for k in ids}
            group[label] = counts(best, ids)
        for depth in (1, 3, 5, 10):
            leads = (0, 12, 24, 36, 48, 60) if role == "CASE" else (-1,)
            for lead in leads:
                whole: dict[str, int] = defaultdict(int)
                same: dict[str, int] = defaultdict(int)
                for (k, _, months), calls in samples.items():
                    if people[k]["B"] != role or months < lead:
                        continue
                    present = {e for e, reads in calls.items() if reads >= depth}
                    whole[k] = max(whole[k], len(present))
                    same[k] = max(same[k], *(len(present & b) for b in clones[k]))
                entry = {
                    "same_draw": counts(whole, ids),
                    "same_draw_and_inferred_clone": counts(same, ids),
                }
                if lead <= 0:
                    group["any_draw"][str(depth)] = entry
                else:
                    by_time = group["minimum_months_before_diagnosis"]
                    by_time.setdefault(str(depth), {})[str(lead)] = entry
        result[role] = group
    return result


def prepare(root: Path = ROOT, download: bool = False) -> dict:
    """Rebuild the small aggregates deterministically and verify the source figure."""
    path = source(root, download)
    values = aggregate(*read(path))
    if (
        values["CASE"]["inferred"] != [42, 29, 17, 8]
        or [values[k]["n"] for k in ("CASE", "CONTROL")] != [47, 46]
        or any(v["paired"] != 46 for v in values.values())
    ):
        raise ValueError("Mismatch with the published cohort or Figure 4b")
    save(
        root / "manifest.json",
        {
            "source": URL,
            "doi": "10.1038/s41586-026-11269-x",
            "license": "CC BY 4.0",
            "script": sha(Path(__file__)),
            "sha256": sha(path),
            "use": "Retrospective descriptive checks only, excluded from model fitting",
            "thresholds": [1, 2, 3, 4],
            "unit": "people attaining at least the specified event count",
            "draw_filter": "minimum variant reads and minimum case lead in months",
        },
    )
    save(root / "aggregate.json", values)
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for role, group in prepare(args.root, args.download).items():
        print(role, group["n"], group["inferred"], group["named"])
