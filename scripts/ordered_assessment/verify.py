"""Check the evidence ZIP without extraction. Recount from rows using Python alone."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from zipfile import ZipFile

if __package__:
    from .brief import EVIDENCE
else:
    from brief import EVIDENCE


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def require(valid: bool, what: str) -> None:
    if not valid:
        raise ValueError(what)


def sealed(raw: bytes, expected: str) -> dict:
    doc = json.loads(raw)
    require(doc.pop("artifact_sha256") == expected, "Wrong record")
    plain = json.dumps(doc, sort_keys=True, allow_nan=False).encode()
    require(sha(plain) == expected, "Altered record")
    return doc


def rows(raw: bytes, compressed=False):
    return csv.DictReader(
        io.StringIO((gzip.decompress(raw) if compressed else raw).decode())
    )


class Counts:
    def __init__(self):
        self.matrix = [[0, 0, 0] for _ in range(3)]
        self.seen = set()

    def add(self, identity, label: str, depth: str):
        require(identity and identity not in self.seen, "Duplicate system")
        require(label in ("N", "C", "H") and depth in ("0", "1", "2"), "Invalid vote")
        self.seen.add(identity)
        self.matrix["NCH".index(label)][int(depth)] += 1

    def check(self, outcome):
        a, b, c = self.matrix
        require(self.matrix == outcome["matrix"], "Recount disagrees with matrix")
        total = sum(a + b + c)
        facts = {
            "ban_power": (sum(b[1:] + c[1:]), sum(b + c)),
            "memory_power": (c[2], sum(c)),
            "false": (a[1] + a[2] + b[2], total),
            "silent": (a[0] + b[0] + c[0], total),
            "single": (a[2] + b[2] + c[2], total),
        }
        for k, pair in facts.items():
            require((outcome[k]["k"], outcome[k]["n"]) == pair, f"Disagrees on {k}")
        return {k: f"{x}/{n}" for k, (x, n) in facts.items()}


def trials(table, grouping, column, unit, truth, stats):
    """One underlying draw per condition. Enforce all control denominators."""
    counts = defaultdict(Counts)
    for row in table:
        counts[tuple(row[k] for k in grouping)].add(row[unit], row[truth], row[column])
    require(counts.keys() == stats.keys(), "Condition set differs")
    return {key: c.check(stats[key]["primary"]) for key, c in counts.items()}


def recount(doc: dict, read):
    """Reconstruct decisions separately from the official scoring implementation."""
    first = Counts()
    errors = []
    n95 = wrong = 0
    for r in rows(read("first.csv")):
        first.add(r["id"], r["label"], r["ordered"])
        require(r["survive"] == "NCH"[int(r["ordered"]) :], "Different survivor set")
        if not r["withheld"]:
            scores = [float(r["p_" + k]) for k in "NCH"]
            target = "NCH".index(r["label"])
            errors.append(sum((v - (j == target)) ** 2 for j, v in enumerate(scores)))
            if max(scores) >= 0.95:
                n95 += 1
                wrong += int(scores.index(max(scores)) != target)
    a = doc["blind"]["overall"]
    diag = a["diagnostics"]["disclosed"]
    require(len(errors) == diag["n"], "Wrong number of issued probabilities")
    require(
        math.isclose(math.fsum(errors) / len(errors), diag["brier"], abs_tol=1e-12),
        "Different Brier score",
    )
    require(
        (wrong, n95) == (diag["confident_wrong"]["k"], diag["confident_wrong"]["n"]),
        "Different calibration",
    )
    one = first.check(a["primary"])
    two = trials(
        rows(read("second.csv")),
        ["noise"],
        "permutation",
        "block",
        "label",
        {(k,): z for k, z in doc["exchange"]["noise"].items()},
    )
    sims = trials(
        rows(read("simulation.csv.gz"), True),
        ["scenario", "menu"],
        "ordered",
        "within_scenario",
        "truth",
        {(s, m): v for s, j in doc["simulation"].items() for m, v in j.items()},
    )
    stress = trials(
        rows(read("stress.csv.gz"), True),
        ["law"],
        "permutation",
        "system",
        "truth",
        {(k,): z for k, z in doc["stress"].items()},
    )
    scales = defaultdict(Counter)
    for r in rows(read("prior.csv.gz"), True):
        cell = scales[r["strength"]]
        cell["total"] += 1
        cell["excluded"] += int(r["truth"] not in r["survive"])
        cell["narrow"] += int(len(r["survive"]) < 3)
        cell["singleton"] += int(len(r["survive"]) == 1)
        cell["minimal"] += int(r["minimal_resolved"])
    require(scales.keys() == doc["prior"].keys(), "Different priors")
    for k, c in scales.items():
        z = doc["prior"][k]
        for tag in ("excluded", "narrow", "singleton", "minimal"):
            v = z["minimal"] if tag == "minimal" else z["robust"][tag]
            require((v["k"], v["n"]) == (c[tag], c["total"]), "Different prior count")
    ds = list(rows(read("designs.csv")))
    template = doc["design"]["presentations"]
    require(
        len(ds) == template["pairs"]
        and len({r["presentation"] for r in ds}) == template["tasks"],
        "Incomplete design audit",
    )
    for col, limit, tag in [
        ("current", 1, "current"),
        ("history", 1, "history"),
        ("permutations", 40, "group"),
        ("history_permutations", 40, "lag_group"),
    ]:
        require(
            sum(int(r[col]) >= limit for r in ds) == template[tag],
            "Different design count",
        )
    return {
        "first": one,
        "first_high_confidence_errors": [wrong, n95],
        "second_by_law": {k[0]: v["false"] for k, v in two.items()},
        "simulation_cells": len(sims),
        "stress_cells": len(stress),
        "scales": len(scales),
        "design_pairs": len(ds),
    }


def verify(archive: Path | BinaryIO) -> dict:
    """Verify checksums, links to the original receipts and the main score matrices."""
    with ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "Duplicate member")
        for name in names:
            path = PurePosixPath(name)
            require(
                not path.is_absolute()
                and ".." not in path.parts
                and "\\" not in name
                and str(path) == name,
                "Unsafe archive name",
            )
        digest = "".join(
            f"{sha(z.read(n))}  {n}\n" for n in sorted(names) if n != "SHA256SUMS"
        )
        require(digest.encode() == z.read("SHA256SUMS"), "Checksum mismatch")
        doc = sealed(z.read("evidence/summary.json"), EVIDENCE)
        sealed(z.read("evidence/plan.json"), doc["plan"])

        def read(name):
            return z.read("evidence/" + name)

        for name, h in doc["exports"].items():
            require(sha(read(name)) == h, "Export mismatch")
        for phase in ("blind", "exchange"):
            reg = doc["receipts"][phase]
            for name in ("issued", "assessed"):
                sealed(z.read(f"{phase}/{name}.json"), reg[name])
            for name in ("protocol", "manifest", "submission", "scores"):
                require(
                    sha(z.read(f"{phase}/{name}.json")) == reg[name], "Receipt mismatch"
                )
            protocol = json.loads(z.read(f"{phase}/protocol.json"))
            for name in ("truth", "registration"):
                require(
                    sha(z.read(f"{phase}/{name}.json")) == protocol[name],
                    "Key mismatch",
                )
            for key, h in json.loads(z.read(f"{phase}/manifest.json")).items():
                require(
                    sha(z.read(f"{phase}/public/{key}.json")) == h, "Missing packet"
                )
        return recount(doc, read)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    print(json.dumps(verify(p.parse_args().archive), indent=2))


if __name__ == "__main__":
    main()
