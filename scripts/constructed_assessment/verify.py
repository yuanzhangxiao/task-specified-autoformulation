"""Recount the original blind submission in the evidence ZIP. Standard library only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from statistics import NormalDist
from zipfile import ZipFile

PIN = "baac0c0133930b1f17740e30c4e10aaba34381c26fed1853c99927353e2d0727"
PROTOCOL = "d783aff2ae36c1872c886f73bded84268fc0a2682c6faacf3e0baa20b8f0eb64"
RECEIPTS = "configs/phase_c_constructed_receipts_v1.json"
PORTABILITY = "11c0896a7e6df20a11ef040a5f8ddec4e45a0621bd46edb865bdbc3b52777bee"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw: bytes):
    return hashlib.sha256(raw).hexdigest()


def paired(delta: list[int], blocks: list[str]):
    """One vote per packet. Compute uncertainty using the independent blocks."""
    n = len(delta)
    gap = sum(delta) / n
    clustered = defaultdict(float)
    for block, v in zip(blocks, delta, strict=True):
        clustered[block] += v - gap
    b = len(clustered)
    se = math.sqrt(sum(x * x for x in clustered.values()) * b / (b - 1)) / n
    margin = NormalDist().inv_cdf(0.9875) * se
    return [gap - margin, gap + margin]


def recount(methods, truth, report, summary):
    names = sorted(truth)
    blocks = [truth[k]["block"] for k in names]
    counts = {}
    rewards = {}
    for arm, table in methods.items():
        check(set(table) == set(names), "Missing votes")
        errors = []
        scores = []
        matrix = [[0] * 3 for _ in range(3)]
        for name in names:
            row = table[name]
            target = "NCH".index(truth[name]["label"])
            depth = 3 - len(row["keep"])
            check(
                depth in range(3) and row["keep"] == list("NCH"[depth:]),
                "Invalid survivors",
            )
            matrix[target][depth] += 1
            scores.append(min(target, depth))
            p = row["prob"]
            if p is not None:
                check(
                    len(p) == 3
                    and abs(math.fsum(p) - 1) <= 1e-8
                    and all(0 <= v <= 1 + 128 * math.ulp(1.0) for v in p),
                    "Invalid mass",
                )
                errors.append(sum((s - int(i == target)) ** 2 for i, s in enumerate(p)))
        a, b, c = matrix
        counts[arm] = {
            "points": sum(scores),
            "wrong": a[1] + a[2] + b[2],
            "detected": sum(b[1:] + c[1:]),
            "memory": c[2],
            "issued": len(errors),
        }
        rewards[arm] = scores
        peer = report["methods"][arm]
        check(matrix == summary["methods"][arm]["matrix"], "Matrix mismatch")
        check(
            sum(scores) == peer["reward"]["total"]
            and len(errors) == peer["all"]["issued"]["count"],
            "Score mismatch",
        )
        if errors:
            check(
                math.isclose(
                    sum(errors) / len(errors),
                    peer["all"]["brier_issued"],
                    abs_tol=1e-12,
                ),
                "Brier mismatch",
            )
    for k, v in summary["primary_contrasts"].items():
        delta = [a - b for a, b in zip(rewards["graph"], rewards[k], strict=True)]
        check(
            all(
                abs(x - y) < 1e-12
                for x, y in zip(paired(delta, blocks), v["interval"], strict=True)
            ),
            "Interval mismatch",
        )
    return counts


def duplicate(packet: dict) -> bool:
    """Does one other input match the query throughout both panels?"""
    q = packet["query"]
    n = len(packet["a"]["x"][0])
    return any(
        j != q
        and all(row[j] == row[q] for phase in ("a", "b") for row in packet[phase]["x"])
        for j in range(n)
    )


def portability_summary(systems, tied: set[str], graph: dict) -> dict:
    """Distinguish tied inputs from systems with an independently varying input."""
    check(set(systems) == set(graph) and tied <= set(graph), "Changed audit roster")
    result = {}
    for label, keys in (("identical", tied), ("distinct", set(graph) - tied)):
        result[label] = {
            "count": len(keys),
            "changed_with_units": sum(
                not systems[k]["units"]["same_candidates"] for k in keys
            ),
            "changed_with_rotation": sum(
                not systems[k]["rotate"]["same_candidates"] for k in keys
            ),
            "changed_leader_with_rotation": sum(
                not systems[k]["rotate"]["same_leader"] for k in keys
            ),
            "no_exclusion": sum(graph[k]["keep"] == list("NCH") for k in keys),
        }
    return result


def verify(path: Path):
    with ZipFile(path) as z:
        names = set(z.namelist())
        check(
            len(names) == len(z.namelist())
            and all(
                not PurePosixPath(s).is_absolute()
                and ".." not in PurePosixPath(s).parts
                for s in names
            )
            and sum(x.file_size for x in z.infolist()) < 200_000_000,
            "Unexpected archive",
        )
        manifest = json.loads(z.read("MANIFEST.json"))
        check(set(manifest) == names - {"MANIFEST.json"}, "Incomplete manifest")
        for name, expected in manifest.items():
            check(digest(z.read(name)) == expected, "Changed entry " + name)

        def read(name, expected=None):
            if expected:
                check(manifest[name] == expected, "Broken commitment for " + name)
            return json.loads(z.read(name))

        pin = read(RECEIPTS, PIN)
        protocol = read("custodian/protocol.json", PROTOCOL)
        roster = read("custodian/manifest.json", protocol["manifest"])
        read("custodian/private/registration.json", protocol["registration"])
        truth = read("custodian/private/truth.json", protocol["truth"])
        check(
            set(roster) == set(truth) and len(truth) == protocol["count"],
            "Inconsistent truth roster",
        )
        b = read("custodian/b.json", protocol["b"])
        gate = read("custodian/b-release.json", pin["release"])
        frozen = read("study/bank.json", pin["bank"])
        read("study/plan.json", frozen["plan_file"])
        check(
            gate["protocol"] == PROTOCOL
            and gate["bank"] == pin["bank"]
            and gate["b"] == protocol["b"]
            and set(b) == set(truth),
            "Inconsistent release",
        )
        report = read("custodian/scored/summary.json", pin["score"])
        exception = read("custodian/scored/roundoff.json", pin["roundoff"])
        methods = read("study/submission.json", pin["submission"])["methods"]
        check(
            exception["lock"]
            == report["lock"]
            == dict(gate, submission=pin["submission"], release=pin["release"]),
            "Different scoring lock",
        )
        assessed = read("study/assessed.json", pin["assessed"])
        check(
            assessed["submission"] == pin["submission"]
            and set(methods) == set(report["methods"]),
            "Submitted methods mismatch",
        )
        portable = read("study/portability/summary.json", PORTABILITY)
        tied = set()
        for key, h in roster.items():
            if duplicate(read("custodian/public/" + key + ".json", h)):
                tied.add(key)
            read("study/issued/" + key + ".json", frozen["rows"][key]["file"])
            detail = read("study/assessed/" + key + ".json", assessed["rows"][key])[
                "value"
            ]
            check(
                detail["submission"] == {a: v[key] for a, v in methods.items()},
                "Changed assessment",
            )
        summary = read("study/analysis/summary.json")
        counts = recount(methods, truth, report, summary)
        votes = Counter()
        for row in csv.DictReader(io.StringIO(z.read("decisions.csv").decode())):
            arm, key = row["method"], row["id"]
            check(
                row["label"] == truth[key]["label"]
                and list(row["keep"]) == methods[arm][key]["keep"],
                "CSV mismatch",
            )
            votes[arm, key] += 1
        check(
            len(votes) == len(roster) * len(methods) and max(votes.values()) == 1,
            "Missing votes",
        )
        return {
            "systems": len(truth),
            "blocks": report["blocks"],
            "votes": len(votes),
            "methods": counts,
            "portability": portability_summary(
                portable["systems"], tied, methods["graph"]
            ),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zipfile", type=Path)
    print(json.dumps(verify(p.parse_args().zipfile), indent=2))
