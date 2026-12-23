"""Verify the download and reconstruct both NMSE tables with the standard library."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from collections.abc import Iterator
from itertools import groupby
from math import isclose, isfinite
from operator import itemgetter
from pathlib import Path
from statistics import fmean, pvariance
from zipfile import ZipFile

PINS = Path(__file__).resolve().parents[2] / "configs/phase_c_ablation_receipts_v1.json"


def check_archive(file: ZipFile, pins: dict) -> dict:
    """Verify the internal manifest against external pins without unpacking files."""
    m = json.loads(file.read("manifest.json"))
    names = file.namelist()
    if len(names) != len(set(names)) or set(names) != set(m["sha256"]) | {
        "manifest.json"
    }:
        raise ValueError("Duplicate, extra or missing archive members")
    expected = {**m["cohort"], "study": m["study"], "collection": m["collection"]}
    if any(pins[k] != value for k, value in expected.items()):
        raise ValueError("Unexpected cohort or analysis")
    for key, digest in m["sha256"].items():
        with file.open(key) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed export {key}")
    if m["sha256"]["REPORT.html"] != pins["html"]:
        raise ValueError("Different interactive report")
    return m


def rows(file: ZipFile, key: str, m: dict) -> Iterator[dict]:
    """Read a complete table and check its advertised row count."""
    with (
        file.open(key + ".csv") as stream,
        io.TextIOWrapper(stream, encoding="utf-8", newline="") as text,
    ):
        count = 0
        for row in csv.DictReader(text):
            count += 1
            yield row
        if not count or count != m["rows"][key]:
            raise ValueError(f"Wrong number of rows in {key}")


def check(actual: float, expected: str) -> float:
    ref = float(expected)
    if not isfinite(actual) or not isclose(actual, ref, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"Different scores {actual} vs {ref}")
    return abs(actual - ref)


def score_histories(samples: Iterator[dict], policies: list[str]) -> tuple[dict, dict]:
    """Regroup by event and output. Compute scales from the training columns alone."""
    inputs = defaultdict(list)
    errors = {}
    key = itemgetter("split", "presentation", "event", "target")
    for (split, name, event, y), rows_for_target in groupby(samples, key):
        if split not in ("train", "val"):
            raise ValueError("Unknown partition")
        block = list(rows_for_target)
        if len(block) < 2 or any(
            row["scored"] != str(i > 0) for i, row in enumerate(block)
        ):
            raise ValueError("Missing or incorrect scoring mask")
        times = [float(r["time"]) for r in block]
        if not all(isfinite(t) for t in times) or times != sorted(set(times)):
            raise ValueError("Unordered or nonfinite clock")
        if split == "train":
            inputs[name, y].extend(float(r["observed"]) for r in block)
        for arm in policies:
            k = split, arm, name, event
            error = [float(r[arm]) - float(r["observed"]) for r in block]
            if (*k, y) in errors or not all(isfinite(e) for e in error):
                raise ValueError("Duplicate or nonfinite series")
            errors[*k, y] = fmean(e**2 for e in error[1:])
    scale = {k: pvariance(v) for k, v in inputs.items()}
    events = defaultdict(list)
    for (split, arm, name, event, y), loss in errors.items():
        den = scale.get((name, y))
        if den is None or not isfinite(den) or den <= 0:
            raise ValueError("Missing training variation")
        events[split, arm, name, event].append(loss / den)
    by_task = defaultdict(list)
    for (split, arm, name, _), losses in events.items():
        by_task[split, arm, name].append(fmean(losses))
    return dict(by_task), scale


def reproduce(file: ZipFile, manifest: dict) -> dict:
    """Check every presentation, event average and equally weighted panel average."""
    summary = list(rows(file, "summary", manifest))
    policies = [row["policy"] for row in summary if row["split"] == "train"]
    tasks, scales = score_histories(rows(file, "trajectories", manifest), policies)
    by_policy = defaultdict(dict)
    gaps = []
    for row in rows(file, "presentations", manifest):
        k = row["split"], row["policy"]
        name = row["presentation"]
        values = tasks.pop((*k, name))
        if len(values) != int(row["events"]):
            raise ValueError("Different event denominator")
        gaps.append(check(fmean(values), row["mean"]))
        gaps.append(check(max(values), row["worst"]))
        by_policy[k][name] = row["panel"], values
    for row in summary:
        group = by_policy.pop((row["split"], row["policy"]))
        per_panel = defaultdict(list)
        for panel, scores in group.values():
            per_panel[panel].append(fmean(scores))
        if len(per_panel) != int(row["panels"]) or len(group) != int(
            row["presentations"]
        ):
            raise ValueError("Different weighting denominator")
        gaps.append(check(fmean(fmean(v) for _, v in group.values()), row["nmse"]))
        gaps.append(
            check(fmean(map(fmean, per_panel.values())), row["equal_panel_nmse"])
        )
        gaps.append(
            check(
                fmean(x for _, scores in group.values() for x in scores),
                row["event_mean"],
            )
        )
    if tasks or by_policy:
        raise ValueError("Unreported scores")
    return {
        "policies": len(policies),
        "training_scales": len(scales),
        "scores_checked": len(gaps),
        "max_abs_gap": max(gaps),
    }


def verify(path: Path, pins: dict) -> dict:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != pins["archive"]:
            raise ValueError("Different comparison archive")
        stream.seek(0)
        with ZipFile(stream) as file:
            return reproduce(file, check_archive(file, pins))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pins", type=Path, default=PINS)
    args = parser.parse_args()
    print(json.dumps(verify(args.archive, json.loads(args.pins.read_text())), indent=2))
